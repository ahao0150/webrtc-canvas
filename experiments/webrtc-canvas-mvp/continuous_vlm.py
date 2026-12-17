"""Qwen3-VL 增量推理，模型共享，每个视频连接保留独立的 KV 和三轴位置。"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from transformers import (AutoImageProcessor, AutoTokenizer, DynamicCache,
                          Qwen3VLForConditionalGeneration)


class VisionModel:
    def __init__(self, path: Path):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("本实验需要支持 BF16 的 CUDA 显卡")
        self.device = torch.device("cuda:0")
        self.name = torch.cuda.get_device_name(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        # 只处理独立 RGB 图像。不需要视频解码器或远程自定义代码。
        self.processor = AutoImageProcessor.from_pretrained(path, use_fast=False, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation="sdpa"
        ).eval().to(self.device)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-vl")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def image_turn(self, image, question):
        """按 Qwen ChatML 模板追加一条用户图像，并打开回答。"""
        visual = self.processor(images=image, return_tensors="pt")
        grid = visual.image_grid_thw.long()
        n = int(grid.prod()) // self.model.config.vision_config.spatial_merge_size ** 2
        ids = self.encode("<|im_start|>user\n<|vision_start|>")
        ids += [self.model.config.image_token_id] * n
        ids += self.encode("<|vision_end|>" + question + "<|im_end|>\n<|im_start|>assistant\n")
        return ids, dict(pixel_values=visual.pixel_values, image_grid_thw=grid)


class VisualStream:
    """缓存窗口保留系统指令及最近若干完整轮次，不把旧图片重新编码。"""
    def __init__(self, engine, system, limit=16384):
        self.engine = engine
        self.prefix = engine.encode("<|im_start|>system\n" + system + "<|im_end|>\n")
        self.limit = limit
        self.cache = DynamicCache(config=engine.model.config.text_config)
        self.next_position = 0
        self.rounds = deque()
        self.dropped = 0

    @property
    def length(self):
        return self.cache.get_seq_length()

    def make_room(self, n):
        if len(self.prefix) + n > self.limit:
            raise ValueError("KV 窗口不足以容纳单轮输入和系统提示")
        drop = 0
        while self.length + n - drop > self.limit:
            drop += self.rounds.popleft()
        if drop:
            # 已旋转的键保持原绝对位置，压紧物理存储即可，不能倒退三轴 RoPE。
            keep = len(self.prefix)
            for layer in self.cache.layers:
                for attr in ("keys", "values"):
                    x = getattr(layer, attr)
                    setattr(layer, attr, torch.cat((x[:, :, :keep], x[:, :, keep + drop:]), dim=2))
            self.dropped += drop
        return drop

    @torch.inference_mode()
    def append(self, tokens, visual=None):
        """只前向新增 token。逻辑位置可因空间合并或淘汰历史而与物理长度不同。"""
        model, device = self.engine.model, self.engine.device
        ids = torch.tensor([tokens], dtype=torch.long)
        visual = visual or {}
        positions, _ = model.model.get_rope_index(ids, image_grid_thw=visual.get("image_grid_thw"))
        positions = positions + self.next_position
        before = self.length
        end = before + len(tokens)
        out = model(input_ids=ids.to(device), position_ids=positions.to(device),
                    cache_position=torch.arange(before, end, device=device),
                    attention_mask=torch.ones((1, end), device=device, dtype=torch.long),
                    past_key_values=self.cache, use_cache=True, logits_to_keep=1,
                    **{k: v.to(device) for k, v in visual.items()})
        if out.past_key_values is not self.cache or self.length != end:
            raise RuntimeError("模型未原位追加预期数量的 KV")
        self.next_position = int(positions.max()) + 1
        return out.logits[0, -1]

    @torch.inference_mode()
    def choose(self, image, question, choices, excluded=()):
        """在调用方指定的单 token 动作词表内解码，将原始回答写回同一个缓存。"""
        tokens, visual = self.engine.image_turn(image, question)
        suffix = self.engine.encode("<|im_end|>\n")
        before = self.length
        turn_len = len(tokens) + 1 + len(suffix)
        drop = self.make_room(turn_len)
        if not before:
            tokens = self.prefix + tokens
        logits = self.append(tokens, visual)
        scores = logits[choices].float().cpu()
        allowed = [i for i in range(len(choices)) if i not in excluded]
        action = max(allowed, key=lambda i: scores[i].item())
        self.append([choices[action]] + suffix)
        self.rounds.append(turn_len)
        return action, dict(before=before, evicted=drop, added=len(tokens) + 1 + len(suffix),
                            after=self.length, next_position=self.next_position,
                            visual=tokens.count(self.engine.model.config.image_token_id),
                            logits=scores.tolist(), excluded=sorted(excluded))
