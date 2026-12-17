"""通用视觉语言模型玩家。只输入解码画面，不加载专用策略或识别格子。"""
import asyncio
import time

import numpy as np
from PIL import Image
import torch

from agent import Batch, Key
from continuous_vlm import VisualStream
from protocol2048 import KEYS, revision

SYSTEM = (
    "你在玩2048。每张图是执行上一步后的最新4×4棋盘，空格没有数字。"
    "每步将所有数字向一个方向滑到底，相同数字相遇会合并，随后出现新数字。"
    "观察最新图片，尽量合并相同数字，保留空格并把最大数字留在角落。"
    "每次只回答一个方向字：左、右、上、下。"
)
LABELS = "左右上下"


class VLMPlayer:
    def __init__(self, engine, allow_repeat=False):
        self.engine = engine
        self.allow_repeat = allow_repeat
        self.stream = VisualStream(engine, SYSTEM)
        words = [engine.encode(label) for label in LABELS]
        if any(len(word) != 1 for word in words):
            raise ValueError("动作各需一个词元")
        self.choices = [word[0] for word in words]
        self.last = None
        self.previous = None
        self.failed = set()
        self.metrics = dict(device=engine.name, backend=engine.device.type,
                            name="Qwen3-VL-2B-Instruct", dtype="bfloat16",
                            inferences=0, retries=0, cache_tokens=0, evicted_tokens=0,
                            allow_repeat=allow_repeat, filtered=0,
                            limit=self.stream.limit, trace=[])

    def infer(self, frame):
        # 底边 24 行只用于同步。整张棋盘送入模型的原生视觉编码器。
        image = Image.fromarray(frame.to_ndarray(format="rgb24")[:640]).resize((256, 256))
        # 只比较整幅缩略图有无变化，不提取数字或预判合法方向。
        thumb = np.asarray(image.resize((32, 32)), dtype=np.float32)
        if self.previous is not None and np.abs(thumb - self.previous).mean() < 1.5:
            self.failed.add(KEYS.index(self.last.key))
        else:
            self.failed.clear()
        self.previous = thumb
        question = "下一步？"
        if self.failed:
            tried = "、".join(LABELS[i] for i in sorted(self.failed))
            question = f"画面没变。刚才向{tried}滑动无效，换个方向。"
        # 对照模式始终允许四个方向。常规模式仅屏蔽当前画面下已经失败的动作。
        excluded = () if self.allow_repeat or len(self.failed) == len(KEYS) else self.failed
        return self.stream.choose(image, question, self.choices, excluded)

    async def decide(self, batch: Batch) -> Key | None:
        frame = next((e.frame for e in reversed(batch.events) if e.kind == "video"), None)
        rev = revision(frame) if frame is not None else 0
        if not rev:
            return None
        if self.last and rev <= self.last.rev:
            return self.last if rev == self.last.rev else None
        started = time.perf_counter()
        action, row = await asyncio.get_running_loop().run_in_executor(self.engine.worker, self.infer, frame)
        self.last = Key(rev, KEYS[action])
        ms = round((time.perf_counter() - started) * 1000, 2)
        row.update(rev=rev, key=self.last.key, ms=ms, unchanged=bool(self.failed))
        m = self.metrics
        m.update(inferences=m["inferences"] + 1, last_ms=ms, cache_tokens=row["after"],
                 retries=m["retries"] + int(row["unchanged"]),
                 filtered=m["filtered"] + int(action != row["logits"].index(max(row["logits"]))),
                 evicted_tokens=self.stream.dropped, trace=m["trace"][-255:] + [row],
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1))
        return self.last
