"""离线 CPU 回归。极小随机 Qwen3-VL 保留真实的视觉、DeepStack 和缓存实现。"""
import unittest
from types import SimpleNamespace

import torch
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

from continuous_vlm import VisualStream


def frame(w):
    # 高 4、宽 w 的网格，每 2×2 个图像块合并成一个视觉 token。
    pixels = torch.randn(4 * w, 24, generator=torch.Generator().manual_seed(w))
    return [3, 90] + [92] * w + [91, 4], dict(
        pixel_values=pixels, image_grid_thw=torch.tensor([[1, 4, w]]))


class StreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        config = Qwen3VLConfig(
            text_config=dict(vocab_size=100, hidden_size=64, intermediate_size=96,
                             num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, rope_scaling=dict(rope_type="default", mrope_section=[2, 3, 3])),
            vision_config=dict(depth=3, hidden_size=64, intermediate_size=96, num_heads=4,
                               patch_size=2, out_hidden_size=64, num_position_embeddings=64,
                               deepstack_visual_indexes=[0, 1, 2]),
            vision_start_token_id=90, vision_end_token_id=91, image_token_id=92, video_token_id=93)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.default_generator.manual_seed(2048)
            model = Qwen3VLForConditionalGeneration(config).eval()
        cls.engine = SimpleNamespace(model=model, device="cpu", encode=lambda text: [1, 2],
                                     image_turn=lambda w, question: frame(w))

    @torch.inference_mode()
    def test_incremental_matches_full(self):
        stream = VisualStream(self.engine, "test")
        model = self.engine.model
        positions, tokens, images = [], [], []
        for ids, visual in [(stream.prefix, None), frame(4), ([10, 2], None),
                            frame(6), ([12, 2], None), frame(8)]:
            def capture(_, args, kwargs):
                positions.append(kwargs["position_ids"])
                self.assertEqual(kwargs["input_ids"].tolist(), [ids])
                start = len(tokens)
                self.assertEqual(kwargs["cache_position"].tolist(), list(range(start, start + len(ids))))

            with model.register_forward_pre_hook(capture, with_kwargs=True):
                actual = stream.append(ids, visual)
            tokens.extend(ids)
            if visual:
                images.append(visual)
            data = {k: torch.cat([img[k] for img in images]) for k in images[0]} if images else {}
            full = torch.tensor([tokens])
            expected, _ = model.model.get_rope_index(full, image_grid_thw=data.get("image_grid_thw"))
            self.assertTrue(torch.equal(torch.cat(positions, dim=2), expected))
            self.assertEqual(stream.next_position, int(expected.max()) + 1)
            reference = model(input_ids=full, attention_mask=torch.ones_like(full),
                              use_cache=False, logits_to_keep=1, **data)
            torch.testing.assert_close(actual, reference.logits[0, -1], atol=1e-5, rtol=1e-5)

    def test_evict_whole_turns_and_preserve_prefix(self):
        stream = VisualStream(self.engine, "test")
        for width in (4, 6, 8):
            stream.choose(width, "?", [10, 11, 12, 13])
        stream.limit = stream.length
        prefix = len(stream.prefix)
        self.assertEqual(list(stream.rounds), [11, 13, 15])  # 图像、问题、一个动作和两个结束 token
        first, second, last = stream.rounds
        original_position = stream.next_position
        retained = [torch.cat((kv[:, :, :prefix], kv[:, :, -last:]), dim=2)
                    for layer in stream.cache.layers for kv in (layer.keys, layer.values)]
        self.assertEqual(stream.make_room(first + 1), first + second)
        self.assertEqual(list(stream.rounds), [last])
        self.assertEqual(stream.length, prefix + last)
        self.assertEqual(stream.next_position, original_position)
        for i, layer in enumerate(stream.cache.layers):
            self.assertTrue(torch.equal(layer.keys, retained[2 * i]))
            self.assertTrue(torch.equal(layer.values, retained[2 * i + 1]))
        stream.append([10])
        self.assertEqual(stream.next_position, original_position + 1)
        self.assertEqual(stream.length, prefix + last + 1)

    def test_independent_sessions(self):
        a, b = (VisualStream(self.engine, "test") for _ in range(2))
        self.assertIsNot(a.cache, b.cache)
        a.append(*frame(4))
        self.assertEqual((b.length, b.next_position), (0, 0))
        b.append(*frame(6))
        self.assertEqual((a.length, b.length), (8, 10))
        for left, right in zip(a.cache.layers, b.cache.layers):
            self.assertNotEqual(left.keys.data_ptr(), right.keys.data_ptr())
            self.assertNotEqual(left.values.data_ptr(), right.values.data_ptr())


if __name__ == "__main__":
    unittest.main()
