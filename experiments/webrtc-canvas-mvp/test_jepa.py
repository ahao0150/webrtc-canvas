"""视觉输入、动作条件预测和每局独立的无效动作重试。"""
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np
from PIL import Image
import torch

from agent import Batch, Key
from jepa2048 import DIM, JepaAgent, JepaPolicy, World, patches
from test_2048 import video


class VisionTest(unittest.TestCase):
    def test_row_major_rgb_patches(self):
        rgb = np.random.default_rng(2048).integers(256, size=(32, 32, 3), dtype=np.uint8)
        board = rgb.repeat(20, axis=0).repeat(20, axis=1)
        expected = np.stack([rgb[y:y+8, x:x+8].flatten() for y in range(0, 32, 8)
                             for x in range(0, 32, 8)])
        torch.testing.assert_close(patches(Image.fromarray(board)), torch.tensor(expected) / 127.5 - 1)
        with self.assertRaises(ValueError):
            patches(Image.new("RGB", (640, 664)))

    @torch.inference_mode()
    def test_directions_share_line_predictor_and_restore_positions(self):
        world = World()
        z = torch.arange(32 * DIM).reshape(2, 16, DIM).float() / 100
        future = world(z)
        self.assertEqual(future.shape, (2, 4, 16, DIM))
        # 按左、右、上、下分别从每条线的终点向后读，再按原位置核对输出。
        lines = [([0, 4, 8, 12], 1), ([3, 7, 11, 15], -1),
                 ([0, 1, 2, 3], 4), ([12, 13, 14, 15], -4)]
        for direction, (starts, step) in enumerate(lines):
            indices = torch.tensor([[i + j * step for j in range(4)] for i in starts])
            expected = world.predict_lines(z[:, indices])
            torch.testing.assert_close(future[:, direction, indices], expected)

    @torch.inference_mode()
    def test_checkpoint_and_revision_strip_exclusion(self):
        with patch("torch.cuda.is_available", return_value=False):
            policy = JepaPolicy()
        rgb = np.zeros((664, 640, 3), dtype=np.uint8)
        rgb[:640, :320] = 128
        pixels = patches(Image.fromarray(rgb[:640]))[None]
        logits = policy.model(pixels)
        self.assertEqual(logits.shape, (1, 4))
        self.assertTrue(torch.isfinite(logits).all())
        for value in (0, 255):
            rgb[640:] = value
            board, order = policy.read(av.VideoFrame.from_ndarray(rgb, format="rgb24"))
            np.testing.assert_array_equal(board, pixels[0].numpy())
            self.assertEqual(order, logits[0].argsort(descending=True).tolist())


class SessionTest(unittest.IsolatedAsyncioTestCase):
    async def test_retries_and_session_isolation(self):
        policy = Mock()
        a, b = JepaAgent(policy), JepaAgent(policy)
        pixels = np.zeros((16, 192), dtype=np.float32)

        async def decide(agent, rev):
            policy.read.return_value = (pixels.copy(), [2, 0, 3, 1])
            return await agent.decide(Batch((video(rev),), 0))

        self.assertEqual(await decide(a, 2), Key(2, "ArrowUp"))
        self.assertEqual(await decide(a, 2), Key(2, "ArrowUp"))
        self.assertIsNone(await decide(a, 1))
        self.assertEqual(policy.read.call_count, 1)
        pixels += .01  # 压缩造成的小偏差仍属同一棋盘
        self.assertEqual(await decide(a, 3), Key(3, "ArrowLeft"))
        self.assertEqual(await decide(b, 1), Key(1, "ArrowUp"))
        self.assertEqual(await decide(a, 4), Key(4, "ArrowDown"))
        pixels[11] += .25  # 只变一格也应重置
        self.assertEqual(await decide(a, 5), Key(5, "ArrowUp"))
