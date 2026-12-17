"""不启动浏览器、WebRTC 或真实模型，验证 2048 画面与动作协议。"""
import unittest
from unittest.mock import Mock

import av
import numpy as np

from agent import Batch, Click, Key, Media
from play2048 import game_action
from server import validate_action
from vision2048 import GameAgent, Policy, revision


def video(rev):
    """按 rtc2048.js 的像素布局生成一帧，使用视频有限范围亮度。"""
    frame = av.VideoFrame(640, 664, "yuv420p")
    strip = np.frombuffer(frame.planes[0], np.uint8).reshape(664, -1)[640:, :640]
    for i in range(16):
        light = bool(rev & (1 << i))
        strip[:, i * 20:i * 20 + 20] = 235 if light else 16
        strip[:, 320 + i * 20:340 + i * 20] = 16 if light else 235
    return Media("video", frame, None, 0)


class ProtocolTest(unittest.TestCase):
    def test_pixel_order_without_model(self):
        # 每格画不同颜色的方块，中央留出文字区域。底部序号栏不属于棋盘。
        colors = np.arange(16 * 3, dtype=np.uint8).reshape(16, 3) * 5
        rgb = np.full((664, 640, 3), 255, dtype=np.uint8)
        for i, color in enumerate(colors):
            y, x = (i // 4) * 160, (i % 4) * 160
            rgb[y + 16:y + 142, x + 10:x + 150] = color
            rgb[y + 42:y + 118, x + 28:x + 132] = 0
        policy = Mock()
        Policy.read(policy, av.VideoFrame.from_ndarray(rgb, format="rgb24"))
        policy.predict.assert_called_once()
        np.testing.assert_array_equal(policy.predict.call_args.args[0], colors)

    def test_revision(self):
        for n in (0, 1, 15, 16, 0x9512, 65535):
            self.assertEqual(revision(video(n).frame), n)
        frame = video(1).frame
        pixels = np.frombuffer(frame.planes[0], np.uint8).reshape(664, -1)
        pixels[640:, 320:340] = 235  # 第 0 位反码错误
        self.assertEqual(revision(frame), 0)
        pixels[640:, 320:340] = 110  # 反码二值化后虽正确，但亮度处于不确定区间
        self.assertEqual(revision(frame), 0)
        self.assertEqual(revision(av.VideoFrame(320, 240, "yuv420p")), 0)
        self.assertEqual(revision(av.VideoFrame(640, 664, "rgb24")), 0)

    def test_action_isolation(self):
        for key in ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"):
            for n in (1, 16, 65535):
                self.assertEqual(game_action(Key(n, key)), dict(type="key", rev=n, key=key))
                self.assertIsNone(validate_action(Key(n, key)))
        for action in (Click(1, 80, 80), Key(1)):
            self.assertIsNotNone(validate_action(action))
            self.assertIsNone(game_action(action))
        for n in (False, True, -1, 0, 65536, 1.0):
            self.assertIsNone(game_action(Key(n, "ArrowUp")))
        for action in (None, Key(1, "F12"), {"type": "key", "rev": 1, "key": "ArrowUp"}):
            self.assertIsNone(game_action(action))


class DecisionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.policy = Mock()
        self.policy.name = "test"
        self.policy.device.type = "cpu"
        self.policy.read.return_value = (b"A", [2, 0, 3, 1])
        self.agent = GameAgent(self.policy)

    async def decide(self, *events):
        return await self.agent.decide(Batch(events, 0))

    async def test_only_latest_video(self):
        audio = Media("audio", av.AudioFrame(), None, 0)
        self.assertIsNone(await self.decide())
        self.assertIsNone(await self.decide(audio))
        self.assertIsNone(await self.decide(video(1), video(0), audio))
        self.policy.read.assert_not_called()
        latest = video(27)
        self.assertEqual(await self.decide(video(1), latest, audio), Key(27, "ArrowUp"))
        self.policy.read.assert_called_once_with(latest.frame)

    async def test_repeated_and_stale_revisions(self):
        first = await self.decide(video(256))
        self.assertEqual(first, Key(256, "ArrowUp"))
        # 允许通道未就绪时重新取得缓存动作，实际发送由 Session 去重。
        self.assertEqual(await self.decide(video(256)), first)
        self.assertIsNone(await self.decide(video(255)))
        self.assertEqual(self.policy.read.call_count, 1)
        self.assertEqual(await self.decide(video(257)), Key(257, "ArrowLeft"))
        self.assertEqual(self.agent.metrics["inferences"], 2)

    async def test_retry_unchanged_board_and_reset_on_change(self):
        for n, key in enumerate(("ArrowUp", "ArrowLeft", "ArrowDown", "ArrowRight"), 1):
            self.assertEqual(await self.decide(video(n)), Key(n, key))
        self.policy.read.return_value = (b"B", [2, 0, 3, 1])
        self.assertEqual(await self.decide(video(5)), Key(5, "ArrowUp"))
        self.policy.read.return_value = (b"C", [1, 3, 2, 0])
        self.assertEqual(await self.decide(video(6)), Key(6, "ArrowRight"))

    async def test_unreadable_board_does_not_consume_revision(self):
        self.policy.read.side_effect = [None, (b"A", [1, 2, 3, 0])]
        self.assertIsNone(await self.decide(video(19)))
        self.assertEqual(await self.decide(video(19)), Key(19, "ArrowRight"))
        self.assertEqual(self.agent.metrics["inferences"], 1)


if __name__ == "__main__":
    unittest.main()
