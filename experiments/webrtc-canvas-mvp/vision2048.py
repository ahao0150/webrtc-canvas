"""2048 专用视觉策略。只从 WebRTC 解码帧取样，不接收棋盘数组。"""
import asyncio
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from agent import Batch, Key

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "policy2048.bin"
KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def network():
    return nn.Sequential(nn.Linear(256, 192), nn.ReLU(), nn.Linear(192, 128),
                         nn.ReLU(), nn.Linear(128, 4))


def revision(frame):
    """画面下沿为 16 位序号及其反码。0 表示动画或暂停，不携带游戏信息。"""
    if (frame.width, frame.height) != (640, 664):
        return 0
    y = frame.planes[0]
    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return 0
    pixels = np.frombuffer(y, dtype=np.uint8).reshape(-1, y.line_size)
    bits = pixels[646:658, :640].reshape(12, 32, 20)[:, :, 5:15].mean(axis=(0, 2))
    if np.any((bits > 65) & (bits < 190)):
        return 0
    flags = bits > 128
    if np.any(flags[:16] == flags[16:]):
        return 0
    return int.from_bytes(np.packbits(flags[:16], bitorder="little"), "little")


class Policy:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        colors = json.loads((ROOT / "palette2048.json").read_text())
        self.palette = np.array([list(bytes.fromhex(c[1:])) for c in colors], np.float32)
        self.model = network().eval()
        data = np.fromfile(WEIGHTS, dtype="<f4")
        if data.size != sum(p.numel() for p in self.model.parameters()):
            raise ValueError("policy2048.bin 大小不匹配")
        nn.utils.vector_to_parameters(torch.from_numpy(data), self.model.parameters())
        self.model.to(self.device)
        self.predict(self.palette)  # 预热

    @torch.inference_mode()
    def predict(self, colors):
        # 每格数字上方的一小块纯色。按最近色量化，消除视频压缩带来的小偏差。
        distance = ((colors[:, None] - self.palette) ** 2).sum(axis=2)
        if distance.min(axis=1).max() > 32 ** 2:
            return None
        classes = distance.argmin(axis=1)
        features = np.eye(16, dtype=np.float32)[classes].reshape(1, 256)
        logits = self.model(torch.from_numpy(features).to(self.device))[0]
        return classes.tobytes(), logits.argsort(descending=True).tolist()

    def read(self, frame):
        rgb = frame.to_ndarray(format="rgb24")[:640]
        tiles = rgb.reshape(4, 160, 4, 160, 3)
        colors = tiles[:, 22:34, :, 64:96].mean(axis=(1, 3)).reshape(16, 3)
        return self.predict(colors)


class GameAgent:
    def __init__(self, policy):
        self.policy = policy
        self.last = None
        self.board = None
        self.attempt = 0
        self.metrics = dict(device=policy.name, backend=policy.device.type, inferences=0)

    async def decide(self, batch: Batch) -> Key | None:
        frame = next((e.frame for e in reversed(batch.events) if e.kind == "video"), None)
        rev = revision(frame) if frame is not None else 0
        if not rev:
            return None
        if self.last and rev <= self.last.rev:
            return self.last if rev == self.last.rev else None
        start = time.perf_counter()
        result = await asyncio.to_thread(self.policy.read, frame)
        if result is None:
            return None
        self.metrics["inferences"] += 1
        self.metrics["last_ms"] = round((time.perf_counter() - start) * 1000, 2)
        board, order = result
        # 新序号的画面仍相同意味着上次方向无法移动。依次尝试模型的下一选择。
        self.attempt = (self.attempt + 1) % 4 if board == self.board else 0
        self.board = board
        self.last = Key(rev, KEYS[order[self.attempt]])
        return self.last
