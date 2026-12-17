"""2048 动作条件 JEPA。运行时只用画面和权重，不需要图集、规则或旧策略。"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from vision2048 import GameAgent

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "jepa2048.pt"
DIM = 16


def patches(image):
    """640×640 RGB → 32×32 → 16 块 8×8 RGB，含字形与背景。"""
    if image.size != (640, 640):
        raise ValueError("需要 640×640 棋盘画面")
    rgb = np.asarray(image.convert("RGB").resize((32, 32), Image.Resampling.BOX))
    tiles = rgb.reshape(4, 8, 4, 8, 3).transpose(0, 2, 1, 3, 4)
    return torch.from_numpy(tiles.reshape(16, -1).copy()).float() / 127.5 - 1


class World(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(192, 64), nn.GELU(), nn.Linear(64, DIM),
                                     nn.LayerNorm(DIM, elementwise_affine=False))
        self.predictor = nn.Sequential(nn.Linear(4 * DIM, 192), nn.GELU(),
                                       nn.Linear(192, 192), nn.GELU(), nn.Linear(192, 4 * DIM))
        # 按左、右、上、下的顺序将行或列朝移动终点对齐，四个方向共用同一预测器。
        grid = torch.arange(16).reshape(4, 4)
        order = torch.stack([grid, grid.flip(1), grid.T, grid.T.flip(1)]).flatten(1)
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("restore", order.argsort(1) + 16 * torch.arange(4)[:, None],
                             persistent=False)

    def predict_lines(self, lines):
        return self.predictor(lines.flatten(-2)).reshape_as(lines)

    def forward(self, z):
        lines = z[:, self.order].reshape(-1, 4, DIM)
        future = self.predict_lines(lines).reshape(len(z), 64, DIM)
        return future[:, self.restore]  # [批次, 4 方向, 16 格, DIM]


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.present = nn.Linear(16 * DIM, 128)
        self.future = nn.Linear(16 * DIM, 128, bias=False)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(128, 96), nn.ReLU(), nn.Linear(96, 4))

    def forward(self, z, future):
        h = self.present(z.flatten(1))[:, None] + self.future(future.flatten(2))
        return self.head(h).diagonal(dim1=1, dim2=2)


class Jepa2048(nn.Module):
    def __init__(self):
        super().__init__()
        self.world = World()
        self.scorer = Scorer()

    def forward(self, pixels):
        z = self.world.encoder(pixels)
        return self.scorer(z, self.world(z))


def load_model(path=WEIGHTS):
    model = Jepa2048()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


class JepaPolicy:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.name = torch.cuda.get_device_name() if self.device.type == "cuda" else "CPU"
        self.model = load_model().to(self.device)

    @torch.inference_mode()
    def read(self, frame):
        pixels = patches(Image.fromarray(frame.to_ndarray(format="rgb24")[:640]))
        logits = self.model(pixels[None].to(self.device))[0]
        return pixels.numpy(), logits.argsort(descending=True).tolist()


class JepaAgent(GameAgent):
    def same_board(self, board):
        # 视频压缩会引起轻微色差，使用变化最大的整格判断重试。
        return self.board is not None and np.abs(board - self.board).mean(1).max() < 0.055
