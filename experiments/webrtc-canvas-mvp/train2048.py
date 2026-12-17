"""用离线模拟对局训练四方向策略。运行时无需老师或训练数据。"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from vision2048 import ROOT, WEIGHTS, network


def train(path, epochs):
    torch.manual_seed(2048)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.fromfile(path, dtype=np.uint8).reshape(-1, 17)
    rows = torch.from_numpy(data).long().to(device)
    x = F.one_hot(rows[:, :16].clamp_max(15), 16).float().flatten(1)
    y = rows[:, -1]
    # 最后 5% 的样本用于验证。只打乱训练部分。
    split = int(len(data) * .95)
    model = network().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = -1
    print(device, torch.cuda.get_device_name() if device.type == "cuda" else "", len(data), flush=True)
    for epoch in range(epochs):
        for idx in torch.randperm(split, device=device).split(1024):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        schedule.step()
        with torch.no_grad():
            score = model(x[split:]).argmax(1).eq(y[split:]).float().mean().item()
            if score > best:
                best = score
                params = torch.nn.utils.parameters_to_vector(model.parameters())
                params.cpu().numpy().astype("<f4").tofile(WEIGHTS)
        print(f"{epoch+1:2d}  held_out={score:.4f}  best={best:.4f}", flush=True)
    print(f"{WEIGHTS.name}: {WEIGHTS.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    if args.data:
        train(args.data, args.epochs)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            filename = Path(tmp) / "train.bin"
            subprocess.run(["node", ROOT / "teacher2048.js", filename, "240000"], check=True)
            train(filename, args.epochs)
