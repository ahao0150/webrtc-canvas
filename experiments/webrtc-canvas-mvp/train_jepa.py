"""先在无策略标签的图像对上训练 JEPA，再冻结表征，对照训练两个动作头。"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from jepa2048 import DIM, ROOT, Jepa2048, patches

RUNTIME = ROOT.parents[1] / ".runtime"
OUT = RUNTIME / "jepa"
SEED = 2048
EMA = .99
REG = 1.
NOISE = .02
LR = .003


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line_pairs():
    # 只在离线构建训练样本时调用原版规则。枚举空、2 … 2048 的所有四格组合。
    js = """
    const board = require('./board2048.js');
    const rows = [];
    for (let i=0; i<12**4; ++i) {
        const x = [0,1,2,3].map(j => Math.floor(i / 12**j) % 12);
        const cells = x.map(v => v && 2**v).concat(Array(12).fill(0));
        const y = board.slide(cells, 'ArrowLeft').cells.slice(0,4);
        rows.push(...x, ...y.map(v => v && Math.log2(v)));
    }
    process.stdout.write(Buffer.from(rows));
    """
    data = subprocess.check_output(["node", "-e", js], cwd=ROOT)
    return torch.tensor(np.frombuffer(data, np.uint8).reshape(-1, 8), dtype=torch.long)


def train_world(world, atlas, epochs, log, uniform):
    rows = line_pairs()
    rows = rows[torch.randperm(len(rows))].to(atlas.device)
    test, train = rows[:2048], rows[2048:]
    target = copy.deepcopy(world.encoder).requires_grad_(False)
    opt = torch.optim.AdamW(world.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    eye = torch.eye(DIM, device=atlas.device)
    log.update(line_train=len(train), line_test=len(test), uniform=uniform, world=[])
    if not uniform:
        # 均匀枚举中整行空格只出现一次。仅在训练侧加强稀疏行和四格相同的行。
        x = train[:, :4]
        empty = (x == 0).sum(1)
        repeats = 3 ** empty + 24 * (x == x[:, :1]).all(1)
        train = train.repeat_interleave(repeats, dim=0)
    log["line_samples_per_epoch"] = len(train)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(train), device=atlas.device).split(512):
            x, y = train[idx].chunk(2, -1)
            # 编码器逐格独立，同批同图块只算一次。索引只用于拼图，不送入网络。
            z = world.encoder(atlas + NOISE * torch.randn_like(atlas))
            pred = world.predict_lines(z[x])
            loss = F.mse_loss(pred, target(atlas)[y])
            # 均衡图块批次的中心化协方差接近单位阵，防止所有格子变得一样。
            centered = z - z.mean(0)
            reg = (centered.T @ centered / len(z) - eye).square().sum() / DIM
            opt.zero_grad(set_to_none=True)
            (loss + REG * reg).backward()
            opt.step()
            with torch.no_grad():
                for t, p in zip(target.parameters(), world.encoder.parameters()):
                    t.lerp_(p, 1 - EMA)
        schedule.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            with torch.no_grad():
                z = world.encoder(atlas)
                x, y = test.chunk(2, -1)
                pred = world.predict_lines(z[x])
                correct = (pred @ z.T).argmax(-1).eq(y)
                row = dict(epoch=epoch, mse=F.mse_loss(pred, z[y]).item(),
                           cell=correct.float().mean().item(), line=correct.all(1).float().mean().item(),
                           std=z.std(0).mean().item())
                log["world"].append(row)
                print("JEPA", row, flush=True)


def split_games(path):
    rows = np.fromfile(path, dtype=np.uint8).reshape(-1, 17)
    # 新一局总和骤降，在旧策略的 95% 分界前寻找最后一个完整的开局。
    cells = rows[:, :16].astype(np.int32)
    total = np.where(cells, 2 ** cells, 0).sum(1)
    starts = np.where(np.diff(total) < 0)[0] + 1
    split = starts[starts <= int(len(rows) * .95)][-1]
    return torch.from_numpy(rows).long(), int(split)


@torch.no_grad()
def features(world, atlas, boards, control, noise=0.):
    z = world.encoder(atlas + noise * torch.randn_like(atlas))[boards]
    future = z[:, None].expand(-1, 4, -1, -1) if control else world(z)
    return z, future


def train_scorer(model, atlas, rows, split, epochs, path, control, log):
    name = "control" if control else "jepa"
    log[name] = []
    torch.manual_seed(SEED)
    scorer = model.scorer
    opt = torch.optim.AdamW(scorer.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best = -1
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(split, device=atlas.device).split(1024):
            batch = rows[idx]
            inputs = features(model.world, atlas, batch[:, :16], control, NOISE)
            loss = F.cross_entropy(scorer(*inputs), batch[:, 16])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        with torch.no_grad():
            pred = torch.cat([scorer(*features(model.world, atlas, part[:, :16], control))
                              for part in rows[split:].split(1024)])
            acc = pred.argmax(1).eq(rows[split:, 16]).float().mean().item()
            log[name].append(acc)
            if acc > best:
                best = acc
                log[name + "_best"] = dict(epoch=epoch, accuracy=acc)
                torch.save(model.state_dict(), path)
        print(f"{name} {epoch:2d} val={acc:.4f} best={best:.4f}", flush=True)
    log[name + "_sha256"] = digest(path)


def main(args):
    start = time.monotonic()
    out = args.out or OUT / ("uniform" if args.uniform else "retrained")
    out.mkdir(parents=True, exist_ok=True)
    if not args.data.exists():
        subprocess.run(["node", ROOT / "teacher2048.js", args.data, "240000"], check=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Jepa2048().to(device)
    image = ROOT / "jepa_tiles.png"
    atlas = patches(Image.open(image)).to(device)
    rows, split = split_games(args.data)
    rows = rows.to(device)
    log = dict(seed=SEED, device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
               torch=str(torch.__version__), data_sha256=digest(args.data), atlas_sha256=digest(image),
               optimizer="AdamW", lr=LR, weight_decay=.01, schedule="cosine", ema=EMA,
               reg=REG, noise=NOISE, line_batch=512, policy_batch=1024, train=split, val=len(rows)-split,
               parameters={k: sum(p.numel() for p in m.parameters()) for k, m in
                           [("encoder", model.world.encoder), ("predictor", model.world.predictor),
                            ("scorer", model.scorer), ("total", model)]})
    print(log, flush=True)
    train_world(model.world, atlas, args.world_epochs, log, args.uniform)
    model.world.requires_grad_(False)
    for control, path in [(False, out / "jepa2048.pt"), (True, out / "control.pt")]:
        train_scorer(copy.deepcopy(model), atlas, rows, split, args.epochs, path, control, log)
        log["seconds"] = round(time.monotonic() - start, 2)
        log["peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
        (out / "training.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=RUNTIME / "train.bin")
    parser.add_argument("--out", type=Path, help="输出两份权重和训练日志，默认与发布权重分开")
    parser.add_argument("--world-epochs", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--uniform", action="store_true", help="对照实验，所有四格组合等权采样")
    args = parser.parse_args()
    if min(args.epochs, args.world_epochs) < 1:
        parser.error("训练轮数必须为正整数")
    main(args)
