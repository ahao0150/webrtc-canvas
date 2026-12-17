"""用原版游戏规则同种子跑完整对局。离线合成干净画布，不含 WebRTC 压缩。"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
import subprocess

import av
import numpy as np
from PIL import Image
import torch

from jepa2048 import ROOT, WEIGHTS, load_model, patches
from vision2048 import Policy, WEIGHTS as OLD_WEIGHTS

OUT = ROOT.parents[1] / ".runtime" / "jepa"


@torch.inference_mode()
def play(seeds, atlas, predict):
    cmd = ["node", ROOT / "rollout_jepa.js"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        print(json.dumps(seeds), file=proc.stdin, flush=True)
        while boards := json.loads(proc.stdout.readline()):
            # 只在渲染时用等级索引图集。每格独立缩放，等价于先拼图再缩放。
            logits = predict(atlas[torch.tensor(boards)])
            order = logits.argsort(descending=True).tolist()
            print(json.dumps(order), file=proc.stdin, flush=True)
        games = json.loads(proc.stdout.readline())
    if proc.returncode or [g["seed"] for g in games] != seeds:
        raise RuntimeError("引擎对局记录不完整")
    return games


def summarize(games):
    scores = [g["score"] for g in games]
    invalid = sum(g["invalid"] for g in games)
    moves = sum(g["moves"] for g in games)
    return dict(mean_score=mean(scores), median_score=median(scores),
                max_tiles=dict(sorted(Counter(g["max_tile"] for g in games).items())),
                moves=moves, invalid=invalid, invalid_rate=invalid / (moves + invalid))


def compare(a, b):
    diffs = [x["score"] - y["score"] for x, y in zip(a, b, strict=True)]
    return dict(wins=sum(d > 0 for d in diffs), ties=diffs.count(0),
                losses=sum(d < 0 for d in diffs), mean_diff=mean(diffs))


def run(args):
    torch.set_num_threads(1)
    # 连续种子的首次落子位置高度相关。保留指定的首局，其余种子均匀抽取。
    seeds = [args.seed] + np.random.default_rng(args.seed).integers(
        0, 2**32, args.count - 1, dtype=np.uint32).tolist()
    if len(set(seeds)) != len(seeds):
        raise ValueError("抽到重复种子，请更换 --seed")
    jepa, control = load_model(args.model), load_model(args.control)

    def present_only(pixels):
        z = control.world.encoder(pixels)
        return control.scorer(z, z[:, None].expand(-1, 4, -1, -1))

    old = Policy()
    with Image.open(ROOT / "jepa_tiles.png") as atlas:
        pixels = patches(atlas)
        # 旧策略的量化也来自原画布。按图集缓存每格的独热向量。
        labels, _ = old.read(av.VideoFrame.from_image(atlas))
        features = torch.eye(16)[np.frombuffer(labels, dtype=np.intp).copy()]
    policies = {"old": (features, torch.nn.Sequential(torch.nn.Flatten(), old.model.cpu())),
                "control": (pixels, present_only), "jepa": (pixels, jepa)}
    paths = dict(old=OLD_WEIGHTS, control=args.control, jepa=args.model)
    games, summary = {}, {}
    for name, (tiles, predict) in policies.items():
        games[name] = play(seeds, tiles, predict)
        summary[name] = summarize(games[name])
        print(name, summary[name], flush=True)
    paired = {a + "_vs_" + b: compare(games[a], games[b])
              for a, b in [("jepa", "old"), ("jepa", "control"), ("control", "old")]}
    print(paired)
    initial = Counter(((s * 1664525 + 1013904223) % 2**32) >> 28 for s in seeds)
    return dict(seed=args.seed, count=args.count, first_cell_counts=dict(sorted(initial.items())),
                summary=summary, paired=paired, games=games,
                sha256={k: sha256(p.read_bytes()).hexdigest() for k, p in paths.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4097)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--model", type=Path, default=WEIGHTS)
    parser.add_argument("--control", type=Path, default=ROOT / "jepa_results" / "control.pt")
    parser.add_argument("--out", type=Path, default=OUT / "rollouts.json")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count 必须为正整数")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
