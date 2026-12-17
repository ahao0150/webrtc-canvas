"""对真实决策前截图做离线预测。保留原始表征、四向读出和游戏引擎标签。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from jepa2048 import ROOT, WEIGHTS, load_model, patches
from protocol2048 import KEYS

OUT = ROOT.parents[1] / ".runtime" / "jepa"


def truth(rows):
    # 所有规则调用都在评测侧，预测本身没有合法性或数字输入。
    js = """
    const board = require('./board2048.js');
    const [keys, states] = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    console.log(JSON.stringify(states.map(c => keys.map(k => board.slide(c, k).cells))));
    """
    data = json.dumps([KEYS, [r["cells"] for r in rows]]).encode()
    return np.array(json.loads(subprocess.check_output(["node", "-e", js], cwd=ROOT, input=data)))


def read_frame(folder, row):
    path = folder / row["frame"]
    if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError(f"快照校验失败 {path}")
    with Image.open(path) as im:
        return patches(im)


@torch.inference_mode()
def annotate(model, source, out):
    folder = OUT / source
    rows = [json.loads(line) for line in (folder / "actions.jsonl").read_text().splitlines()]
    pixels = torch.stack([read_frame(folder, row) for row in rows])
    z = model.world.encoder(pixels)
    future = model.world(z)
    logits = model.scorer(z, future)
    probs = logits.softmax(1).numpy()
    top = probs.argmax(1)
    # 用图集特征做余弦近邻读出，便于人看；动作打分在读出之前已完成。
    prototypes = model.world.encoder(patches(Image.open(ROOT / "jepa_tiles.png")))
    normalized = torch.nn.functional.normalize(prototypes)
    values = np.array([0] + [2**i for i in range(1, 16)])
    current = values[(z @ normalized.T).argmax(-1).numpy()]
    decoded = values[(future @ normalized.T).argmax(-1).numpy()]
    actual = truth(rows)
    origin = np.array([r["cells"] for r in rows])
    action = np.array([KEYS.index(r["key"]) for r in rows])
    index = np.arange(len(rows))
    selected = actual[index, action]
    assert np.array_equal(selected, [r["after_slide"] for r in rows])
    match = decoded == actual
    applied = match[index, action]
    shuffled = decoded[:, [1, 0, 3, 2]] == actual
    changed = actual != origin[:, None]
    # 只改变测试输入。用原始彩色图集读出，测量模型对配色的依赖。
    rgb = pixels.reshape(len(rows), 16, 8, 8, 3)
    gray = (rgb @ torch.tensor([.299, .587, .114])).unsqueeze(-1).expand_as(rgb)
    gray_z = model.world.encoder(gray.reshape_as(pixels))
    gray_readout = values[(gray_z @ normalized.T).argmax(-1).numpy()]
    gray_top = model.scorer(gray_z, model.world(gray_z)).argmax(1).numpy()
    np.savez_compressed(out / f"{source}.npz", current=z.numpy(), predicted=future.numpy(),
                        logits=logits.numpy(), prototypes=prototypes.numpy(), action=action)
    for i, row in enumerate(rows):
        row.update(jepa=KEYS[top[i]], probabilities=[round(float(p), 6) for p in probs[i]],
                   readout=current[i].tolist(), predictions=decoded[i].tolist(),
                   targets=actual[i].tolist(), correct_cells=int(applied[i].sum()),
                   spawn=[j for j, v in enumerate(row["next_cells"]) if v != selected[i, j]])
    stats = dict(decisions=len(rows), unique_boards=len(np.unique(origin, axis=0)),
                 current_cells=int((current == origin).sum()), cells=origin.size,
                 grayscale_cells=int((gray_readout == origin).sum()),
                 grayscale_same_action=int((gray_top == top).sum()),
                 executed_exact=int(applied.all(-1).sum()), executed_cells=int(applied.sum()),
                 four_exact=int(match.all(-1).sum()), directions=4 * len(rows),
                 four_cells=int(match.sum()), four_total=match.size,
                 changed_correct=int(match[changed].sum()), changed_count=int(changed.sum()),
                 opposite_exact=int(shuffled.all(-1).sum()),
                 agreement=int((action == top).sum()), valid=int(changed[index, top].any(1).sum()),
                 old_valid=sum(r["valid"] for r in rows))
    (out / f"{source}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows, stats


def examples(out):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=dict(width=1220, height=860))
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((out / "review.html").resolve().as_uri())
        for name in ("merge", "error", "invalid", "qwen"):
            if name == "qwen":
                page.select_option("#source", "qwen")
            if name in ("error", "qwen"):
                page.click("#errors")
            if name == "invalid":
                page.click("#invalid")
            page.evaluate("Promise.all(Array.from(document.images, img => img.decode()))")
            page.locator("main").screenshot(path=out / f"{name}.png")
        page.set_viewport_size(dict(width=390, height=844))
        page.click("#next")
        page.locator("#forecast > div").first.click()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert "第 1 行 1 列" in page.inner_text("#location")
        assert not errors, errors
        browser.close()


def main(args):
    torch.set_num_threads(1)
    model = load_model(args.model)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    report = dict(sha256=sha256(args.model.read_bytes()).hexdigest(), directions=KEYS)
    for source in ("old", "qwen"):
        data[source], report[source] = annotate(model, source, out)
    print(json.dumps(report, indent=2))
    (out / "screenshots.json").write_text(json.dumps(report, indent=2) + "\n")
    if out == OUT:
        for source, rows in data.items():
            with np.load(out / f"{source}.npz") as tensors:
                current, future = tensors["current"], tensors["predicted"]
                for i, row in enumerate(rows):
                    row["z"] = current[i].astype(float).round(3).tolist()
                    row["next_z"] = future[i, KEYS.index(row["key"])].astype(float).round(3).tolist()
        template = (ROOT / "jepa_review.html").read_text(encoding="utf-8")
        review = template.replace("/* RECORDS */ null", json.dumps(data, separators=(",", ":")))
        (out / "review.html").write_text(review, encoding="utf-8")
        if args.examples:
            examples(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--examples", action="store_true", help="用 Chrome 保存标注页样例")
    main(parser.parse_args())
