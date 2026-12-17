"""在真实 Chromium 页面跑模型、检查分数、接管、重开，并保存截图与运行记录。"""
import argparse
import base64
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://127.0.0.1:8765/2048/")
parser.add_argument("--out", type=Path, default=Path("../../.runtime/run"))
parser.add_argument("--steps", type=int, default=80)
parser.add_argument("--seed", type=int, default=2048)
parser.add_argument("--channel", default="chrome")
parser.add_argument("--vlm", action="store_true", help="要求真实 Qwen3-VL CUDA 增量推理")
args = parser.parse_args()
if args.vlm and args.url == "http://127.0.0.1:8765/2048/":
    args.url = "http://127.0.0.1:8766/2048/"
args.out.mkdir(exist_ok=True, parents=True)


def load_stats(response):
    session = response.json()["id"]
    with urllib.request.urlopen(urllib.parse.urljoin(args.url, "/stats/" + session), timeout=5) as r:
        return json.load(r)


def save_frame(name):
    # 验证脚本独立记录无覆盖层的画布快照，不向对局注入输入。
    url = page.locator("#board").evaluate("canvas => canvas.toDataURL()")
    (args.out / name).write_bytes(base64.b64decode(url.split(",", 1)[1]))


def check_vlm(m):
    assert m["name"] == "Qwen3-VL-2B-Instruct" and m["backend"] == "cuda"
    assert len(m["trace"]) == min(m["inferences"], 256)
    if m["inferences"] <= 256:
        assert m["trace"][0]["before"] == 0
    keys = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
    previous = None
    for row in m["trace"]:
        if previous:
            assert row["before"] == previous["after"] and row["rev"] > previous["rev"]
            assert row["next_position"] > previous["next_position"]
        assert row["visual"] == 64 and row["visual"] < row["added"] < 256
        assert row["after"] == row["before"] + row["added"] - row["evicted"] <= m["limit"]
        if m["allow_repeat"] or not row["unchanged"]:
            assert not row["excluded"]
        allowed = [i for i in range(4) if i not in row["excluded"]]
        assert row["key"] == keys[max(allowed, key=row["logits"].__getitem__)]
        previous = row


with sync_playwright() as playwright:
    browser = playwright.chromium.launch(channel=args.channel)
    page = browser.new_page(viewport=dict(width=1280, height=800))
    errors, offers = [], []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("response", lambda res: offers.append(res) if res.url.endswith("/offer") else None)
    page.on("console", lambda msg: print(msg.type, msg.text, flush=True) if msg.type == "error" else None)
    # 仅固定游戏生成方块的随机源。模型仍从视频或画布像素独立预测。
    page.add_init_script(f"""let seed = {args.seed};
        Math.random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;""")
    page.goto(args.url)
    page.wait_for_selector("#toggle:enabled", timeout=15000)
    page.screenshot(path=args.out / "start.png", full_page=True)
    page.click('[data-speed="135"]')
    before = page.locator("#board").screenshot()
    if args.vlm:
        save_frame("frame-0.png")
    start = time.monotonic()
    page.click("#toggle")
    if args.vlm and args.steps >= 20:
        for step in (5, 15):
            page.wait_for_function("""n => +document.querySelector('#moves').textContent >= n ||
                !document.querySelector('#error').hidden || !document.querySelector('#over').hidden""",
                                   arg=step, timeout=60000)
            page.wait_for_timeout(90)
            save_frame(f"frame-{step}.png")
    page.wait_for_function("""n => +document.querySelector('#moves').textContent >= n ||
        !document.querySelector('#error').hidden || !document.querySelector('#over').hidden""",
                           arg=args.steps, timeout=30000 + args.steps * (4000 if args.vlm else 1500))
    elapsed = time.monotonic() - start
    error = page.locator("#error").inner_text()
    assert not error, (error, errors)
    over = page.is_visible("#over")
    if not over:
        page.click("#toggle")
    if args.vlm:
        save_frame("frame-final.png")
    page.screenshot(path=args.out / "playing.png", full_page=True)
    result = dict(seed=args.seed, time_s=round(elapsed, 2), browser=browser.version)
    if offers:
        result["stats"] = load_stats(offers[-1])
    board = page.get_attribute("#board", "aria-label")
    result.update(moves=int(page.inner_text("#moves")), score=int(page.inner_text("#score")),
                  max_tile=max(map(int, re.findall(r"\d+", board.split("，", 1)[1]))),
                  device=page.inner_text("#device"), over=over)
    print(json.dumps({k:v for k,v in result.items() if k != "stats"}, ensure_ascii=False), flush=True)
    if args.vlm:
        model = result["stats"]["model"]
        check_vlm(model)
        print({k:v for k,v in model.items() if k != "trace"}, flush=True)
    assert result["moves"] >= min(20, args.steps) and result["score"] > 0
    assert result["moves"] >= args.steps or over
    assert page.locator("#board").screenshot() != before
    if "WebRTC" in result["device"]:
        stats = result["stats"]
        assert stats["video_rx"] >= result["moves"]
        assert stats["model"]["inferences"] >= stats["actions_sent"] >= result["moves"]
        assert not stats.get("worker_errors") and not stats.get("invalid_agent_actions")
    page.wait_for_timeout(600)
    assert page.get_attribute("#board", "aria-label") == board
    page.set_viewport_size(dict(width=390, height=844))
    page.screenshot(path=args.out / "mobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.click("#reset")
    assert page.inner_text("#moves") == "0" and page.inner_text("#score") == "0"
    assert int(page.inner_text("#best")) >= result["score"]
    for key in ("ArrowDown", "ArrowLeft", "ArrowUp", "ArrowRight"):
        page.keyboard.press(key)
        if page.inner_text("#moves") != "0":
            break
    assert page.inner_text("#moves") == "1"
    page.click("#toggle")
    page.wait_for_function("Number(document.querySelector('#moves').textContent) >= 4", timeout=45000)
    page.keyboard.press("ArrowLeft")
    assert page.inner_text("#status") == "已暂停"
    if args.vlm:
        assert len(offers) == 2
        new_model = load_stats(offers[-1])["model"]
        check_vlm(new_model)
        result["restart_cache_before"] = new_model["trace"][0]["before"]
    assert not errors, errors
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    browser.close()
    print("PASS")
