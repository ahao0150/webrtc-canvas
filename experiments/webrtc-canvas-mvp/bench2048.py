"""在真实 Chromium 页面跑模型、检查分数、接管、重开，并保存截图与运行记录。"""
import argparse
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
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)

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
    start = time.monotonic()
    page.click("#toggle")
    page.wait_for_function("""n => +document.querySelector('#moves').textContent >= n ||
        !document.querySelector('#error').hidden || !document.querySelector('#over').hidden""",
                           arg=args.steps, timeout=20000 + args.steps * 1500)
    elapsed = time.monotonic() - start
    error = page.locator("#error").inner_text()
    assert not error, (error, errors)
    over = page.is_visible("#over")
    if not over:
        page.click("#toggle")
    page.screenshot(path=args.out / "playing.png", full_page=True)
    result = dict(seed=args.seed, time_s=round(elapsed, 2), browser=browser.version)
    if offers:
        session = offers[-1].json()["id"]
        with urllib.request.urlopen(urllib.parse.urljoin(args.url, "/stats/" + session), timeout=5) as r:
            result["stats"] = json.load(r)
    board = page.get_attribute("#board", "aria-label")
    result.update(moves=int(page.inner_text("#moves")), score=int(page.inner_text("#score")),
                  max_tile=max(map(int, re.findall(r"\d+", board.split("，", 1)[1]))),
                  device=page.inner_text("#device"), over=over)
    print(json.dumps(result, ensure_ascii=False), flush=True)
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
    page.wait_for_function("Number(document.querySelector('#moves').textContent) >= 4", timeout=15000)
    page.keyboard.press("ArrowLeft")
    assert page.inner_text("#status") == "已暂停"
    assert not errors, errors
    (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    browser.close()
    print("PASS")
