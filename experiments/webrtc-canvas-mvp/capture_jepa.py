"""记录旧浏览器策略在原版游戏中实际发出的每个动作及前后画布，供视觉测试。"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

from play2048 import ASSETS, ROOT

OUT = ROOT.parents[1] / ".runtime" / "jepa"
TRACE = ROOT / "jepa_results" / "qwen_4097.json"
REPLAY = """
window.createDriver = async (canvas, palette, receive) => ({
  label: "Qwen3-VL 回放", async start() {}, close() {},
  observe(rev) {
    if (rev) setTimeout(() => receive({type:"key", rev, key:%s[rev-1]}), 0);
  }
});
"""

# 只在测试页包装动作回调。关闭动画后，receive 返回时画布已经稳定。
RECORDER = """
let seed = %d;
Math.random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2**32;
window.recording = [];
Object.defineProperty(window, 'createDriver', {
  set(factory) {
    const wrapped = (board, palette, receive, error) => {
      const snapshot = () => ({
        png: board.toDataURL(),
        cells: board.getAttribute('aria-label').split('，').slice(1).map(v => v === '空' ? 0 : +v),
        score: +document.querySelector('#score').textContent,
        moves: +document.querySelector('#moves').textContent
      });
      return factory(board, palette, action => {
        const before = snapshot();
        const {key, rev} = action;
        receive(action);
        const slide = Board2048.slide(before.cells, key);
        recording.push({...before, key, rev, valid:slide.changed, gain:slide.gain,
                        legal:Board2048.legal(before.cells), after_slide:slide.cells});
        if (!document.querySelector('#over').hidden) recording.push(snapshot());
      }, error);
    };
    Object.defineProperty(window, 'createDriver', {value:wrapped});
  }, configurable:true
});
"""


def capture(seed, files, trace):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        version = browser.version
        page = browser.new_page(reduced_motion="reduce")
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        # 直接提供静态版的原文件，不访问任何现有服务。
        page.route("**/*", lambda r: r.fulfill(path=ROOT / files[urlsplit(r.request.url).path[1:]]))
        if trace:
            page.route("**/driver2048.js", lambda r: r.fulfill(content_type="text/javascript",
                       body=REPLAY % json.dumps(trace["keys"])))
        page.add_init_script(RECORDER % seed)
        page.goto("http://127.0.0.1/index.html")
        page.wait_for_selector("#toggle:enabled")
        page.locator('[data-speed="135"]').evaluate("b => { b.dataset.speed='0'; b.click() }")
        page.click("#toggle")
        page.wait_for_function("!document.querySelector('#over').hidden || "
                               "!document.querySelector('#error').hidden", timeout=120000)
        if errors or page.is_visible("#error"):
            raise RuntimeError((errors, page.inner_text("#error")))
        states = page.evaluate("window.recording")
        browser.close()
        return version, states


def save(out, seed, files, trace, version, states):
    hashes = {file: sha256((ROOT / file).read_bytes()).hexdigest() for file in files.values()}
    if trace:
        assert [s["key"] for s in states[:-1]] == trace["keys"]
        assert all(states[-1][k] == trace[k] for k in ("score", "moves"))
        hashes[TRACE.name] = sha256(TRACE.read_bytes()).hexdigest()
    (out / "frames").mkdir(parents=True, exist_ok=True)
    for i, state in enumerate(states):
        data = base64.b64decode(state.pop("png").split(",", 1)[1])
        state.update(frame=f"frames/{i:04}.png", sha256=sha256(data).hexdigest())
        (out / state["frame"]).write_bytes(data)
    rows = []
    for i, (row, nxt) in enumerate(zip(states, states[1:]), 1):
        assert row["rev"] == i and len(row["cells"]) == 16
        assert row["score"] + row["gain"] == nxt["score"]
        assert row["moves"] + row["valid"] == nxt["moves"]
        assert row["valid"] == (row["sha256"] != nxt["sha256"])
        changes = [(a, b) for a, b in zip(row["after_slide"], nxt["cells"]) if a != b]
        assert changes in ([(0, 2)], [(0, 4)]) if row["valid"] else not changes
        row.update(seed=seed, source=trace["model"] if trace else "browser2048.js",
                   next_frame=nxt["frame"], next_cells=nxt["cells"], next_sha256=nxt["sha256"])
        rows.append(json.dumps(row))
    (out / "actions.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    final = states[-1]
    info = dict(seed=seed, browser=version, source_sha256=hashes, decisions=len(rows),
                invalid=len(rows) - final["moves"], max_tile=max(final["cells"]), final=final)
    (out / "recording.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=4097)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--qwen", action="store_true", help="固定回放仓库记录的 Qwen3-VL 4097 对局")
    args = parser.parse_args()
    files = dict(ASSETS)
    trace = None
    if args.qwen:
        trace = json.loads(TRACE.read_bytes())
        if args.seed != trace["seed"]:
            parser.error("回放需要原始种子 4097")
    else:
        files.update({"driver2048.js": "browser2048.js", "policy2048.bin": "policy2048.bin"})
    out = args.out or OUT / ("qwen" if trace else "old")
    save(out, args.seed, files, trace, *capture(args.seed, files, trace))
