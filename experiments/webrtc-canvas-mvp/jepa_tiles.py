"""用原版 Canvas 渲染训练图集。16 格按行依次为空、2、4、…、32768。"""
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
URL = "http://localhost/"


def render():
    # 请求全部在进程内响应。仅替换开局和控制器，保留原版布局、字体与配色。
    assets = {URL + name: ROOT / name for name in (
        "2048.html", "2048.css", "board2048.js", "game2048.js", "palette2048.json"
    )}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.route("**/*", lambda r: r.fulfill(path=assets[r.request.url])
                   if r.request.url in assets else r.abort())
        page.route(URL + "driver2048.js", lambda r: r.fulfill(content_type="text/javascript", body="""
            Board2048.create = () => ({score: 0, moves: 0,
                cells: Array.from({length: 16}, (_, i) => i ? 2 ** i : 0)});
            window.createDriver = async () => ({label: "训练图集"});
        """))
        page.goto(URL + "2048.html")
        page.wait_for_selector("#toggle:enabled")
        board = page.locator("#board")
        if not board.get_attribute("aria-label").endswith("，32768"):
            raise RuntimeError("图集未按指定顺序初始化")
        png = board.evaluate("canvas => canvas.toDataURL()")
        browser.close()
    return base64.b64decode(png.split(",", 1)[1])


if __name__ == "__main__":
    path = ROOT / "jepa_tiles.png"
    path.write_bytes(render())
    print(path)
