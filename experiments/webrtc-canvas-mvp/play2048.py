"""启动本机 WebRTC 对局，或导出仅含网页和模型权重的独立版本。"""
import argparse
from functools import partial
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
ASSETS = {"index.html": "2048.html", **{f: f for f in (
    "2048.css", "board2048.js", "game2048.js", "palette2048.json",
)}}


def game_action(action):
    from agent import Key
    from vision2048 import KEYS
    if (isinstance(action, Key) and type(action.rev) is int
            and 1 <= action.rev <= 65535 and action.key in KEYS):
        return dict(type="key", rev=action.rev, key=action.key)
    return None


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    files = {**ASSETS, "driver2048.js": "browser2048.js", "policy2048.bin": "policy2048.bin"}
    for dest, src in files.items():
        shutil.copyfile(ROOT / src, folder / dest)


def run(port):
    from aiohttp import web
    from server import app, offer
    from vision2048 import GameAgent, Policy

    policy = Policy()
    server = app()
    assets = {**ASSETS, "": "2048.html", "driver2048.js": "rtc2048.js"}

    async def static(req):
        name = assets.get(req.match_info.get("file", ""))
        if not name:
            raise web.HTTPNotFound()
        return web.FileResponse(ROOT / name, headers={"Cache-Control": "no-cache"})

    async def device(req):
        return web.json_response({"name": policy.name})

    async def redirect(req):
        raise web.HTTPFound("/2048/")

    server.add_routes([
        web.get("/2048", redirect),
        web.get("/2048/", static),
        web.get("/2048/device", device),
        web.post("/2048/offer", partial(offer, factory=partial(GameAgent, policy), validator=game_action)),
        web.get("/2048/{file}", static),
    ])
    print(f"2048  http://127.0.0.1:{port}/2048/  {policy.name}", flush=True)
    web.run_app(server, host="127.0.0.1", port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        export(args.export)
    else:
        run(args.port)
