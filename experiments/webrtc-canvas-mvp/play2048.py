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
    from protocol2048 import KEYS
    if (isinstance(action, Key) and type(action.rev) is int
            and 1 <= action.rev <= 65535 and action.key in KEYS):
        return dict(type="key", rev=action.rev, key=action.key)
    return None


def export(folder):
    folder.mkdir(parents=True, exist_ok=True)
    files = {**ASSETS, "driver2048.js": "browser2048.js", "policy2048.bin": "policy2048.bin"}
    for dest, src in files.items():
        shutil.copyfile(ROOT / src, folder / dest)


def run(port, vlm=False, allow_repeat=False, jepa=False):
    from aiohttp import web
    from server import app, offer
    if vlm:
        from continuous_vlm import VisionModel
        from vlm2048 import VLMPlayer
        policy = VisionModel(ROOT.parents[1] / ".runtime" / "Qwen3-VL-2B-Instruct")
        factory = partial(VLMPlayer, policy, allow_repeat=allow_repeat)
    elif jepa:
        from jepa2048 import JepaAgent, JepaPolicy
        policy = JepaPolicy()
        factory = partial(JepaAgent, policy)
    else:
        from vision2048 import GameAgent, Policy
        policy = Policy()
        factory = partial(GameAgent, policy)
    server = app()
    assets = {**ASSETS, "": "2048.html", "driver2048.js": "rtc2048.js"}

    async def static(req):
        name = assets.get(req.match_info.get("file", ""))
        if not name:
            raise web.HTTPNotFound()
        return web.FileResponse(ROOT / name, headers={"Cache-Control": "no-cache"})

    async def device(req):
        return web.json_response({"name": policy.name, "vlm": "Qwen3-VL-2B" if vlm else None,
                                  "jepa": jepa})

    async def redirect(req):
        raise web.HTTPFound("/2048/")

    server.add_routes([
        web.get("/2048", redirect),
        web.get("/2048/", static),
        web.get("/2048/device", device),
        web.post("/2048/offer", partial(offer, factory=factory, validator=game_action,
                                        max_sessions=2 if vlm else 8)),
        web.get("/2048/{file}", static),
    ])
    print(f"2048  http://127.0.0.1:{port}/2048/  {policy.name}  {factory.func.__name__}", flush=True)
    web.run_app(server, host="127.0.0.1", port=port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", type=Path)
    mode.add_argument("--vlm", action="store_true", help="Qwen3-VL 本地连续 KV，默认端口 8766")
    mode.add_argument("--jepa", action="store_true", help="JEPA 视觉预测，默认端口 8767")
    parser.add_argument("--allow-repeat", action="store_true", help="对照实验，始终保留全部四个模型候选动作")
    args = parser.parse_args()
    if args.allow_repeat and not args.vlm:
        parser.error("--allow-repeat 需配合 --vlm")
    if args.export:
        export(args.export)
    else:
        port = 8767 if args.jepa else (8766 if args.vlm else 8765)
        run(args.port or port, vlm=args.vlm, allow_repeat=args.allow_repeat, jepa=args.jepa)
