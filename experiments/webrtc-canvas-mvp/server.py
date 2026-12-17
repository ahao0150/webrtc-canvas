import argparse, asyncio, importlib, json, os, time
from collections import Counter, deque
from pathlib import Path
from itertools import count
from aiohttp import web
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
import aioice.ice

# This fixture is deliberately localhost-only; advertise no LAN candidates.
def local_candidates(use_ipv4, use_ipv6):
    return ["127.0.0.1"] if use_ipv4 else []

if os.environ.get("INTERJECT_LOOPBACK_ONLY") == "1":
    aioice.ice.get_host_addresses = local_candidates
import numpy as np
from agent import Batch, Click, Key, Media, FixtureAgent, SPOTS

ROOT = Path(__file__).resolve().parent
class Session:
    def __init__(self, ms, delay, inject_test, factory, validator=None):
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.pending = {k:deque(maxlen=32) for k in ("audio","video")}
        self.history = deque(maxlen=128)
        self.tasks = set()
        self.count = Counter()
        self.sent = set()
        self.ch = None
        self.ms, self.delay = ms, delay
        self.inject_test = inject_test
        self.agent = factory()
        self.validate = validator or validate_action
        self.queue_age = deque(maxlen=4096)
        self.closed = False
        self.pc.on("track",lambda track: self.spawn(self.recv(track)))
        self.pc.on("datachannel",self.channel)
        self.spawn(self.loop())

    def spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        def done(task):
            self.tasks.discard(task)
            if not task.cancelled() and task.exception():
                self.count["worker_errors"] += 1
                print(repr(task.exception()), flush=True)
        task.add_done_callback(done)

    def channel(self, ch):
        if ch.label != "actions" or self.ch is not None:
            ch.close()
        else:
            self.ch = ch

    async def recv(self, track):
        try:
            while True:
                frame = await track.recv()   # RTP codec decoding happens inside aiortc
                q = self.pending[track.kind]
                if len(q) == q.maxlen:
                    self.count["queue_drops"] += 1
                q.append((time.monotonic(), frame))
                self.count[track.kind+"_rx"] += 1
        except MediaStreamError:
            pass

    async def loop(self):
        while True:
            await asyncio.sleep(self.ms/1000)
            batch_time = time.monotonic()
            events=[]
            for kind,q in self.pending.items():
                while q:
                    at,frame=q.popleft()
                    self.queue_age.append((batch_time-at)*1000)
                    pts=float(frame.pts*frame.time_base) if frame.pts is not None and frame.time_base else None
                    events.append(Media(kind,frame,pts,at))
                    self.count[kind+"_insert"]+=1
            if not events:
                continue
            events.sort(key=lambda e:e.arrival_s)
            self.history.extend((e.kind,e.pts_s,e.arrival_s) for e in events)
            self.count["batches"]+=1
            action=await self.agent.decide(Batch(tuple(events),batch_time))
            message=self.validate(action)
            if action is None:
                continue
            if not message:
                self.count["invalid_agent_actions"]+=1
                continue
            rev=message["rev"]
            if self.ch is None or self.ch.readyState!="open" or rev in self.sent:
                continue
            if self.ch.bufferedAmount > 4096:
                self.count["action_backpressure_drops"]+=1
                continue
            self.sent.add(rev)
            if self.inject_test and rev == 2:
                self.spawn(self.send(message, self.delay/1000))
            else:
                await self.send(message,0)

    async def send(self, msg, delay):
        if delay:
            await asyncio.sleep(delay)
        if self.ch and self.ch.readyState=="open":
            self.ch.send(json.dumps(msg,separators=(",",":")))
            self.count["actions_sent"] += 1
            if self.inject_test and msg["rev"]==1:
                self.ch.send(json.dumps(msg))
                self.ch.send(json.dumps(dict(rev=1, type="unknown")))
                self.count["test_messages_sent"] += 2

    async def close(self):
        if not self.closed:
            self.closed = True
            pending = list(self.tasks)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self.agent = None  # 断开后立即释放会话的 KV 引用
            await self.pc.close()

def validate_action(action):
    if not isinstance(action, (Click, Key)) or type(action.rev) is not int or not 1<=action.rev<=15:
        return None
    if isinstance(action, Click) and type(action.x) is int and type(action.y) is int and (action.x, action.y) in SPOTS:
        return dict(type="click",rev=action.rev,x=action.x,y=action.y)
    if isinstance(action, Key) and action.key=="Enter":
        return dict(type="key",rev=action.rev,key="Enter")
    return None

async def index(req):
    return web.FileResponse(ROOT/"index.html")

async def offer(req, *, factory=None, validator=None, max_sessions=8):
    if req.headers.get("Origin") != "http://"+req.host:
        raise web.HTTPForbidden()
    b = await req.json()
    if not isinstance(b,dict):
        raise web.HTTPBadRequest()
    ms = b.get("batch",40)
    if ms not in (40,80,160) or b.get("type")!="offer":
        raise web.HTTPBadRequest()
    if len(req.app["sessions"]) >= max_sessions:
        raise web.HTTPServiceUnavailable()
    s = Session(ms,850,factory is None and b.get("injectTest") is True,
                factory or req.app["factory"],validator)
    try:
        await s.pc.setRemoteDescription(RTCSessionDescription(sdp=b["sdp"],type="offer"))
        await s.pc.setLocalDescription(await s.pc.createAnswer())
    except Exception:
        await s.close()
        raise web.HTTPBadRequest(text="Invalid WebRTC offer")
    sid = str(next(req.app["next_id"]))
    sessions = req.app["sessions"]
    sessions[sid] = s
    @s.pc.on("connectionstatechange")
    async def disconnected():
        if s.pc.connectionState in ("failed", "closed"):
            await finish(req.app, sid)
    return web.json_response(dict(id=sid,sdp=s.pc.localDescription.sdp,type="answer"))

def snapshot(s):
    q = s.queue_age
    data = dict(s.count,queue_ms_p50=round(float(np.percentile(q,50)),1) if q else None,
        queue_ms_p95=round(float(np.percentile(q,95)),1) if q else None, history_items=len(s.history))
    if isinstance(getattr(s.agent, "metrics", None), dict):
        data["model"] = dict(s.agent.metrics)
    return data

async def finish(app, sid):
    s = app["sessions"].pop(sid, None)
    if s:
        # 对局结束会立刻断开。只暂存最后 8 局的计数，供实测脚本读取。
        if s.validate is not validate_action:
            app["recent"].append((sid, snapshot(s)))
        await s.close()
    return bool(s)

async def stats(req):
    sid = req.match_info["id"]
    s = req.app["sessions"].get(sid)
    data = snapshot(s) if s else dict(req.app["recent"]).get(sid)
    if data is None:
        raise web.HTTPNotFound()
    if req.query.get("brief") == "1" and "model" in data:
        return web.json_response({"model":{k:v for k,v in data["model"].items() if k != "trace"}})
    return web.json_response(data)

async def end(req):
    if req.headers.get("Origin") != "http://"+req.host:
        raise web.HTTPForbidden()
    return web.json_response({"closed":await finish(req.app, req.match_info["id"])})

async def cleanup(app):
    await asyncio.gather(*(s.close() for s in app["sessions"].values()))

def app(factory=FixtureAgent):
    a = web.Application(client_max_size=131072)
    a["sessions"], a["next_id"], a["factory"] = {}, count(), factory
    a["recent"] = deque(maxlen=8)
    a.add_routes([web.get("/",index),web.post("/offer",offer),web.get("/stats/{id}",stats),web.post("/end/{id}",end)])
    a.on_shutdown.append(cleanup)
    return a

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--agent", help="local Python module:Factory; default: agent:FixtureAgent")
    args=parser.parse_args()
    factory=FixtureAgent
    if args.agent:
        module, sep, name=args.agent.partition(":")
        if not sep or not name:parser.error("--agent requires module:Factory")
        factory=getattr(importlib.import_module(module),name)
    web.run_app(app(factory),host="127.0.0.1",port=args.port)

