"""Yifeng • local-only match host. Run from the project root via python -m game.server."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import mimetypes
import socket
import time
import traceback
import webbrowser
from http import HTTPStatus
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.datastructures import Headers
from websockets.http11 import Response

from game.match import Match

DIST = Path(__file__).resolve().parent / "dist"
MODES = {"human", "br2", "tree", "trail", "ppo", "raid"}
TICK = .02


def parse_config(c):
    if not isinstance(c, dict):
        raise ValueError("配置错误")
    roles = [c.get(k) for k in ("red", "white")]
    if not all(isinstance(a, str) and a in MODES for a in roles):
        raise ValueError("请选择控制器")
    masses = [c.get(k, 2200) for k in ("redMass", "whiteMass")]
    if any(type(m) is not int or not 1 <= m < 2500 for m in masses):
        raise ValueError("检录质量须为 1 至 2499 克")
    seed = c.get("seed")
    if type(seed) is not int or not 0 <= seed < 1_000_000_000:
        raise ValueError("棋阵编号超出范围")
    return dict(seed=seed, red=roles[0], white=roles[1], redMass=masses[0], whiteMass=masses[1])


class Session:
    def __init__(self, conn):
        self.conn = conn
        self.game = None
        self.status = "empty"
        self.keys = [[0., 0.], [0., 0.]]
        self.last_input = -1.
        self.ready_at = 0.
        self.tick_at = 0.
        self.speed = 1
        self.seq = 0
        self.pause_source = "playing"
        self.hint = ""

    def stop_motion(self):
        self.last_input = -1.
        self.keys = [[0., 0.], [0., 0.]]

    def countdown(self, now, length, hint):
        self.status = "countdown"
        self.ready_at = now + length
        self.hint = hint
        self.stop_motion()

    async def publish(self):
        if self.game is None:
            return
        state = self.game.state()
        state.update(status=self.status, seq=self.seq, speed=self.speed, hint=self.hint,
                     count=max(0, math.ceil(self.ready_at-time.monotonic())) if self.status == "countdown" else 0)
        await self.conn.send(json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")))

    async def message(self, m):
        action = m["type"]
        now = time.monotonic()
        if action == "config":
            config = parse_config(m["config"])
            game = Match(config)
            self.game, self.config = game, config
            self.status, self.seq, self.hint = "lobby", self.seq + 1, ""
            self.speed = 1
            self.stop_motion()
        elif self.game is None:
            return
        elif action == "start" and self.status == "lobby":
            self.countdown(now, 3., "常规赛")
        elif action == "input" and self.status in ("countdown", "playing"):
            d = m.get("keys")
            if isinstance(d, list) and len(d) == 4 and all(type(i) in (float, int) and math.isfinite(i) and abs(i)<=1.01 for i in d):
                self.keys, self.last_input = [d[:2], d[2:]], now
            return
        elif action == "speed" and "human" not in [self.config["red"], self.config["white"]]:
            speed = m.get("speed")
            self.speed = speed if type(speed) is int and speed in (1, 2, 4) else 1
        elif action == "pause" and self.status in ("playing", "countdown"):
            self.pause_source = self.status
            self.status = "paused"
            self.stop_motion()
        elif action == "resume" and self.status == "paused":
            self.stop_motion()
            if self.pause_source == "countdown":
                self.countdown(now, 3., self.hint)
            else:
                self.status, self.tick_at, self.hint = "playing", now, ""
        elif action == "judge" and self.status == "paused":
            if (type(m["side"]) is not int or m["side"] not in (0, 1)
                    or m["action"] not in ("reset", "warning", "penalty", "loss")):
                raise ValueError("无法执行裁判指令")
            if not self.game.judge(m["action"], m["side"]):
                raise ValueError("无法复位，请检查发车区是否有棋子")
            if self.game.state()["phase"] == "finished":
                self.status = "finished"
        else:
            return
        await self.publish()

    async def drive(self):
        while True:
            now = time.monotonic()
            if self.status == "countdown":
                if now >= self.ready_at:
                    self.status, self.tick_at, self.hint = "playing", now, ""
                await self.publish()
            elif self.status == "playing":
                if now-self.last_input > .40:
                    self.stop_motion()
                if now-self.tick_at > .25:
                    self.tick_at = now
                for _ in range(8):
                    if time.monotonic() < self.tick_at:
                        break
                    prev = self.game.state()
                    self.game.step(self.keys)
                    self.tick_at += TICK/self.speed
                    cur = self.game.state()
                    if cur["phase"] == "finished":
                        self.status = "finished"
                        self.stop_motion()
                        break
                    if prev["round"] != cur["round"]:
                        self.countdown(time.monotonic(), 3., "金球加赛")
                        break
                    if prev["resetCount"] != cur["resetCount"]:
                        self.countdown(time.monotonic(), 2., "双方卡滞 · 裁判复位")
                        break
                await self.publish()
            if self.status == "playing":
                await asyncio.sleep(max(.001, min(.02, self.tick_at-time.monotonic())) if self.speed == 1 else .015)
            else:
                await asyncio.sleep(.05)

    async def read(self):
        async for raw in self.conn:
            try:
                await self.message(json.loads(raw))
            except (TypeError, KeyError, IndexError, OverflowError, ValueError) as exc:
                await self.conn.send(json.dumps({"error": str(exc)}, ensure_ascii=False))

    async def run(self):
        tasks = [asyncio.create_task(fn()) for fn in (self.drive, self.read)]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                t.result()
        except ConnectionClosed:
            pass
        except Exception:
            traceback.print_exc()
            await self.conn.close(1011, "Match failed")
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def static(conn, req):
    host = f"127.0.0.1:{conn.local_address[1]}"
    if req.headers.get("Host") != host:
        return conn.respond(HTTPStatus.FORBIDDEN, "Use the local URL")
    name = urlsplit(req.path).path
    if name == "/match":
        if req.headers.get("Origin") != "http://" + host:
            return conn.respond(HTTPStatus.FORBIDDEN, "Local clients only")
        return None
    path = (DIST / ("index.html" if name == "/" else name[1:])).resolve()
    if not path.is_relative_to(DIST) or not path.is_file():
        return conn.respond(HTTPStatus.NOT_FOUND, "Not found")
    data = path.read_bytes()
    mime = {".js": "text/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8",
            ".woff2": "font/woff2"}.get(path.suffix, mimetypes.guess_type(path)[0] or "application/octet-stream")
    headers = Headers({"Content-Type": mime, "Content-Length": str(len(data)), "Cache-Control": "no-cache",
                       "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY"})
    return Response(200, "OK", headers, data)


async def main(args):
    async def client(conn):
        await Session(conn).run()
    if not (DIST / "index.html").exists():
        raise SystemExit("Missing game/dist. Run npm run build in game first.")
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", args.port))
    except OSError:
        if not args.open:
            raise
        sock.bind(("127.0.0.1", 0))
    async with serve(client, sock=sock, process_request=static, compression=None, max_size=8192) as server:
        url = "http://127.0.0.1:%s/" % server.sockets[0].getsockname()[1]
        print("YIFENG  /  PUSH ARENA    " + url + "    Ctrl+C to stop", flush=True)
        if args.open:
            webbrowser.open(url)
        await server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    try:
        asyncio.run(main(parser.parse_args()))
    except KeyboardInterrupt:
        pass
