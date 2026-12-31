"""Windows launcher for a single local game. No remote server or browser extension."""
import argparse
import asyncio
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


FROZEN = getattr(sys, "frozen", False)
HOME = Path(sys.executable if FROZEN else __file__).resolve().parent


def browser():
    for family, executable in (("Microsoft/Edge", "msedge.exe"), ("Google/Chrome", "chrome.exe")):
        for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            if var in os.environ:
                path = Path(os.environ[var]) / family / "Application" / executable
                if path.is_file():
                    return path
    return None


def open_game(url):
    engine = browser()
    if engine:
        # A standalone app window. Lifetime is determined by actual WebSocket
        # connections, since Edge may forward launch requests to a running process.
        if FROZEN:
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        subprocess.Popen([str(engine), "--app=" + url, "--window-size=1520,960",
                          "--no-default-browser-check"], close_fds=True)
    else:
        os.startfile(url)


async def inspect_host(host, server):
    """Exercise static delivery, protocol, controllers and physics without a GUI."""
    import mujoco
    import numpy
    import onnxruntime
    import websockets
    from websockets.asyncio.client import connect
    from game.match import Match

    async with asyncio.timeout(45):
        port = int(host.rsplit(":", 1)[1])
        for asset in ("/", "/arena.js", "/style.css"):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                writer.write(f"GET {asset} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
                await writer.drain()
                headers, data = (await reader.read()).split(b"\r\n\r\n", 1)
                if headers.split()[1] != b"200" or not data:
                    raise RuntimeError(f"Missing frontend asset {asset}")
            finally:
                writer.close()
                await writer.wait_closed()
        async with connect(f"ws://{host}/match", origin=f"http://{host}", proxy=None) as ws:
            config = dict(seed=340, red="tree", white="trail")
            await ws.send(json.dumps(dict(type="config", config=config)))
            first = json.loads(await ws.recv())
            if first["status"] != "lobby" or len(first["pieces"]) != 32:
                raise RuntimeError("Invalid initial state")
            await ws.send('{"type":"start"}')
            while True:
                msg = json.loads(await ws.recv())
                if msg["status"] == "playing" and msg["remaining"] < 119.85:
                    break
            if msg["cars"] == first["cars"] or "ready" in msg["actions"]:
                raise RuntimeError("Dynamic AI is not moving")
        for pair in (("br2", "raid"), ("human", "ppo")):
            game = Match(dict(seed=70, red=pair[0], white=pair[1]))
            for _ in range(16):
                game.step([[1., 0.], [0., 0.]])
            if game.state()["cars"] == first["cars"]:
                raise RuntimeError("No physics response")
            game.ticks = game.limit - 1
            game.step([[0., 0.], [0., 0.]])
            game.step([[0., 0.], [0., 0.]])
            if game.phase != "gold" or game.round != 1:
                raise RuntimeError("No golden goal transition")
    return dict(ok=True, frozen=bool(FROZEN), browser=browser().name if browser() else "default",
                python=sys.version.split()[0], runtime={m.__name__: m.__version__
                    for m in (mujoco, onnxruntime, numpy, websockets)},
                actions=msg["actions"], pieces=len(first["pieces"]), gold=True)


async def run(check):
    from game import server

    server.DIST = HOME / "dist"
    if not (server.DIST / "index.html").is_file():
        raise FileNotFoundError("缺少 dist 资源文件夹，请完整解压整个游戏目录。")
    active = set()
    last_disconnect = None

    async def client(conn):
        nonlocal last_disconnect
        active.add(conn)
        try:
            await server.Session(conn).run()
        finally:
            active.discard(conn)
            last_disconnect = time.monotonic()

    async with server.serve(client, "127.0.0.1", 0, process_request=server.static,
                            compression=None, max_size=8192) as listener:
        host = f"127.0.0.1:{listener.sockets[0].getsockname()[1]}"
        if check:
            return await inspect_host(host, server)
        open_game(f"http://{host}/")
        deadline = time.monotonic() + 90.
        while True:
            await asyncio.sleep(.35)
            if not active:
                # Allow reloads before reclaiming the host.
                if time.monotonic() >= (deadline if last_disconnect is None else last_disconnect + 5.):
                    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", type=Path, default=HOME / "self-test.json")
    args = parser.parse_args()
    try:
        report = asyncio.run(run(args.check))
    except Exception as err:
        report = dict(ok=False, error=str(err), detail=traceback.format_exc())
        if not args.check:
            ctypes.windll.user32.MessageBoxW(None, f"启动失败\n{err}", "弈锋 · PUSH ARENA", 16)
            return 1
    if args.check:
        text = json.dumps(report, ensure_ascii=False, indent=2)
        args.report.write_text(text, encoding="utf8")
        if sys.stdout:
            print(text)
        return int(not report["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
