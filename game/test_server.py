"""Protocol checks with a virtual clock and one isolated loopback listener.

No browser, built frontend, fixed ports, or external network dependencies.
"""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

from game import server


MANUAL = dict(red="human", white="human", seed=823)


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 100.
        clock = SimpleNamespace(monotonic=lambda: self.now)
        self.enterContext(patch.object(server, "time", clock))
        self.session = server.Session(self)
        self.frame = None
        await self.command("config", config=MANUAL)

    async def send(self, payload):
        self.frame = json.loads(payload)

    async def command(self, message_type, **fields):
        await self.session.message(dict(type=message_type, **fields))

    async def drive_once(self, elapsed=0.):
        """Drive one publication without waiting for the actual tournament clock."""
        self.now += elapsed
        async def end_turn(delay):
            raise StopAsyncIteration()
        with patch.object(server, "asyncio", SimpleNamespace(sleep=end_turn)):
            with self.assertRaises(StopAsyncIteration):
                await self.session.drive()
        return self.frame

    async def play(self):
        await self.command("start")
        self.assertEqual(self.frame["count"], 3)
        await self.drive_once(3.)
        self.assertEqual(self.frame["status"], "playing")

    async def test_bad_configs_preserve_current_match(self):
        previous = self.session.game
        for key, bad in [("seed", -1), ("seed", 10**9), ("seed", True), ("red", "invalid"),
                         ("white", []), ("redMass", False), ("redMass", 0), ("whiteMass", 2500)]:
            with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                await self.command("config", config={**MANUAL, key: bad})
            self.assertIs(self.session.game, previous)
        self.assertEqual(self.frame["seq"], 1)

    async def test_countdown_and_paused_clock(self):
        await self.command("start")
        self.assertEqual((await self.drive_once(1.1))["count"], 2)
        await self.command("pause")
        snapshot = self.frame
        self.assertEqual(await self.drive_once(300.), snapshot)
        await self.command("resume")
        self.assertEqual((self.frame["status"], self.frame["count"]), ("countdown", 3))
        await self.drive_once(3.)
        self.assertEqual(self.frame["remaining"], 120.)
        await self.command("input", keys=[1., 0., -1., 0.])
        await self.drive_once()
        self.assertGreater(self.frame["cars"][0][0], 200)
        self.assertLess(self.frame["cars"][1][0], 2800)
        self.assertEqual(self.frame["remaining"], 119.98)
        await self.command("pause")
        await self.command("input", keys=[1, 1, -1, -1])
        self.assertEqual(self.session.keys, [[0, 0], [0, 0]])
        await self.command("resume")
        await self.drive_once()
        self.assertEqual(self.session.game.command, [(0., 0.), (0., 0.)])

    async def test_input_validation_watchdog_and_manual_speed(self):
        await self.play()
        await self.command("speed", speed=4)
        self.assertEqual(self.session.speed, 1)
        await self.command("input", keys=[.5, 0, 0, -.25])
        self.now += .1
        for keys in [None, [1, 0], [1, True, 0, 0], [0, "1", 0, 0], [0, 0, 0, 1.1],
                     [0, 0, float("nan"), 0], [float("inf"), 0, 0, 0]]:
            await self.command("input", keys=keys)
        self.assertEqual(self.session.keys, [[.5, 0], [0, -.25]])
        await self.drive_once(.31)
        self.assertEqual(self.session.game.command, [(0., 0.), (0., 0.)])
        self.assertEqual(self.frame["remaining"], 119.98)

    async def test_bot_speed_and_new_lobby_reset(self):
        await self.command("config", config=dict(red="tree", white="raid", seed=123))
        for value, expected in [(4, 4), (True, 1), (2, 2), (2.0, 1), (8, 1), (4, 4)]:
            await self.command("speed", speed=value)
            self.assertIs(type(self.frame["speed"]), int)
            self.assertEqual(self.frame["speed"], expected)
        await self.play()
        await self.drive_once()
        self.assertAlmostEqual(self.session.tick_at, self.now + .005)
        await self.command("config", config=MANUAL)
        self.assertEqual((self.frame["seq"], self.frame["speed"], self.frame["status"]), (3, 1, "lobby"))

    async def test_rulings_only_while_paused_and_final_loss(self):
        await self.play()
        await self.command("judge", action="penalty", side=0)
        await self.command("pause")
        self.assertEqual(self.frame["penalties"], [0, 0])
        for side in [False, 1., "1", 2, -1]:
            with self.assertRaises(ValueError):
                await self.command("judge", action="loss", side=side)
        await self.command("judge", action="warning", side=0)
        self.assertEqual(self.frame["warnings"], [1, 0])
        await self.command("judge", action="warning", side=0)
        await self.command("judge", action="penalty", side=1)
        self.assertEqual(self.frame["score"], [-5, -5])
        await self.command("judge", action="reset", side=0)
        self.assertEqual(self.frame["resetCount"], 1)
        await self.command("judge", action="loss", side=1)
        self.assertEqual((self.frame["status"], self.frame["winner"]), ("finished", 0))
        await self.command("resume")
        self.assertEqual(self.session.status, "finished")

    async def test_automatic_gold_countdown_and_regulation_finish(self):
        for penalty in (False, True):
            await self.command("config", config=MANUAL)
            await self.play()
            g = self.session.game
            if penalty:
                g.judge("penalty", 1)
            g.ticks = g.limit - 1
            await self.drive_once()
            if penalty:
                self.assertEqual((self.frame["status"], self.frame["winner"]), ("finished", 0))
            else:
                self.assertEqual((self.frame["status"], self.frame["phase"], self.frame["count"]),
                                 ("countdown", "gold", 3))
                self.assertEqual(self.frame["remaining"], 60)


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        dist = Path(self.enterContext(TemporaryDirectory())).resolve() / "dist"
        dist.mkdir()
        (dist / "index.html").write_text("弈锋", encoding="utf8")
        (dist / "app.js").write_bytes(b"void 0")
        (dist.parent / "outside.txt").write_bytes(b"fixture")
        self.enterContext(patch.object(server, "DIST", dist))

        async def client(conn):
            await server.Session(conn).run()
        listener = await self.enterAsyncContext(serve(
            client, "127.0.0.1", 0, process_request=server.static, compression=None, max_size=8192))
        self.port = listener.sockets[0].getsockname()[1]
        self.host = f"127.0.0.1:{self.port}"
        self.origin = "http://" + self.host
        self.uri = "ws://" + self.host + "/match"

    async def get(self, path, host=None):
        async with asyncio.timeout(4):
            reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
            try:
                writer.write(f"GET {path} HTTP/1.1\r\nHost: {host or self.host}\r\nConnection: close\r\n\r\n".encode())
                await writer.drain()
                header, body = (await reader.read()).split(b"\r\n\r\n", 1)
                return int(header.split()[1]), header.lower(), body
            finally:
                writer.close()
                await writer.wait_closed()

    async def test_local_assets_and_document_root(self):
        status, headers, body = await self.get("/")
        self.assertEqual((status, body.decode()), (200, "弈锋"))
        self.assertIn(b"x-content-type-options: nosniff", headers)
        self.assertIn(b"x-frame-options: deny", headers)
        status, headers, body = await self.get("/app.js?v=2")
        self.assertEqual((status, body), (200, b"void 0"))
        self.assertIn(b"content-type: text/javascript", headers)
        for path in ("/missing.js", "/../outside.txt"):
            self.assertEqual((await self.get(path))[0], 404)
        self.assertEqual((await self.get("/", "example.invalid"))[0], 403)

    async def test_local_websocket_requires_exact_origin(self):
        for origin in (None, "https://example.invalid", "null"):
            with self.assertRaises(InvalidStatus) as err:
                async with connect(self.uri, origin=origin, proxy=None):
                    self.fail("Unexpected WebSocket connection")
            self.assertEqual(err.exception.response.status_code, 403)

    async def test_invalid_messages_recover_and_tabs_are_independent(self):
        async with asyncio.timeout(6):
            async with connect(self.uri, origin=self.origin, proxy=None) as one, \
                       connect(self.uri, origin=self.origin, proxy=None) as two:
                for raw in ["{", "[]", "{}", '{"type":"config","config":null}']:
                    await one.send(raw)
                    self.assertIn("error", json.loads(await one.recv()))
                for conn, seed in [(one, 137), (two, 249)]:
                    await conn.send(json.dumps(dict(type="config", config=dict(MANUAL, seed=seed))))
                    state = json.loads(await conn.recv())
                    self.assertEqual((state["seed"], state["status"], state["seq"]), (seed, "lobby", 1))
                await one.send('{"type":"start"}')
                while (state := json.loads(await one.recv()))["status"] == "lobby":
                    pass
                self.assertEqual((state["seed"], state["status"]), (137, "countdown"))
                # An idle lobby sends no periodic frames. Starting it must
                # preserve its own board while the first tab is counting down.
                await two.send('{"type":"start"}')
                second = json.loads(await two.recv())
                self.assertEqual((second["seed"], second["status"]), (249, "countdown"))
