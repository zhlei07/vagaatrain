"""Encrypted peer-to-peer transport on iroh (QUIC), private by default.

Private mode: both UDP sockets are bound to the loopback address, so there is no address
that a peer could learn or reach. All traffic goes through relays, which see IP addresses
and traffic volume but only encrypted content. Direct mode lets iroh punch through NATs,
which is faster and shows your IP address to the peers you connect to.

An address is "<endpoint id>@<relay>". It never contains an IP address of a node. Relays
are only used if they are on our own list: otherwise a stranger could name a server of
theirs as "relay" and collect the IP address of everyone who tries to reach them.
"""

import asyncio
import inspect
import json
import re
import secrets
import threading
from pathlib import Path

import iroh

from .blobs import CHUNK
from .identity import MAX_RECORD, private_file

MAX_REQUEST = 8 << 10
MAX_REPLY = CHUNK + 1024
MAX_CONNECTIONS = 128
STREAMS = 8  # at once per connection
SENDS = 64  # chunks in memory at once
PER_CALLER = 4  # replies at once, and connections, for one peer
PIECE, PIECE_SECONDS = 64 << 10, 5  # a peer that reads more slowly than this is cut off
MODES = ("private", "direct", "local")  # local: loopback only and no relay, for tests


async def _wait(value):
    return await value if inspect.isawaitable(value) else value


def default_relays() -> list[str]:
    return iroh.RelayMode.default_mode().relay_map().urls()


class _Closed(iroh.Preset):
    """No socket that other machines can reach. IPv6 needs its own line, or it stays open."""

    def apply(self, builder):
        builder.apply_minimal()
        builder.bind_addr("127.0.0.1:0")
        builder.bind_addr("[::1]:0")


class Net:
    def __init__(self, network_id: str, key: Path, answer, mode: str = "private", relays: list[str] | None = None):
        """answer(operation, argument, caller) returns the bytes to send back, or None."""
        assert mode in MODES
        self.alpn = b"vagaatrain/" + network_id[:32].encode()
        self.answer, self.mode = answer, mode
        self.relays = [] if mode == "local" else [self._relay(r) for r in relays or default_relays()]
        self.secret = private_file(key, lambda: secrets.token_bytes(32))
        self.links: dict[str, object] = {}
        self.open = 0
        self.callers: dict[str, list] = {}  # caller -> [connections, semaphore]
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._run(self._start(), 40)

    @staticmethod
    def _relay(url: str) -> str:
        if not re.fullmatch(r"https://[\w.:-]+/?", url):
            raise ValueError(f"not a relay address: {url}")
        return url.rstrip("/").rstrip(".")

    def _run(self, job, timeout: float):
        future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(job, timeout), self.loop)
        try:
            return future.result()
        except (iroh.IrohError, TimeoutError, asyncio.TimeoutError) as e:
            raise OSError(f"{type(e).__name__}: {e}") from None

    async def _start(self):
        relay_mode = iroh.RelayMode.disabled() if self.mode == "local" else iroh.RelayMode.custom_from_urls([r + "/" for r in self.relays])
        self.endpoint = await iroh.Endpoint.bind(iroh.EndpointOptions(
            preset=iroh.preset_minimal() if self.mode == "direct" else _Closed(), relay_mode=relay_mode, secret_key=self.secret,
            alpns=[self.alpn], key_exchange=iroh.KeyExchange.REQUIRE_POST_QUANTUM,
        ))
        if self.mode != "direct" and not all(s.startswith(("127.0.0.1:", "[::1]:")) for s in await _wait(self.endpoint.bound_sockets())):
            raise RuntimeError("refusing to start: a socket is open to the network in private mode")
        self.id = bytes((await _wait(self.endpoint.id())).to_bytes()).hex()
        if self.mode != "local":
            await self.endpoint.online()
        self.chunks, self.small = asyncio.Semaphore(SENDS), asyncio.Semaphore(SENDS)
        self.accepting = asyncio.ensure_future(self._accept())

    @property
    def address(self) -> str:
        a = self.endpoint.addr()
        if self.mode == "local":
            return f"{self.id}@{next(x for x in a.direct_addresses() if x.startswith('127.'))}"
        return f"{self.id}@{(a.relay_url() or self.relays[0]).rstrip('/').rstrip('.')}"

    def parse(self, address: str):
        """Raises ValueError unless we may safely connect to this address."""
        node, _, place = address.partition("@")
        if not re.fullmatch(r"[0-9a-f]{64}", node) or node == self.id:
            raise ValueError("bad address")
        if self.mode == "local":
            if not re.fullmatch(r"127\.0\.0\.1:\d{1,5}", place):
                raise ValueError("bad address")
            return iroh.EndpointAddr(iroh.EndpointId.from_bytes(bytes.fromhex(node)), None, [place])
        if place not in self.relays:
            raise ValueError("that relay is not on our list")
        return iroh.EndpointAddr(iroh.EndpointId.from_bytes(bytes.fromhex(node)), place + "/", [])

    # ---- client -------------------------------------------------------------
    def ask(self, address: str, operation: str, argument=None, timeout: float = 30) -> bytes | None:
        """One request to a peer. None if it has no answer; OSError if it cannot be reached."""
        try:
            target = self.parse(address)
        except (ValueError, iroh.IrohError) as e:
            raise OSError(str(e)) from None
        return self._run(self._ask(address, target, operation, argument), timeout)

    async def _ask(self, address, target, operation, argument):
        link = self.links.get(address)
        if link is None or await _wait(link.close_reason()) is not None:
            link = self.links[address] = await self.endpoint.connect(target, self.alpn)
            for old in list(self.links)[:-64]:
                self.links.pop(old).close(0, b"")
        try:
            stream = await link.open_bi()
            await stream.send().write_all(json.dumps([operation, argument]).encode())
            await stream.send().finish()
            reply = bytes(await stream.recv().read_to_end(MAX_REPLY))
        except BaseException:
            self.links.pop(address, None)
            raise
        return reply[1:] if reply[:1] == b"+" else None

    # ---- server -------------------------------------------------------------
    async def _accept(self):
        while (incoming := await self.endpoint.accept_next()) is not None:
            if self.open >= MAX_CONNECTIONS:
                await _wait(incoming.refuse())
                continue
            self.open += 1
            asyncio.ensure_future(self._serve(incoming))

    async def _serve(self, incoming):
        caller = None
        try:
            link = await asyncio.wait_for(self._handshake(incoming), 20)
            name = bytes((await _wait(link.remote_id())).to_bytes()).hex()
            entry = self.callers.setdefault(name, [0, asyncio.Semaphore(PER_CALLER)])  # shared by all its connections
            if entry[0] >= PER_CALLER:
                link.close(0, b"")
                return
            entry[0] += 1
            caller = name
            await _wait(link.set_max_concurrent_bi_streams(STREAMS))
            while True:
                stream = await asyncio.wait_for(link.accept_bi(), 300)
                asyncio.ensure_future(self._reply(stream, caller, entry[1]))
        except Exception:  # whatever a stranger does ends only their own connection
            pass
        finally:
            self.open -= 1
            if caller:
                self.callers[caller][0] -= 1
                if not self.callers[caller][0]:
                    del self.callers[caller]

    @staticmethod
    async def _handshake(incoming):
        return await (await _wait(incoming.accept())).connect()

    async def _reply(self, stream, caller: str, turn):
        try:
            async with asyncio.timeout(60):
                operation, argument = json.loads(bytes(await stream.recv().read_to_end(MAX_REQUEST)))
                # Chunks wait in their own queue, so slow downloads cannot hold up the news.
                async with turn, self.chunks if operation == "chunk" else self.small:
                    data = await asyncio.to_thread(self.answer, operation, argument, caller)
                    data = b"-" if data is None else b"+" + data
                    for i in range(0, len(data), PIECE):
                        await asyncio.wait_for(stream.send().write_all(data[i : i + PIECE]), PIECE_SECONDS)
                    await stream.send().finish()
        except Exception:
            pass

    def close(self):
        try:
            self._run(self.endpoint.close(), 10)
        except OSError:
            pass


assert MAX_RECORD * 16 < MAX_REPLY  # a reply can hold a batch of records
