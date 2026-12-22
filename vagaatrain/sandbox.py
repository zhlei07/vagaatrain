"""Run untrusted Python inside WebAssembly.

The program is a WASI build of CPython. It has no network and can see only a read-only
copy of the standard library. Time is limited by counting executed instructions rather
than seconds, so the same answer gets the same verdict on a fast and a slow machine.
"""

import hashlib
import json
import os
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.14.11/python-3.14.11-wasi_sdk-24.zip"
SHA256 = "b14b2a33a64ab8b48cc21ab0fcc87d6164de8b60edb174d75a031ccea5112a81"
FUEL = 2_500_000_000  # instructions; starting Python and reading the job takes about 1 billion
MEMORY = 128 << 20
OUTPUT = 1 << 16
WALL_SECONDS = 30  # backstop for code that burns time but no instructions; honest code never gets near it
HOST_CALLS = 10_000  # calls out of the sandbox cost real time but almost no instructions
MARK = "\n@@result@@"

# Runs inside the sandbox. It reports what the code returned and never sees the expected
# results, so nothing the code does in there can turn a wrong answer into a right one.
HARNESS = f"""
import json, sys
job = json.loads(sys.argv[1])
space = {{"__name__": "solution"}}
exec(job["code"], space)
results = []
for args in job["inputs"]:
    try:
        results.append(json.dumps(space[job["entry"]](*args), sort_keys=True))
    except Exception:
        results.append(None)
sys.stdout.write({MARK!r} + json.dumps(results))
"""


def runtime_dir() -> Path:
    """Download the pinned runtime once and check its hash."""
    root = Path(os.environ.get("VAGAATRAIN_CACHE", Path.home() / ".cache" / "vagaatrain")) / f"wasi-{SHA256[:12]}"
    if not (root / "ok").exists():
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "python.zip"
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            with urllib.request.urlopen(URL, timeout=60) as r:
                archive.write_bytes(r.read())
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise OSError("the sandbox runtime does not match its pinned hash")
        with zipfile.ZipFile(archive) as z:
            z.extractall(root)
        (root / "ok").touch()
    return root


class TooManyHostCalls(Exception):
    pass


class Sandbox:
    def __init__(self, workers: int | None = None):
        import wasmtime

        self.w, self.root = wasmtime, runtime_dir()
        config = wasmtime.Config()
        config.consume_fuel = True
        config.epoch_interruption = True
        config.cranelift_nan_canonicalization = True
        config.cache = True
        self.engine = wasmtime.Engine(config)
        self.module = wasmtime.Module.from_file(self.engine, str(self.root / "python.wasm"))
        self.linker = wasmtime.Linker(self.engine)
        self.linker.define_wasi()
        self._replace_host_calls()
        self.pool = ThreadPoolExecutor(workers or max(1, (os.cpu_count() or 2) // 2))
        self.lock = threading.Lock()
        self.current = threading.local()
        threading.Thread(target=self._tick, daemon=True).start()

    def _tick(self):
        while True:
            time.sleep(1)
            self.engine.increment_epoch()

    def _replace_host_calls(self):
        """Waiting costs no instructions, so it would escape the limit: refuse it.

        Clock and random numbers are fixed, so that everybody gets the same verdict.
        """
        w = self.w
        i32, i64 = w.ValType.i32(), w.ValType.i64()

        def count():
            self.current.calls += 1  # each run has a thread to itself
            if self.current.calls > HOST_CALLS:
                raise TooManyHostCalls

        def poll(caller, *_):
            count()
            return 52  # "not supported"

        def clock(caller, _id, _precision, pointer):
            count()
            caller["memory"].write(caller, (1_700_000_000 * 10**9).to_bytes(8, "little"), pointer & 0xFFFFFFFF)
            return 0

        def randomness(caller, pointer, length):
            count()
            pointer, length = pointer & 0xFFFFFFFF, length & 0xFFFFFFFF
            if length > 1 << 16:
                return 28  # "invalid argument"
            caller["memory"].write(caller, hashlib.shake_128(b"vagaatrain").digest(length), pointer)
            return 0

        self.linker.allow_shadowing = True
        for name, params, function in (
            ("poll_oneoff", [i32] * 4, poll),
            ("clock_time_get", [i32, i64, i32], clock),
            ("random_get", [i32, i32], randomness),
        ):
            self.linker.define_func("wasi_snapshot_preview1", name, w.FuncType(params, [i32]), function, access_caller=True)

    def run(self, program: str, *args: str, fuel: int = FUEL) -> str | None:
        """Standard output of the program, or None if it crashed or hit a limit."""
        try:
            if any(b"\0" in text.encode() for text in (program, *args)):
                return None
        except UnicodeEncodeError:
            return None
        w, out, size, writes = self.w, [], 0, 0
        self.current.calls = 0

        def write(data: bytes) -> int:
            nonlocal size, writes
            size += len(data)
            writes += 1  # not self.current: output arrives on another thread
            if size > OUTPUT or writes > HOST_CALLS:
                return -1
            out.append(bytes(data))
            return len(data)

        wasi = w.WasiConfig()
        wasi.argv = ["python", "-s", "-P", "-S", "-B", "-c", program, *args]
        # Not -I: that would ignore the fixed hash seed, which keeps runs repeatable.
        wasi.env = [("PYTHONHOME", "/"), ("PYTHONHASHSEED", "0")]
        wasi.preopen_dir(str(self.root / "lib"), "/lib", fs_mutable=False)
        wasi.stdout_custom = write
        store = w.Store(self.engine)
        store.set_limits(memory_size=MEMORY)
        store.set_fuel(fuel)
        store.set_epoch_deadline(WALL_SECONDS)
        store.set_wasi(wasi)
        try:
            with self.lock:
                instance = self.linker.instantiate(store, self.module)
            instance.exports(store)["_start"](store)
        except w.ExitTrap as e:
            if e.code:
                return None
        except Exception:  # a trap, a limit, or a host call given a bad pointer: the run failed
            return None
        finally:
            self.last_fuel = fuel - store.get_fuel()
            store.close()
        return b"".join(out).decode("utf-8", "replace") if size <= OUTPUT else None

    def call(self, code: str, entry: str, inputs: list[list]) -> list[str | None] | None:
        """Results of entry(*args) for each args, as canonical JSON text."""
        out = self.run(HARNESS, json.dumps({"code": code, "entry": entry, "inputs": inputs}))
        try:
            got = json.loads(out[out.rindex(MARK) + len(MARK) :])
        except (AttributeError, ValueError, RecursionError):
            return None  # the output is untrusted, so anything odd is simply a wrong answer
        well_formed = isinstance(got, list) and all(x is None or isinstance(x, str) for x in got)
        return got if well_formed else None

    def map(self, function, items) -> list:
        return list(self.pool.map(function, items))
