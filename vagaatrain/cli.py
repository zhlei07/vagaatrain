"""Command line: `vagaatrain serve`, `join`, `chat`, `export`, `status`."""

import argparse
import json
import urllib.request
from dataclasses import fields
from pathlib import Path


def main():
    try:
        run()
    except OSError as e:  # includes HTTP errors
        raise SystemExit(f"cannot complete the request: {e}")


def run():
    parser = argparse.ArgumentParser(prog="vagaatrain")
    sub = parser.add_subparsers(dest="command", required=True)

    from .coordinator import Config

    s = sub.add_parser("serve", help="run a coordinator")
    s.add_argument("--home", type=Path, default=Path("runs/coordinator"))
    s.add_argument("--host", default="127.0.0.1", help="address to listen on")
    s.add_argument("--port", type=int, default=4662)
    s.add_argument("--public", help="host:port to put in the join link")
    s.add_argument("--device")
    for f in fields(Config):
        s.add_argument("--" + f.name.replace("_", "-"), type=f.type, default=f.default)

    j = sub.add_parser("join", help="contribute this machine")
    j.add_argument("link")
    j.add_argument("--home", type=Path, default=Path.home() / ".vagaatrain")
    j.add_argument("--idle-after", type=float, default=300, help="work only after this many seconds without input; 0 = always")
    j.add_argument("--share-host", default="127.0.0.1", help="address for sharing chunks; 0.0.0.0 to share with other machines")
    j.add_argument("--no-share", action="store_true")
    j.add_argument("--batch", type=int, default=64)
    j.add_argument("--device")

    for name, text in (("chat", "talk to the newest model"), ("export", "save the newest model as a PEFT adapter")):
        m = sub.add_parser(name, help=text)
        m.add_argument("link", nargs="?", help="join link; leave out to use the copy this node keeps")
        m.add_argument("--home", type=Path, default=Path.home() / ".vagaatrain")
        m.add_argument("--device")
        if name == "chat":
            m.add_argument("--prompt", help="ask one question and exit")
        else:
            m.add_argument("--out", type=Path, required=True)

    d = sub.add_parser("data", help="download all training data of a run")
    d.add_argument("link")
    d.add_argument("--home", type=Path, default=Path.home() / ".vagaatrain")
    d.add_argument("--out", type=Path, required=True)

    t = sub.add_parser("status", help="show a run")
    t.add_argument("link")
    a = parser.parse_args()

    if a.command == "serve":
        from .coordinator import Coordinator, serve
        from .engine import Engine
        from .sandbox import Sandbox

        config = Config(**{f.name: getattr(a, f.name) for f in fields(Config)})
        a.home.mkdir(parents=True, exist_ok=True)
        engine = Engine(config.model, config.revision, a.device, config.rank)
        coordinator = Coordinator(a.home, config, engine, Sandbox())
        server = serve(coordinator, a.host, a.port)
        link = f"vagaatrain://{a.public or f'{a.host}:{server.server_port}'}/{coordinator.identity.id}"
        (a.home / "link.txt").write_text(link)
        print(f"join link: {link}", flush=True)
        coordinator.run()
        import time

        time.sleep(15)  # let nodes see that the run has finished
    elif a.command == "join":
        from .worker import Worker

        try:
            Worker(a.link, a.home, None if a.no_share else a.share_host, a.idle_after, a.batch, a.device).run()
        except KeyboardInterrupt:
            pass
    elif a.command == "data":
        from .worker import Worker

        Worker(a.link, a.home, share_host=None).download_data(a.out)
    elif a.command == "chat":
        from .chat import chat

        chat(a.home, a.link, a.prompt, a.device)
    elif a.command == "export":
        from .chat import export

        export(a.home, a.link, a.out, a.device)
    else:
        from .worker import parse_link

        with urllib.request.urlopen(parse_link(a.link)[0] + "/status", timeout=20) as r:
            print(json.dumps(json.loads(r.read()), indent=2))


if __name__ == "__main__":
    main()
