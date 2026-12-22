"""Command line: `vagaatrain start`, `join`, `chat`, `export`, `exam`, `data`, `status`."""

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

HOME = Path.home() / ".vagaatrain"


def main():
    try:
        run()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot continue: {e}")


def node_options(p):
    p.add_argument("--home", type=Path, default=HOME)
    p.add_argument("--train", action="store_true", help="also train and publish candidates (needs a GPU or Apple Silicon)")
    p.add_argument("--direct", action="store_true", help="faster, but the nodes you connect to can see your IP address")
    p.add_argument("--local", action="store_true", help="only this machine, for experiments")
    p.add_argument("--relay", action="append", help="use this relay instead of the public ones (https://...); repeatable")
    p.add_argument("--idle-after", type=float, default=300, help="work only after this many seconds without input; 0 = always")
    p.add_argument("--rounds", type=int, help="stop after this many rounds")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device")


def run():
    from .network import Network, parse_link

    parser = argparse.ArgumentParser(prog="vagaatrain")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("start", help="define a new network and be its first node")
    node_options(s)
    s.add_argument("--start-in", type=int, default=60, help="seconds until the first round")
    rules = [f for f in fields(Network) if f.name not in ("start", "charter", "protocol")]
    for f in rules:
        s.add_argument("--" + f.name.replace("_", "-"), type=f.type, default=f.default)
    j = sub.add_parser("join", help="take part in a network")
    j.add_argument("link")
    node_options(j)
    for name, text in (("chat", "talk to the newest model"), ("export", "save the newest model as a PEFT adapter"), ("exam", "compare the newest model with the original"),
                       ("data", "save the public training data of the models this node adopted"), ("status", "show this node's history")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--home", type=Path, default=HOME)
        if name in ("chat", "export", "exam"):
            p.add_argument("--device")
        if name == "chat":
            p.add_argument("--prompt", help="ask one question and exit")
        if name in ("export", "data"):
            p.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()

    if a.command in ("start", "join"):
        from .node import Node

        if a.command == "start":
            network, peers = Network(start=int(time.time()) + a.start_in, **{f.name: getattr(a, f.name) for f in rules}), []
        else:
            network, peers = parse_link(a.link)
        if network.beacon == "test" and not a.local:
            raise ValueError("a network with predictable randomness is only for --local experiments")
        print(f"network {network.id[:12]}: {network.model}, one round every {network.length // 60} min", flush=True)
        mode = "local" if a.local else "direct" if a.direct else "private"
        node = Node(network, a.home, peers, mode, a.relay, a.train, a.idle_after, a.batch, a.device)
        (a.home / "link.txt").write_text(node.link())
        print(f"mode: {mode}\njoin link: {node.link()}", flush=True)
        node.run(a.rounds)
        node.net.close()
    elif a.command == "chat":
        from .chat import chat

        chat(a.home, a.prompt, a.device)
    elif a.command == "export":
        from .chat import export

        export(a.home, a.out, a.device)
    elif a.command == "exam":
        from .chat import report

        print(json.dumps(report(a.home, device=a.device), indent=2))
    else:
        states = [json.loads(p.read_text()) for p in sorted(a.home.glob("state-*.json"))]
        if a.command == "status":
            for s in states:
                print(json.dumps({k: s[k] for k in ("champion", "levels", "lineage", "strikes")} | {"units_checked_by_node": s["credits"]}, indent=2))
            return
        from .blobs import BlobStore

        a.out.mkdir(parents=True, exist_ok=True)
        store, saved = BlobStore(a.home / "chunks"), 0
        for x in (x for s in states for x in s["lineage"] if x["data"]):
            try:
                data = store.assemble(x["data"])
            except ValueError:
                print(f"round {x['round']}: not on this machine")
                continue
            (a.out / f"round-{x['round']:06}.jsonl.gz").write_bytes(data)
            saved += 1
        print(f"saved {saved} files to {a.out}")


if __name__ == "__main__":
    main()
