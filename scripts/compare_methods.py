"""Paired sign tests between result files: compare_methods.py REFERENCE.json OTHER.json ..."""
import json, sys
from pathlib import Path
from vagaatrain.rules import sign_test
ref = json.loads(Path(sys.argv[1]).read_text())
for path in sys.argv[2:]:
    x, line = json.loads(Path(path).read_text()), []
    for k in (k for k in ref if k in x and k != "about"):
        up, down = sum(b > a for a, b in zip(ref[k], x[k])), sum(a > b for a, b in zip(ref[k], x[k]))
        p = min(1, 2 * min(sign_test(up, down), sign_test(down, up)))
        line.append(f"{k} {sum(x[k]) / len(x[k]):.3f} (+{up} -{down}, p={p:.3f})")
    print(f"{Path(path).stem:22}", "  ".join(line))
