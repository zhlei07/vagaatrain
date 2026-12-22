"""VagaaTrain: a volunteer swarm for verified self-training of open models."""

import hashlib
from pathlib import Path

# The charter is part of the protocol: nodes refuse to work for a network with another one.
CHARTER = hashlib.sha256("\n".join((Path(__file__).parent / "CHARTER.md").read_text("utf-8").splitlines()).encode()).hexdigest()
PROTOCOL = 2  # raise this when nodes and coordinators of different versions cannot work together
