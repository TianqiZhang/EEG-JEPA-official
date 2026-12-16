"""Read-only CPU export. Pipe stdout over a single trusted SSH session to a private file."""
import hashlib
import io
import json
from pathlib import Path
import sys

import torch


def export(root, stream):
    for seed in (42, 137, 3072):
        folder = root / f"{seed}-A"
        meta = json.loads((folder / "config.json").read_text())
        path = folder / "init.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        h = hashlib.sha256()
        for v in state.values():
            h.update(v.contiguous().numpy().tobytes())
        if (h.hexdigest() != meta["init"] or meta["cfg"]["seed"] != seed
                or meta["cfg"]["arm"] != "A" or meta["cfg"]["stage"] != "screen100"
                or meta["cfg"]["git"] != "bfa46c8b41c11ef3f40a7116be6b4987d3da18c0"):
            raise ValueError("init contract")
        buf = io.BytesIO()
        torch.save({k:v.clone() for k,v in state.items() if k.startswith("context_encoder.")}, buf)
        payload = buf.getvalue()
        header = [seed, h.hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest(),
                  len(payload), hashlib.sha256(payload).hexdigest()]
        stream.write((json.dumps(header)+"\n").encode())
        stream.write(payload)


if __name__ == "__main__":
    torch.set_num_threads(1)
    export(Path("screen100"), sys.stdout.buffer)
