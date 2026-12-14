"""Convert an export dir's four TorchScript nets to one safetensors file for the Rust service.

    python rust/export_weights.py <export-dir> <out.safetensors>
"""
import json
import struct
import sys
from pathlib import Path

import torch

NETS = {"policy": "policy", "schupfen": "schupfen", "tichu": "tichu_call", "grand": "grand_tichu_call"}


def main(export_dir: str, out: str) -> None:
    header, blobs, offset = {}, [], 0
    extra = {"featurizer_version": b"", "action_space_version": b"", "use_legal_mask": b""}
    for name, file in NETS.items():
        stamps = dict(extra)
        module = torch.jit.load(str(Path(export_dir) / f"{file}.pt"), _extra_files=stamps)
        if name == "policy":
            header["__metadata__"] = {k: v.decode() for k, v in stamps.items()}
        for key, tensor in module.state_dict().items():
            data = tensor.detach().to(torch.float32).contiguous().numpy().tobytes()
            header[f"{name}.{key}"] = {"dtype": "F32", "shape": list(tensor.shape),
                                       "data_offsets": [offset, offset + len(data)]}
            blobs.append(data)
            offset += len(data)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with open(out, "wb") as fh:
        fh.write(struct.pack("<Q", len(head)) + head + b"".join(blobs))


if __name__ == "__main__":
    main(*sys.argv[1:])
