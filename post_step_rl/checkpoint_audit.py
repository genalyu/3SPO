"""Read-only inspection of a single-file actor after interrupted optimizer I/O."""
import hashlib
import json
from pathlib import Path

from .ledger import require


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_actor(path, reference=None):
    """Validate tensor structure and values. A digest here is not provenance."""
    import torch
    from safetensors import safe_open
    path = Path(path)
    model = path/"model.safetensors"
    require(list(path.glob("*.safetensors")) == [model], "expected a single actor")
    files = {k: digest(path/k) for k in ("config.json", "tokenizer.json", "tokenizer_config.json")}
    if reference is not None:
        require(files == reference["metadata"], "actor or tokenizer configuration drift")
    schema = {}
    with safe_open(str(model), framework="pt", device="cpu") as reader:
        for key in sorted(reader.keys()):
            tensor = reader.get_tensor(key)
            require(tensor.numel() > 0, "empty tensor")
            schema[key] = [str(tensor.dtype), list(tensor.shape)]
            if tensor.is_floating_point():
                for chunk in tensor.reshape(-1).split(1 << 22):
                    require(bool(torch.isfinite(chunk).all()), "nonfinite tensor")
    require(bool(schema), "no tensors")
    if reference is not None:
        require(schema == reference["schema"], "actor schema drift")
    return dict(metadata=files, schema=schema, actor_sha256=digest(model),
                actor_bytes=model.stat().st_size, evaluation_only=True)


def check_optimizer(path):
    """Require a published training state and all checksummed master partitions."""
    import torch
    path = Path(path)
    meta = json.loads((path/"complete.json").read_text())
    state = torch.load(path/"training.pt", weights_only=True, map_location="cpu")
    for key in ("index","version","tokens","protocol"):
        require(meta[key] == state[key], "checkpoint mismatch")
    opt = state["optimizer"]
    expected = opt["adam"]["param_groups"][0]["params"]
    require(expected and expected == list(range(len(expected))), "parameter order")
    pos = 0
    for start, stop, size, sha in opt["parts"]:
        require(start == pos and start < stop <= len(expected), "partition gap")
        part = path/f"adam-{start:06d}.pt"
        require(size > 0 and part.stat().st_size == size and digest(part) == sha, "partition damage")
        pos = stop
    require(pos == len(expected), "missing partitions")
    return dict(index=meta["index"], version=meta["version"], verified_parameters=pos)
