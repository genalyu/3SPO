"""Stage the full WebShop catalog from pinned snapshots with resumable downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import requests


SOURCES = (
    "HongbangYuan/webshop/resolve/0129d4a81dbdb827e76afd20a1e2c38b61098613",
    "YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453",
)
FILES = {
    "items_human_ins.json": (5137548, "cf78667548a71786e1d9049c24b802e48e1084ad4bb021cae56ce1f6d96954a3"),
    "items_ins_v2.json": (186295270, "1d36af476bdb8f82a5da62bd8acdabe54cd8de2fa84010d37da5c4890feb447e"),
    "items_shuffle.json": (5479720229, "2ef591d65df3af89e972ab72468eb82cbf124d876552d9f3678667edd620a6c8"),
}


def verify(path, size, expected):
    if path.stat().st_size != size:
        raise ValueError("wrong size")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("wrong digest")


def fetch(path, size, expected, get=requests.get):
    if path.exists():
        verify(path, size, expected)
        return
    tmp = path.with_suffix(".part")
    tmp.touch(exist_ok=True)
    while tmp.stat().st_size < size:
        offset = tmp.stat().st_size
        end = min(offset + (8 << 20), size) - 1
        for attempt in range(12):
            src = SOURCES[(attempt // 2) % len(SOURCES)]
            host = ("hf-mirror.com", "huggingface.co")[attempt % 2]
            url = f"https://{host}/datasets/{src}/{path.name}?download=true&offset={offset}"
            headers = {"Accept-Encoding": "identity", "Range": f"bytes={offset}-{end}"}
            if size == FILES["items_human_ins.json"][0] and not offset and attempt < 4:
                del headers["Range"]
            status = 0
            try:
                with get(url, headers=headers, stream=True, timeout=(15, 90)) as r:
                    status = r.status_code
                    r.raise_for_status()
                    if r.status_code == 206:
                        if r.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                            raise ValueError("wrong range")
                        limit = end + 1
                    elif r.status_code == 200 and offset == 0:
                        limit = size
                    else:
                        raise ValueError("unexpected response")
                    with tmp.open("ab") as f:
                        for data in r.iter_content(1 << 20):
                            if f.tell() + len(data) > limit:
                                raise ValueError("oversized response")
                            f.write(data)
                    if tmp.stat().st_size != limit:
                        raise ValueError("short response")
                break
            except (requests.RequestException, ValueError) as exc:
                print("retry", attempt, offset, status, type(exc).__name__, flush=True)
                if tmp.stat().st_size > offset:
                    break
                if attempt == 11:
                    raise RuntimeError(f"transfer failed at {offset}") from None
                time.sleep(min(2 ** attempt, 20))
        if tmp.stat().st_size // (256 << 20) > offset // (256 << 20):
            print("bytes", tmp.stat().st_size, flush=True)
    verify(tmp, size, expected)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    for name, spec in FILES.items():
        fetch(root / name, *spec)
        print("verified", spec[0], flush=True)
    instructions = json.loads((root / "items_human_ins.json").read_text())
    rows = [item for items in instructions.values() for item in items]
    if len(rows) != 12251 or sum(bool(r["instruction_attributes"]) for r in rows) != 12087:
        raise ValueError("unexpected instruction population")
    (root / "verified.json").write_text(json.dumps(dict(files=FILES, sources=SOURCES)))


if __name__ == "__main__":
    main()
