"""Build a full WebShop Lucene index using the pinned repository product loader."""
import argparse
import ast
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
from tempfile import TemporaryDirectory

from .shop_data import FILES, verify
from .shop_index import document


def loader(source, data):
    # Isolate the unmodified data functions from the web server and NLP imports.
    blob = source.read_bytes()
    if hashlib.sha1(b"blob %d" % len(blob)+bytes([0]) + blob).hexdigest() != "065ae7caac92624b91d744083bb38daf2f38c22c":
        raise ValueError("unexpected engine revision")
    names = {"generate_product_prices", "load_products", "clean_product_keys"}
    tree = ast.parse(blob)
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    env = dict(random=random, json=json, re=re, Decimal=Decimal, defaultdict=defaultdict,
               tqdm=lambda items, **kw: items, HUMAN_ATTR_PATH=data / "items_human_ins.json")
    exec(compile(tree, str(source), "exec"), env)
    return env["load_products"]


def build(data, engine, jar, output):
    if output.exists() or not (data / "verified.json").is_file():
        raise ValueError("existing target or incomplete data")
    for name, spec in FILES.items():
        verify(data/name, *spec)
    random.seed(42)
    items = loader(engine, data)(data/"items_shuffle.json", data/"items_ins_v2.json")[0]
    count = len(items)
    if count <= 100000:
        raise ValueError("sample catalog")
    print("products", count, flush=True)
    with TemporaryDirectory() as temp:
        docs = Path(temp)/"resources"
        docs.mkdir()
        with (docs/"documents.jsonl").open("x") as stream:
            ids, empty = [], []
            for item in items:
                doc = document(item)
                if not doc["contents"].strip():
                    empty.append(doc["id"])
                else:
                    ids.append(doc["id"])
                stream.write(json.dumps(doc) + chr(10))
        del items
        print("blank", len(empty), flush=True)
        index = Path(temp)/"indexes"
        subprocess.run(["java", "-Xmx24g", "-cp", str(jar), "io.anserini.index.IndexCollection",
                        "-collection", "JsonCollection", "-input", str(docs), "-index", str(index),
                        "-generator", "DefaultLuceneDocumentGenerator", "-threads", "1",
                        "-storePositions", "-storeDocvectors", "-storeRaw"], check=True)
        from jnius import autoclass
        directory = autoclass("org.apache.lucene.store.FSDirectory").open(
            autoclass("java.io.File")(str(index)).toPath())
        reader = autoclass("org.apache.lucene.index.DirectoryReader").open(directory)
        try:
            if reader.numDocs() != len(ids) or reader.document(0).get("raw") is None:
                raise ValueError("index mismatch")
            fields = autoclass("java.util.HashSet")()
            fields.add("id")
            for i, expected in enumerate(ids):
                if reader.document(i, fields).get("id") != expected:
                    raise ValueError(f"unexpected index id at {i}")
        finally:
            reader.close()
            directory.close()
        import shutil
        shutil.copytree(index, output)
        if any((output/f.name).stat().st_size != f.stat().st_size for f in index.iterdir()):
            raise ValueError("incomplete index transfer")
        (output.parent/"indexed.json").write_text(json.dumps(dict(products=count, blank_ids=empty, indexed=len(ids), jar=jar.name)))
        print("indexed", len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "engine", "jar", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.data, args.engine, args.jar, args.output)
