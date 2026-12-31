"""Build only the full WebShop index using the vendored engine's document layout."""
import json
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .shop import catalog


def document(item):
    options = ", and ".join(f"{k}: {', '.join(v)}" for k, v in item.get("options", {}).items())
    content = " ".join([item["Title"], item["Description"], item["BulletPoints"][0], options])
    return dict(id=item["asin"], contents=content.lower(), product=item)


def main():
    from web_agent_site.utils import BASE_DIR
    from web_agent_site.engine.engine import load_products
    from pyserini.search.lucene import LuceneSearcher

    paths = catalog(BASE_DIR)
    root = Path(BASE_DIR).resolve().parent / "search_engine"
    target = root / "indexes"
    if target.exists():
        raise FileExistsError(target)
    random.seed(42)
    items = load_products(filepath=paths["file_path"], attrpath=paths["attr_path"],
                          num_products=None, human_goals=True)[0]
    count = len(items)
    if count <= 100000:
        raise ValueError("sample product catalog")
    with TemporaryDirectory(dir=root) as tmp:
        staging = Path(tmp)
        docs = staging / "resources"
        docs.mkdir()
        with (docs / "documents.jsonl").open("x") as stream:
            for item in items:
                stream.write(json.dumps(document(item)) + "\n")
        del items
        index = staging / "index"
        subprocess.run([sys.executable, "-m", "pyserini.index.lucene", "--collection",
                        "JsonCollection", "--input", str(docs), "--index", str(index),
                        "--generator", "DefaultLuceneDocumentGenerator", "--threads", "1",
                        "--storePositions", "--storeDocvectors", "--storeRaw"], check=True)
        reader = LuceneSearcher(str(index))
        try:
            if reader.num_docs != count:
                raise ValueError("incomplete index")
        finally:
            reader.close()
        index.rename(target)
    print("indexed", count, flush=True)


if __name__ == "__main__":
    main()
