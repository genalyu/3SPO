"""Use the bundled Java search implementation without importing neural retrievers."""
import json
from pathlib import Path
from types import SimpleNamespace
from jnius import autoclass


class LuceneSearcher:
    def __init__(self, path):
        meta = json.loads((Path(path).parent / "indexed.json").read_text())
        self.blank_ids = meta["blank_ids"]
        self.object = autoclass("io.anserini.search.SimpleSearcher")(str(path))
        self.num_docs = self.object.getTotalNumDocuments()
        if self.num_docs != meta["indexed"] or self.num_docs + len(self.blank_ids) != meta["products"]:
            raise ValueError("index inventory mismatch")

    def search(self, query, k):
        return self.object.search(query, k)

    def doc(self, docid):
        raw = self.object.document(docid).get("raw")
        if json.loads(raw)["id"] != docid:
            raise ValueError("wrong product")
        return SimpleNamespace(raw=lambda: raw)
