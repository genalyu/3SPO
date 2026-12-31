import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from .shop_data import fetch


class CatalogTransfer(unittest.TestCase):
    def test_resume(self):
        data = b"123456"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "data.json"
            path.with_suffix(".part").write_bytes(data[:2])
            get = MagicMock()
            response = get.return_value.__enter__.return_value
            response.status_code = 206
            response.headers = {"Content-Range": "bytes 2-5/6"}
            response.iter_content.return_value = [data[2:]]
            fetch(path, len(data), digest, get)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=2-5")
            fetch(path, len(data), digest, get)
            self.assertEqual(get.call_count, 1)
            path.write_bytes(b"123457")
            with self.assertRaises(ValueError):
                fetch(path, len(data), digest, get)
