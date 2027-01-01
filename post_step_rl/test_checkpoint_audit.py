import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .checkpoint_audit import digest, inspect_actor, check_optimizer


class TestCheckpointAudit(unittest.TestCase):
    def test_unpublished_actor_is_evaluation_only(self):
        import torch
        from safetensors.torch import save_file
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("config", "tokenizer", "tokenizer_config"):
                (root/(name+".json")).write_text("{}")
            model = root/"model.safetensors"
            save_file({"w":torch.ones(3)},str(model))
            ref = inspect_actor(root)
            self.assertTrue(inspect_actor(root, ref)["evaluation_only"])
            self.assertFalse((root/"complete.json").exists())
            with self.assertRaises(FileNotFoundError):
                check_optimizer(root)
            for tensor in (torch.zeros(4),torch.ones(3).half(),torch.tensor([0.,1.,float("nan")])):
                save_file({"w":tensor},str(model))
                with self.assertRaises(ValueError):
                    inspect_actor(root, ref)

    def test_partition_integrity(self):
        import torch
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = dict(index=2,version=3,tokens=100,protocol={})
            (root/"complete.json").write_text(json.dumps(meta))
            file = root/"adam-000000.pt"
            file.write_bytes(b"123")
            opt = dict(adam=dict(param_groups=[dict(params=[0])]), parts=[(0,1,3,digest(file))])
            torch.save(dict(meta,optimizer=opt),root/"training.pt")
            self.assertEqual(check_optimizer(root)["verified_parameters"],1)
            file.write_bytes(b"321")
            with self.assertRaisesRegex(ValueError, "partition damage"):
                check_optimizer(root)
