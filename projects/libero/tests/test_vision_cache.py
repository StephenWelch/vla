import json
import tempfile
import unittest
from pathlib import Path

import torch
from vla_libero import vision_cache as module


class CacheTests(unittest.TestCase):
    def test_features_round_trip_as_bfloat16(self):
        with tempfile.TemporaryDirectory() as directory:
            meta = {
                "version": module.VERSION,
                "total_frames": 5,
                "encoded_frames": 3,
                "keys": ["observation.images.image"],
                "feature_shape": [1, 2, 4],
                "resize_imgs_with_padding": [512, 512],
                "vision_sha256": "x",
            }
            (Path(directory) / "meta.json").write_text(json.dumps(meta))
            values = torch.randn(5, 1, 2, 4).to(torch.bfloat16)
            store = module.open_features(directory, meta["keys"][0], meta, mode="w+")
            store[:] = values.view(torch.uint16).numpy()
            store.flush()
            cache = module._Cache(directory, {"observation.images.image": "camera1"})
            self.assertEqual(cache.policy_keys, {"camera1"})
            read = cache.features("observation.images.image", [2, 0])
            self.assertTrue(torch.equal(read, values[[2, 0]]))
            with self.assertRaises(IndexError):
                cache.features("observation.images.image", [3])

    def test_old_cache_version_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "meta.json").write_text(json.dumps({"version": 0}))
            with self.assertRaises(ValueError):
                module.read_meta(directory)


if __name__ == "__main__":
    unittest.main()
