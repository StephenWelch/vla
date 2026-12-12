import unittest
from types import SimpleNamespace

import torch
from vla_libero import smolvla_cameras as module


class KeepUsedTests(unittest.TestCase):
    def test_placeholders_and_fully_masked_padded_cameras_are_dropped(self):
        images = ["a", "b", "c", "empty"]
        masks = [
            torch.tensor([True, False]),
            torch.tensor([False, False]),
            torch.tensor([False, False]),
            torch.tensor([False, False]),
        ]
        # Camera "b" has a padding mask that is false everywhere; camera "c" has no
        # padding mask, so it stays without a check; "empty" is a placeholder.
        kept, kept_masks = module.keep_used(images, masks, present=3, padded={1})
        self.assertEqual(kept, ["a", "c"])
        self.assertEqual(len(kept_masks), 2)

    def test_one_camera_stays_when_all_are_masked(self):
        masks = [torch.tensor([False]), torch.tensor([False])]
        kept, _ = module.keep_used(["a", "b"], masks, present=2, padded={0, 1})
        self.assertEqual(kept, ["a"])


class InstallTests(unittest.TestCase):
    def test_patched_policy_leaves_out_the_empty_camera(self):
        policy_class = module.install()
        self.assertIs(module.install(), policy_class)
        features = ["observation.images.camera1", "observation.images.camera2"]
        features += ["observation.images.camera3", "observation.images.empty_camera_0"]
        policy = SimpleNamespace(
            config=SimpleNamespace(
                image_features=features,
                empty_cameras=1,
                resize_imgs_with_padding=None,
            )
        )
        batch = {key: torch.rand(2, 3, 8, 8) for key in features[:2]}
        images, masks = policy_class.prepare_images(policy, batch)
        self.assertEqual(len(images), 2)
        self.assertTrue(all(bool(mask.all()) for mask in masks))


if __name__ == "__main__":
    unittest.main()
