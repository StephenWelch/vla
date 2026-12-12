"""Skip SmolVLA cameras whose tokens the attention mask removes.

`smolvla_base` expects three cameras. LIBERO has two, so `policy.empty_cameras=1`
adds a black image with a false mask. SigLIP still encodes that image, which is
approximately 31% of the training FLOPs, and attention then ignores its tokens.

`install()` patches `SmolVLAPolicy.prepare_images` to leave out:

- the placeholder images of `empty_cameras`, and
- a real camera whose padding mask is false for all samples in the batch.

The result is the same: masked tokens get zero attention weight, and position
ids count only unmasked tokens. Only the floating-point order of operations can
change.
"""

import functools

_PATCHED = "_vla_skip_unused_cameras"


def keep_used(images, masks, present, padded=()):
    """Return the first `present` images, without those masked for all samples.

    Only the indices in `padded` have a mask from a padding-mask key. Their
    check syncs with the GPU; the other real cameras always stay.
    """
    kept = [
        (image, mask)
        for index, (image, mask) in enumerate(zip(images[:present], masks[:present]))
        if index not in padded or bool(mask.any())
    ]
    if not kept:
        # Attention needs at least one image; keep the first real camera.
        return images[:1], masks[:1]
    return [image for image, _ in kept], [mask for _, mask in kept]


def install():
    """Patch SmolVLA once in this process; return the patched class."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    original = SmolVLAPolicy.prepare_images
    if getattr(original, _PATCHED, False):
        return SmolVLAPolicy

    @functools.wraps(original)
    def prepare_images(self, batch):
        images, masks = original(self, batch)
        keys = [key for key in self.config.image_features if key in batch]
        padded = [i for i, key in enumerate(keys) if f"{key}_padding_mask" in batch]
        return keep_used(images, masks, len(keys), set(padded))

    setattr(prepare_images, _PATCHED, True)
    SmolVLAPolicy.prepare_images = prepare_images
    return SmolVLAPolicy
