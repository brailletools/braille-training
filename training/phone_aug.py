"""
Low-contrast phone-photo augmentation for training (CHECKLIST 15c2): mild blur, contrast
and gamma pushed down, light noise. Used by train_detector.py and train_classifier.py with
--phone-aug P, the share of training samples degraded. Never applied to validation images.
"""

import cv2
import numpy as np

BLUR_SIGMA = (0.0, 1.2)       # pixels of the image the model is given
CONTRAST = (0.5, 1.0)         # scale about the image mean; never raises contrast
GAMMA = (0.7, 1.0)            # below 1 brightens and flattens the light areas
NOISE_SIGMA = (0.0, 4.0)      # gray levels, the same on all three channels


def degrade(image):
    """A degraded copy of an H x W x 3 uint8 image, in either channel order. Draws from
    numpy's global generator, which the data loaders seed."""
    out = image.astype(np.float32)
    sigma = np.random.uniform(*BLUR_SIGMA)
    if sigma > 0.1:
        out = cv2.GaussianBlur(out, (0, 0), sigma)
    mean = out.mean()
    out = mean + (out - mean) * np.random.uniform(*CONTRAST)
    out = 255.0 * (np.clip(out, 0, 255) / 255.0) ** np.random.uniform(*GAMMA)
    out += np.random.normal(0.0, np.random.uniform(*NOISE_SIGMA), out.shape[:2])[..., None]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


class PhoneAugPil:
    """torchvision-style transform on a PIL image."""

    def __init__(self, p):
        self.p = p

    def __call__(self, image):
        if np.random.random() >= self.p:
            return image
        from PIL import Image
        return Image.fromarray(degrade(np.asarray(image)))


class PhoneAugLabels:
    """Ultralytics transform: changes the pixels of labels['img'], never the boxes."""

    def __init__(self, p):
        self.p = p

    def __call__(self, labels):
        if np.random.random() < self.p:
            labels['img'] = degrade(labels['img'])
        return labels


def add_to_detector_training(p):
    """Append the augmentation to Ultralytics' training transforms. It has no setting for
    custom ones without the albumentations package, so wrap the function that builds them
    (also called again when mosaic is switched off). Validation does not use it."""
    from ultralytics.data import dataset

    build = dataset.v8_transforms

    def with_phone_aug(*args, **kwargs):
        transforms = build(*args, **kwargs)
        transforms.append(PhoneAugLabels(p))
        print(f'phone augmentation on training images, p={p}')
        return transforms

    dataset.v8_transforms = with_phone_aug
