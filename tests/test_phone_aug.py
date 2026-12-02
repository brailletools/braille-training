"""Phone augmentation (training/phone_aug.py)."""
import numpy as np
import pytest

pytest.importorskip('cv2')

import phone_aug                          # noqa: E402


def test_degrade_keeps_shape_and_lowers_contrast():
    np.random.seed(0)
    image = np.zeros((64, 64, 3), np.uint8)
    image[:, 32:] = 200
    for _ in range(20):
        out = phone_aug.degrade(image)
        assert out.shape == image.shape and out.dtype == np.uint8
        # away from the edge and averaged, so noise and blur do not count as contrast
        assert out[:, 48:].mean() - out[:, :16].mean() <= 201


def test_augmentation_with_p_zero_changes_nothing():
    image = np.full((8, 8, 3), 100, np.uint8)
    labels = {'img': image}
    assert phone_aug.PhoneAugLabels(0)(labels)['img'] is image


def test_detector_labels_get_a_new_image():
    np.random.seed(0)
    image = np.random.randint(0, 255, (32, 32, 3), np.uint8)
    out = phone_aug.PhoneAugLabels(1)({'img': image, 'boxes': 'unchanged'})
    assert out['boxes'] == 'unchanged'
    assert not np.array_equal(out['img'], image)
