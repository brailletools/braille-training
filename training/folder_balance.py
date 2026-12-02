"""
Folder-balanced sampling (CHECKLIST 15c2). Most Angelina samples come from one book, so
training samples are drawn with replacement, an Angelina sample with weight
1/sqrt(samples in its folder). Angelina's weights add up to its number of samples, so its
share of an epoch, and the epoch's length, stay as they were.

The data preparation scripts write the weights (--folder-weights); the training scripts
draw by them (--folder-weights).
"""

import collections
import json

import numpy as np
from ultralytics.data import build
from ultralytics.data.dataset import YOLODataset

import angelina_data

WEIGHTS_FILE = 'sample_weights.json'    # beside the detector's dataset.yaml


def folder_of(source, image):
    """The folder an Angelina sample is balanced by, such as ('books', 'ola'); None for
    every other source."""
    if source != 'angelina':
        return None
    return image.relative_to(angelina_data.ANGELINA).parts[:2]


def weights(folders):
    """One weight per sample from its folder (None: weight 1)."""
    counts = collections.Counter(f for f in folders if f is not None)
    if not counts:
        return [1.0] * len(folders)
    scale = sum(counts.values()) / sum(n ** 0.5 for n in counts.values())
    return [1.0 if f is None else scale / counts[f] ** 0.5 for f in folders]


class BalancedYOLODataset(YOLODataset):
    """YOLODataset whose training items are drawn by weight instead of in turn. Mosaic
    takes its other images from those recently loaded, so they follow the weights too."""

    weights_file = None     # set by balance_detector_training

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.augment:
            by_name = json.loads(self.weights_file.read_text())
            w = np.array([by_name[_name(f)] for f in self.im_files])
            self.cumulative = np.cumsum(w) / w.sum()
            print(f'folder-balanced sampling over {len(w)} training images')

    def __getitem__(self, index):
        if self.augment:
            index = int(np.searchsorted(self.cumulative, np.random.random(), side='right'))
        return super().__getitem__(index)


def _name(path):
    return str(path).replace('\\', '/').rsplit('/', 1)[-1]


def balance_detector_training(weights_file):
    """Make Ultralytics build BalancedYOLODataset. Validation is unchanged."""
    if not weights_file.exists():
        raise FileNotFoundError(f'{weights_file}: prepare the data with --folder-weights')
    BalancedYOLODataset.weights_file = weights_file
    build.YOLODataset = BalancedYOLODataset
