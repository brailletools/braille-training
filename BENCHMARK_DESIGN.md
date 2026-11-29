# Design: a public training and comparison repository (`braille-training`)

Status: proposed 2026-11-28. Stage 1 (this repository, with the existing code) is done; the
rest is not built. Licence: AGPL-3.0.

## Goal

Anyone can run a published Braille reading method, or their own, on the same images and get
comparable numbers with one command. The design follows GLOBEM [1, 2] (a common data
format, methods behind one interface, and a benchmark runner), adapted to methods whose
dependencies conflict.

## Pieces

| Folder | Holds |
|---|---|
| `datasets/` | One adapter per dataset, producing one item format: image, cells and/or text, language, split, role (dev / seen / held-out), licence, how to download. No data is redistributed |
| `systems/` | One folder per method: a description (paper, source, version, licence, status), a script that fetches the authors' code and weights, its own environment, and an adapter |
| `bench/` | The runner and the single scorer |
| `configs/` | Named experiments: which systems on which datasets |
| `training/` | Training our models |

## The interface between a method and the benchmark

A method is a **command**, not a Python class, so each can keep its own environment and
language (ours is JavaScript, AngelinaReader and the VLMs are Python).

    <system command> --manifest items.json --out predictions.jsonl

One prediction per line: item id, seconds, and whichever it can produce:
`cells` (boxes and six-dot patterns, in image pixels), `braille` (Unicode, line-broken),
`text`. The manifest never contains ground truth.

The scorer computes what the outputs and the dataset allow:

| Prediction and truth | Metrics |
|---|---|
| boxes | detection recall and precision |
| cells with dots | per-cell accuracy, cell error rate |
| text, or Braille plus shared back-translation | CER, WER, exact match, normalized exact, chrF, word F1, edit similarity, BLEU |

Anything a method cannot produce is shown as "not applicable", never as zero. Intervals
resample pages. The runner enforces dataset roles, records both code commits and each
method's version and settings, and writes the results table.

## Stages

1. Move the current code, with its tests, in one fresh commit; add the licence.
2. Item and prediction formats, the scorer, and our two model sets as the first two systems.
   Done when it reproduces today's numbers.
3. Add AngelinaReader, BrailleQwen-2B and the `snoop2head` detector. Each needs a check that
   its code and weights run and that their licences allow this use.
4. Wanted (decided 2026-11-28), after stage 3: retrain several methods on common data and
   test on a dataset left out of training. This needs each method's training code and much
   GPU time. Earlier stages must leave room for it: each system may add a training command
   (`--manifest train.json --out model-dir`) beside its reading command, dataset adapters
   give the same items for training as for scoring, splits can hold out a whole dataset, and
   results record what each model was trained on.

## Rules

- Fetch third-party code and weights; do not copy them into the repository.
- A re-implementation, if ever needed, is labeled as one and checked against the paper's
  own numbers first.
- No private photos, research notes or third-party transcriptions.

## Relation to GLOBEM

We take its ideas, not its code. GLOBEM ([code](https://github.com/UW-EXP/GLOBEM), Apache-2.0)
benchmarks depression-detection algorithms on tables of longitudinal behavior features: its
method interface is a scikit-learn style classifier fitted in the same Python process, and its
data loaders are specific to those features. Neither fits images, cell boxes or text, or
methods in other languages. Borrowed: one-command benchmarking, one configuration file per
method, interchangeable datasets, and testing on a dataset left out of training. If any code is
copied later, keep its Apache-2.0 notices (compatible with AGPL-3.0) and say what changed.

## References

1. Xuhai Xu, Han Zhang, Yasaman S. Sefidgar, Yiyi Ren, Xin Liu, Woosuk Seo, Jennifer Brown,
   Kevin Scott Kuehn, Mike A. Merrill, Paula S. Nurius, Shwetak Patel, Tim Althoff, Margaret E.
   Morris, Eve A. Riskin, Jennifer Mankoff, and Anind Dey. 2022. GLOBEM Dataset: Multi-Year
   Datasets for Longitudinal Human Behavior Modeling Generalization. NeurIPS 2022, Datasets and
   Benchmarks Track. https://arxiv.org/abs/2211.02733
2. Xuhai Xu, Xin Liu, Han Zhang, Weichen Wang, Subigya Nepal, Kevin S. Kuehn, Jeremy Huckins,
   Margaret E. Morris, Paula S. Nurius, Eve A. Riskin, Shwetak Patel, Tim Althoff, Andrew
   Campbell, Anind K. Dey, and Jennifer Mankoff. 2022. GLOBEM: Cross-Dataset Generalization of
   Longitudinal Human Behavior Modeling. Proc. ACM Interact. Mob. Wearable Ubiquitous Technol.
   6, 4.

