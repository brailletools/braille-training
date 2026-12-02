# brailleqwen

| | |
|---|---|
| Model | `ai4bharat/BrailleQwen-2B` on Hugging Face (Apache-2.0), revision in `fetch.sh` |
| Code | `read.py` follows the model card. The authors' benchmark repository states no licence and is not included |
| Reads | an image, writing English text (UEB Grades 1 and 2). No cells, so only text measures apply |
| Training data | 276,717 synthetic images (FineWeb text, Liblouis UEB G1/G2, rendered and degraded); the card says "No real photograph and no BrailleBench image or label was used for training" (model card). **BrailleBench was their development set** while the training data were designed, so scores on it are probably optimistic. The card defines no train/validation split. Whether the 142-photo book set (our held-out set) played any part is not established; their paper also reports scores on it. Size 5.44 GB, 2.72 B parameters (counted), Apache-2.0. Details: `retrain/15c2/ablation/p3c/provenance.md` |

## Run

```bash
bash systems/brailleqwen/fetch.sh                      # once, about 5.4 GB
cd systems/brailleqwen && pixi run python read.py --cells CELLS.json --out OUT.json --role seen
cd ../.. && pixi run python experiments/score_text.py OUT.json
```

Not yet run on any image here. The model needs several GB of memory: do not run it while a
model is training on the same machine.
