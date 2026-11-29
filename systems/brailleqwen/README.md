# brailleqwen

| | |
|---|---|
| Model | `ai4bharat/BrailleQwen-2B` on Hugging Face (Apache-2.0), revision in `fetch.sh` |
| Code | `read.py` follows the model card. The authors' benchmark repository states no licence and is not included |
| Reads | an image, writing English text (UEB Grades 1 and 2). No cells, so only text measures apply |
| Training data | about 277k synthetic images (model card). **BrailleBench was their development set** while the training data were designed, so scores on it are probably optimistic. Their paper also reports scores on the 142-photo book set, our held-out set |

## Run

```bash
bash systems/brailleqwen/fetch.sh                      # once, about 5.4 GB
cd systems/brailleqwen && pixi run python read.py --cells CELLS.json --out OUT.json --role seen
cd ../.. && pixi run python experiments/score_text.py OUT.json
```

Not yet run on any image here. The model needs several GB of memory: do not run it while a
model is training on the same machine.
