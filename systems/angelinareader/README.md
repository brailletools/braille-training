# angelinareader

| | |
|---|---|
| Source | `code/`, a submodule of https://github.com/IlyaOvodov/AngelinaReader. **No licence is stated**: fetching and running it is subject to the author's rights. Nothing of it is copied or changed here |
| The whole reader | **unavailable** (2026-11-29): the weights cannot be downloaded (README link 404; a fork's link 502). Author: "We are sorry, the model is currently unavailable for download." Ilya Ovodov, 2025-10-03, https://github.com/IlyaOvodov/AngelinaReader/issues/54. Cite published numbers, marked as quoted |
| What runs here | its line forming (`lines.py`) on cells found by another detector |

## Run its line forming

```bash
node bench/run_system.mjs ... --save-cells --out CELLS.json
pixi run python systems/angelinareader/lines.py CELLS.json OUT.json
pixi run python experiments/score_text.py OUT.json
```

Compare layouts on text sets, or against line structure that comes with a dataset. A cell
error rate against a reference laid out by our code favours our layout.
