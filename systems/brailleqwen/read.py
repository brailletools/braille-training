#!/usr/bin/env python3
"""
Run BrailleQwen-2B on the text sets of the evaluation manifest. The model reads an image and
writes English text; it reports no cells.

  cd systems/brailleqwen
  pixi run python read.py --cells CELLS.json --out OUT.json --role seen [--limit N]
  cd ../.. && pixi run python experiments/score_text.py OUT.json

The prompt, greedy decoding and single user turn follow the model card. Same test discipline
as eval/run.mjs: held-out sets run only with --final.
"""

import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2] / 'experiments'))
from provenance import file_record, load_recorded, provenance, read_listed  # noqa: E402

REPOS = Path(__file__).resolve().parents[3]
PROMPT = 'Transcribe the Braille characters shown in this image.'      # from the model card
MAX_NEW_TOKENS = 1024        # the default of the authors' evaluation code (run-evals)


def select(items, role=None, sets=None, final=False, limit=None):
    """The text items a run may read, as eval/metrics.js selectItems does."""
    chosen = [i for i in items if 'text' in i
              and (not sets or i['set'] in sets) and (not role or i['role'] == role)]
    held = sorted({i['set'] for i in chosen if i['role'] == 'held-out'})
    if held and not final:
        if sets or role == 'held-out':
            raise SystemExit(f'{", ".join(held)} is held out; it runs only with --final')
        chosen = [i for i in chosen if i['role'] != 'held-out']
    if limit:
        count = {}
        kept = []
        for i in chosen:
            count[i['set']] = count.get(i['set'], 0) + 1
            if count[i['set']] <= limit:
                kept.append(i)
        chosen = kept
    if not chosen:
        raise SystemExit('no text items selected (the text sets are seen or held-out)')
    return chosen


def row(item, predicted, seconds):
    return {'id': item['id'], 'set': item['set'], 'kind': 'text', 'grade': item['grade'],
            'reference': item['text'], 'predicted_text': predicted, 'seconds': seconds}


def model_files(model_dir):
    """Name and hash of every file of the model folder (weights, configuration, tokenizer)."""
    return {p.relative_to(model_dir).as_posix(): file_record(p)['sha256']
            for p in sorted(model_dir.rglob('*'))
            if p.is_file()
            and not any(part.startswith('.') for part in p.relative_to(model_dir).parts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', required=True, help='manifest from export_eval_manifest.py')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=str(REPOS / 'retrain/systems/brailleqwen/model'))
    ap.add_argument('--role', choices=['dev', 'seen', 'held-out'])
    ap.add_argument('--sets', type=lambda s: s.split(','))
    ap.add_argument('--limit', type=int, help='images per set, for a trial')
    ap.add_argument('--final', action='store_true')
    ap.add_argument('--device', choices=['mps', 'cuda', 'cpu'])
    args = ap.parse_args()

    manifest, manifest_record = load_recorded(args.cells)
    items = select(manifest['items'], args.role, args.sets, args.final, args.limit)

    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = args.device or ('cuda' if torch.cuda.is_available()
                             else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model_dir = Path(args.model)
    model_dir_record = {'files': model_files(model_dir)}
    record = provenance(
        'systems/brailleqwen/read.py', models={'brailleqwen': model_dir_record},
        inputs={'manifest': manifest_record},
        options={'role': args.role, 'sets': args.sets, 'limit': args.limit, 'final': args.final,
                 'device': device, 'prompt': PROMPT, 'maxNewTokens': MAX_NEW_TOKENS},
        packages=('torch', 'torchvision', 'transformers', 'pillow'))
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    revision = model_dir / 'revision.txt'
    out = {'system': 'brailleqwen-2b', 'device': device,
           'revision': revision.read_text().strip() if revision.exists() else None,
           'provenance': record, 'rows': []}
    for k, item in enumerate(items, 1):
        path = REPOS / item.get('root', manifest['data_root']) / item['image']
        data = io.BytesIO(read_listed(path, item))
        image = ImageOps.exif_transpose(Image.open(data)).convert('RGB')
        start = time.time()
        inputs = processor(text=[prompt], images=[[image]], return_tensors='pt').to(device)
        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        text = processor.tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:],
                                          skip_special_tokens=True).strip()
        out['rows'].append(row(item, text, time.time() - start))
        print(f'{k}/{len(items)}', flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
