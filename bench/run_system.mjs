#!/usr/bin/env node
// Runs another group's reader on the evaluation manifest, with a choice of tiling.
//
//   node bench/run_system.mjs --cells CELLS.json --out OUT.json --tiling whole|tiles|scaled
//        [--role dev|seen] [--sets a,b] [--limit N] [--target-cell-px N] [--model PATH] [--final]
//
// Same test discipline as eval/run.mjs: held-out sets only with --final, and a changed
// --target-cell-px only on development sets. The output has the same rows as eval/run.mjs, so
// compare_results.py, score_text.py and --summarize read it.

import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

import { detectScaleNormalized, detectTiled, TARGET_CELL_PX, TILE_SIZE } from '../../brailleocr/js/src/tiling.js';
import { selectItems } from '../eval/metrics.js';
import { scoreCells } from './score.js';
import { Yolo64Detector } from './yolo64.js';

const TILINGS = {
	whole: (d, im) => d.detect(im.rgb, im.width, im.height, { confThreshold: 0.15 }),
	tiles: (d, im) => detectTiled(d, im.rgb, im.width, im.height, TILE_SIZE, { confThreshold: 0.15 }),
	scaled: (d, im, targetCellPx) => detectScaleNormalized(d, im.rgb, im.width, im.height, { confThreshold: 0.15, targetCellPx })
};

const argv = process.argv.slice(2);
const a = {};
for (let i = 0; i < argv.length; i++) {
	if (argv[i].startsWith('--')) a[argv[i].slice(2)] = argv[i + 1]?.startsWith('--') || argv[i + 1] === undefined ? true : argv[++i];
}
if (!a.cells || !a.out || !Object.hasOwn(TILINGS, a.tiling)) {
	console.error('usage: node bench/run_system.mjs --cells FILE --out FILE --tiling whole|tiles|scaled [--role dev] [--limit N]');
	process.exit(2);
}

const repos = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const manifest = JSON.parse(readFileSync(a.cells, 'utf8'));
const targetCellPx = a['target-cell-px'] ? Number(a['target-cell-px']) : TARGET_CELL_PX;
const { items: chosen, problem } = selectItems(manifest.items, {
	sets: a.sets ? a.sets.split(',') : null,
	role: a.role,
	tuning: Boolean(a['target-cell-px']),
	final: Boolean(a.final)
});
if (problem) {
	console.error(problem);
	process.exit(2);
}
const per = {};
const items = a.limit ? chosen.filter((i) => (per[i.set] = (per[i.set] ?? 0) + 1) <= Number(a.limit)) : chosen;

const modelPath = resolve(a.model ?? join(repos, 'retrain/systems/yolov8m-braille/yolov8_braille.onnx'));
const classes = readFileSync(join(dirname(modelPath), 'classes.txt'), 'utf8').trim().split('\n');
const ort = createRequire(join(repos, 'brailleocr/js/package.json'))('onnxruntime-web');
const detector = new Yolo64Detector(ort, await ort.InferenceSession.create(modelPath), classes);

const rows = [];
for (const [k, item] of items.entries()) {
	const path = join(item.root ? join(repos, item.root) : join(repos, manifest.data_root), item.image);
	const { data, info } = await sharp(path).rotate().removeAlpha().toColourspace('srgb').raw().toBuffer({ resolveWithObject: true });
	if (info.width !== item.width || info.height !== item.height) throw new Error(`${item.image}: size does not match the manifest`);
	const image = { rgb: Float32Array.from(data), width: info.width, height: info.height };
	const t0 = Date.now();
	const cells = await TILINGS[a.tiling](detector, image, targetCellPx);
	rows.push({ ...scoreCells(item, cells), seconds: (Date.now() - t0) / 1000 });
	console.error(`${k + 1}/${items.length}`);
	writeFileSync(a.out, JSON.stringify({ system: 'yolov8m-braille', detectorPath: relative(repos, modelPath), tiling: a.tiling, targetCellPx: a.tiling === 'scaled' ? targetCellPx : null, rows }));
}
