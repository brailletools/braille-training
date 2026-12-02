#!/usr/bin/env node
// Runs a reader on the evaluation manifest, with a choice of tiling.
//
//   --system yolov8m-braille (default) or ours. 'ours' needs --detector and --classifier and
//   reads with any --tiling; scaled is what the web editor does.
//   --max-det N  most detections one detector call may return (the default of each detector:
//   300 for yolov8m-braille, as it ships, and 2000 for ours).
//   --save-cells keeps each image's cells in the results, for another layout to arrange
//   (systems/angelinareader/lines.py).
//   --pred-shape and --truth-shape (wide|narrow) redraw the system's boxes in the labels'
//   convention for the IoU 0.5 score; make the manifest with the same --box-shape.
//
//   node bench/run_system.mjs --cells CELLS.json --out OUT.json --tiling whole|tiles|scaled
//        [--role dev|seen] [--sets a,b] [--limit N] [--max-det N] [--target-cell-px N | --frozen-target-cell-px N] [--model PATH] [--final]
//
// Same test discipline as eval/run.mjs: held-out sets only with --final, and a changed
// --target-cell-px only on development sets. The output has the same rows as eval/run.mjs, so
// compare_results.py, score_text.py and --summarize read it.

import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

import { detectScaleNormalized, detectTiled, TARGET_CELL_PX, TILE_SIZE } from '../../brailleocr/js/src/tiling.js';
import { selectItems } from '../eval/metrics.js';
import { packageVersion, provenance, readListed, readRecorded, shortPath } from '../eval/provenance.js';
import { CellClassifier } from '../../brailleocr/js/src/classifier.js';
import { CellDetector } from '../../brailleocr/js/src/detector.js';
import { BOX_SHAPES, characterF1, scoreCells } from './score.js';
import { Yolo64Detector } from './yolo64.js';

// the options each reading passes to the detector; --max-det is added below
const detectOpts = { confThreshold: 0.15 };
const TILINGS = {
	whole: (d, im) => d.detect(im.rgb, im.width, im.height, detectOpts),
	tiles: (d, im) => detectTiled(d, im.rgb, im.width, im.height, TILE_SIZE, detectOpts),
	scaled: (d, im, targetCellPx) => detectScaleNormalized(d, im.rgb, im.width, im.height, { ...detectOpts, targetCellPx })
};

const argv = process.argv.slice(2);
const a = {};
for (let i = 0; i < argv.length; i++) {
	if (argv[i].startsWith('--')) a[argv[i].slice(2)] = argv[i + 1]?.startsWith('--') || argv[i + 1] === undefined ? true : argv[++i];
}
const system = a.system ?? 'yolov8m-braille';
if (a['max-det']) detectOpts.maxDet = Number(a['max-det']);
const shapes = { from: a['pred-shape'], to: a['truth-shape'] };
const badShape = Boolean(shapes.from) !== Boolean(shapes.to) || [shapes.from, shapes.to].some((s) => s && !Object.hasOwn(BOX_SHAPES, s));
const badOurs = system === 'ours' && (!a.detector || !a.classifier);
if (!a.cells || !a.out || !Object.hasOwn(TILINGS, a.tiling) || !['ours', 'yolov8m-braille'].includes(system) || badShape || badOurs) {
	console.error('usage: node bench/run_system.mjs --cells FILE --out FILE --tiling whole|tiles|scaled [--role dev] [--limit N]');
	process.exit(2);
}

const repos = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');
const manifestFile = readRecorded(a.cells);
const manifest = JSON.parse(manifestFile.bytes.toString('utf8'));
// --target-cell-px tries a value and so runs only on development sets; --frozen-target-cell-px
// reads with a value already chosen on them (CHECKLIST P3c), on any set.
const targetCellPx = Number(a['frozen-target-cell-px'] ?? a['target-cell-px'] ?? TARGET_CELL_PX);
const { items: chosen, problem } = selectItems(manifest.items, {
	sets: a.sets ? a.sets.split(',') : null,
	role: a.role,
	tuning: Boolean(a['target-cell-px']) && !a['frozen-target-cell-px'],
	final: Boolean(a.final)
});
if (problem) {
	console.error(problem);
	process.exit(2);
}
const per = {};
const items = a.limit ? chosen.filter((i) => (per[i.set] = (per[i.set] ?? 0) + 1) <= Number(a.limit)) : chosen;

// Models are loaded from the bytes that were hashed.
let modelPath;
let modelFiles;
let read;
if (system === 'ours') {
	modelPath = resolve(a.detector);
	const detectorFile = readRecorded(modelPath);
	const classifierFile = readRecorded(resolve(a.classifier));
	modelFiles = { detector: detectorFile.record, classifier: classifierFile.record };
	const detector = await CellDetector.load(detectorFile.bytes);
	const classifier = await CellClassifier.load(classifierFile.bytes);
	// the same steps as readPage() for an upright, front-side photo, with a choice of tiling
	read = async (image) => {
		const boxes = await TILINGS[a.tiling](detector, image, targetCellPx);
		const bits = await classifier.classify(image.rgb, image.width, image.height, boxes);
		return boxes.map((b, i) => ({ ...b, bits: bits[i] }));
	};
} else {
	modelPath = resolve(a.model ?? join(repos, 'retrain/systems/yolov8m-braille/yolov8_braille.onnx'));
	const modelFile = readRecorded(modelPath);
	const classesFile = readRecorded(join(dirname(modelPath), 'classes.txt'));
	modelFiles = { detector: modelFile.record, classes: classesFile.record };
	const classes = classesFile.bytes.toString('utf8').trim().split('\n');
	const ort = createRequire(join(repos, 'brailleocr/js/package.json'))('onnxruntime-web');
	const detector = new Yolo64Detector(ort, await ort.InferenceSession.create(modelFile.bytes), classes);
	read = (image) => TILINGS[a.tiling](detector, image, targetCellPx);
}
const record = provenance({
	script: 'bench/run_system.mjs',
	models: modelFiles,
	inputs: { manifest: manifestFile.record },
	options: {
		system,
		tiling: a.tiling,
		sets: a.sets ? a.sets.split(',') : null,
		role: a.role ?? null,
		limit: a.limit ? Number(a.limit) : null,
		final: Boolean(a.final),
		confThreshold: 0.15,
		maxDet: detectOpts.maxDet ?? null,
		targetCellPx: a.tiling === 'scaled' ? targetCellPx : null,
		boxShapes: shapes,
		saveCells: Boolean(a['save-cells'])
	},
	versions: { sharp: sharp.versions.sharp ?? packageVersion('sharp', import.meta.url), libvips: sharp.versions.vips }
});

const rows = [];
for (const [k, item] of items.entries()) {
	const path = join(item.root ? join(repos, item.root) : join(repos, manifest.data_root), item.image);
	const { data, info } = await sharp(readListed(path, item)).rotate().removeAlpha().toColourspace('srgb').raw().toBuffer({ resolveWithObject: true });
	if (info.width !== item.width || info.height !== item.height) throw new Error(`${item.image}: size does not match the manifest`);
	const image = { rgb: Float32Array.from(data), width: info.width, height: info.height };
	const t0 = Date.now();
	const cells = await read(image);
	const kept = a['save-cells'] ? { cells: cells.map(({ cx, cy, w, h, bits }) => ({ cx, cy, w, h, bits })) } : {};
	rows.push({ ...scoreCells(item, cells, shapes), ...kept, seconds: (Date.now() - t0) / 1000 });
	console.error(`${k + 1}/${items.length}`);
	writeFileSync(a.out, JSON.stringify({ system, boxShapes: shapes, detectorPath: shortPath(modelPath), tiling: a.tiling, targetCellPx: a.tiling === 'scaled' ? targetCellPx : null, provenance: record, rows }));
}
for (const [set, s] of Object.entries(characterF1(rows))) {
	console.log(`${set}: character IoU 0.5, ${s.images} images pooled: precision ${(100 * s.precision).toFixed(1)}%  recall ${(100 * s.recall).toFixed(1)}%  F1 ${(100 * s.f1).toFixed(1)}%`);
}
