#!/usr/bin/env node
// Scores the SHIPPED pipeline (readPage + layout, the code the web editor runs) on the
// held-out sets listed by experiments/export_eval_manifest.py.
//
//   node eval/run.mjs --cells /tmp/eval-cells.json --out /tmp/eval-results.json \
//        [--sets dsbi-test,angelina-uploaded] [--limit 5] [--rotation 0|90|180|270]
//        [--light top|bottom] [--detector PATH] [--classifier PATH] [--target-cell-px N] [--data ../dataset/data] [--iou 0.7]
//        [--role dev|seen|test|held-out] [--final] [--pred-shape wide|narrow --truth-shape wide|narrow]
//
// --pred-shape/--truth-shape redraw our boxes in the labels' convention for the character
// IoU 0.5 score (make the manifest with export_eval_manifest.py --box-shape to match).
//
// --light is the end of the page the light is taken to come from. The default, top, is what
// the web editor does unless the user says otherwise.
//
// Test discipline (AUDIT section I): a tuning option (--iou) only runs on 'dev' sets, and
// held-out sets only run with --final.
//   node eval/run.mjs --summarize /tmp/eval-results.json
//
// The results file says how it was made, in `provenance` (see provenance.js).
//
// Units are stated in every line of the summary. Intervals resample pages.

import { readFileSync, writeFileSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

import { CellDetector } from '../../brailleocr/js/src/detector.js';
import { CellClassifier } from '../../brailleocr/js/src/classifier.js';
import { invertImage, readPage } from '../../brailleocr/js/src/orientation.js';
import { TARGET_CELL_PX } from '../../brailleocr/js/src/tiling.js';
import { layoutCellsIntoLines, layoutToUnicodeBraille } from '../../brailleocr/js/src/lineLayout.js';
import { bootstrapMean, editDistance, matchCells, selectItems, standardBoxes, unturnCell } from './metrics.js';
import { BOX_SHAPES, characterF1, characterMatches, reshape } from '../bench/score.js';
import { packageVersion, provenance, readListed, readRecorded, shortPath } from './provenance.js';

const here = dirname(fileURLToPath(import.meta.url));

function args() {
	const out = {};
	const argv = process.argv.slice(2);
	for (let i = 0; i < argv.length; i++) {
		if (argv[i].startsWith('--')) out[argv[i].slice(2)] = argv[i + 1]?.startsWith('--') || argv[i + 1] === undefined ? true : argv[++i];
	}
	return out;
}

async function loadRgb(source) {
	const { data, info } = await sharp(source).rotate().removeAlpha().toColourspace('srgb').raw().toBuffer({ resolveWithObject: true });
	return { rgb: Float32Array.from(data), width: info.width, height: info.height };
}

const brailleOf = (cells) => layoutToUnicodeBraille(layoutCellsIntoLines(cells));

async function scoreItem(item, image, models, rotationOpt, detectOpts = {}, shapes = {}) {
	const { light = 'top' } = detectOpts;
	const { detector, classifier } = models;
	const t0 = Date.now();
	const page = await readPage(detector, classifier, image, { rotation: rotationOpt, confThreshold: 0.15, ...detectOpts });
	const seconds = (Date.now() - t0) / 1000;
	const predicted = page.cells.map((c) => unturnCell(c, page.rotation, image.width, image.height));
	const truth = item.cells;
	const row = { id: item.id, set: item.set, kind: item.kind ?? null, rotation: page.rotation, predicted: predicted.length, truth: truth.length, seconds };

	if (item.text !== undefined) {
		// Text set (BrailleBench): keep the Braille the reader produced; experiments/score_text.py
		// back-translates and scores it.
		row.braille = brailleOf(predicted);
		row.reference = item.text;
		row.grade = item.grade;
		return row;
	}
	if (item.set === 'not-braille') return row;
	if (item.detection === false) {
		row.detection = false;
	} else {
		const matches = matchCells(predicted, truth);
		row.matched = matches.length;
		row.recall = truth.length ? matches.length / truth.length : null;
		row.precision = predicted.length ? matches.length / predicted.length : null;
		if (truth.every((c) => c.bits)) {
			// Ovodov (2021) character true positives, pooled later by characterF1 (bench/score.js).
			row.charTP = characterMatches(reshape(predicted, shapes.from, shapes.to), truth);
			let correct = 0;
			for (const [i, j] of matches) correct += predicted[i].bits === truth[j].bits;
			row.cellAccuracyDetected = matches.length ? correct / matches.length : null;
			row.cellsWrong = matches.length - correct;
			// Cell error rate: the same layout code on both sides, so what differs is the
			// cells themselves (missed, extra, misread), not how they are arranged.
			const ref = brailleOf(standardBoxes(truth));
			const hyp = brailleOf(predicted);
			row.cellErrorRate = ref.length ? editDistance(ref, hyp) / ref.length : null;
		}
	}
	if (truth.length && truth.every((c) => c.bits)) {
		// Classify the ground-truth boxes on the image as loaded, whose coordinates they are in
		// (readPage turns a copy): isolates the classifier.
		const upright = light === 'bottom' ? invertImage(image) : image;
		const bits = await classifier.classify(upright.rgb, upright.width, upright.height, truth);
		const by = {};
		truth.forEach((c, k) => {
			const side = c.side ?? 'front';
			by[side] ??= { n: 0, ok: 0 };
			by[side].n++;
			by[side].ok += bits[k] === c.bits;
		});
		row.classifyTruth = by;
	}
	return row;
}

function summarize(rows) {
	const lines = [];
	const sets = [...new Set(rows.map((r) => r.set))];
	for (const set of sets) {
		const rs = rows.filter((r) => r.set === set);
		const fmt = (b, pct = true) => (Number.isNaN(b.mean) ? 'n/a' : `${pct ? (100 * b.mean).toFixed(1) + '%' : b.mean.toFixed(2)} [${pct ? (100 * b.lo).toFixed(1) : b.lo.toFixed(2)}, ${pct ? (100 * b.hi).toFixed(1) : b.hi.toFixed(2)}]`);
		lines.push(`\n${set}: ${rs.length} images, ${rs.reduce((s, r) => s + r.truth, 0)} labeled cells`);
		if (rs.every((r) => r.braille !== undefined)) {
			lines.push('  text set: run experiments/score_text.py on this results file for CER and exact match');
			continue;
		}
		if (set === 'not-braille') {
			lines.push(`  images with any detection: ${rs.filter((r) => r.predicted > 0).length} of ${rs.length}; detections: ${rs.reduce((s, r) => s + r.predicted, 0)}`);
			continue;
		}
		const det = rs.filter((r) => r.recall != null);
		if (det.length) {
			lines.push(`  detection recall   (per page, mean, 95% CI over pages): ${fmt(bootstrapMean(det.map((r) => r.recall)))}`);
			lines.push(`  detection precision (per page): ${fmt(bootstrapMean(det.filter((r) => r.precision != null).map((r) => r.precision)))}`);
		}
		const acc = rs.filter((r) => r.cellAccuracyDetected != null);
		if (acc.length) lines.push(`  per-CELL accuracy on detected cells (per page): ${fmt(bootstrapMean(acc.map((r) => r.cellAccuracyDetected)))}`);
		const cer = rs.filter((r) => r.cellErrorRate != null);
		if (cer.length) lines.push(`  cell error rate (Levenshtein over Braille, per page; lower is better): ${fmt(bootstrapMean(cer.map((r) => r.cellErrorRate)))}`);
		const ch = characterF1(rs)[set];
		if (ch) lines.push(`  character IoU 0.5 (Ovodov 2021; pooled over ${ch.images} images, ${ch.tp}/${ch.predicted} predicted, ${ch.tp}/${ch.truth} labeled): precision ${(100 * ch.precision).toFixed(1)}%  recall ${(100 * ch.recall).toFixed(1)}%  F1 ${(100 * ch.f1).toFixed(1)}%`);
		const sides = {};
		for (const r of rs) for (const [side, v] of Object.entries(r.classifyTruth ?? {})) {
			sides[side] ??= { n: 0, ok: 0 };
			sides[side].n += v.n;
			sides[side].ok += v.ok;
		}
		for (const [side, v] of Object.entries(sides)) lines.push(`  classifier on ground-truth boxes, ${side}: ${(100 * v.ok / v.n).toFixed(1)}% per CELL (${v.ok}/${v.n}, pooled)`);
		const secs = rs.map((r) => r.seconds);
		lines.push(`  time per image, Node: median ${secs.sort((a, b) => a - b)[secs.length >> 1].toFixed(1)} s`);
	}
	return lines.join('\n');
}

const a = args();
if (a.summarize) {
	// a bare list is what older versions of score_text.py wrote
	const data = JSON.parse(readFileSync(a.summarize, 'utf8'));
	console.log(summarize(Array.isArray(data) ? data : data.rows));
	process.exit(0);
}
const repos = resolve(here, '..', '..');
const pick = (explicit, name) => explicit ?? [join(repos, 'webeditor/static/models', name), join(repos, 'dataset/models', name)].find(existsSync);
const detectorPath = pick(a.detector, 'cell_detector.onnx');
const classifierPath = pick(a.classifier, 'cell_classifier.onnx');
if (!a.cells || !a.out) {
	console.error('usage: node eval/run.mjs --cells FILE --out FILE [--sets a,b] [--limit N] [--rotation 0|90|180|270] [--light top|bottom]\n       node eval/run.mjs --summarize FILE');
	process.exit(2);
}

const manifestFile = readRecorded(a.cells);
const manifest = JSON.parse(manifestFile.bytes.toString('utf8'));
const dataRoot = a.data ? resolve(a.data) : join(repos, manifest.data_root);
const wanted = a.sets ? a.sets.split(',') : null;
const rotationOpt = Number(a.rotation ?? 0); // the clockwise turn applied to every image
const light = a.light ?? 'top';
const shapes = { from: a['pred-shape'], to: a['truth-shape'] };
if (Boolean(shapes.from) !== Boolean(shapes.to) || [shapes.from, shapes.to].some((x) => x && !Object.hasOwn(BOX_SHAPES, x))) {
	console.error('--pred-shape and --truth-shape must be given together, each wide or narrow');
	process.exit(2);
}
if (!['top', 'bottom'].includes(light)) {
	console.error('--light must be top or bottom');
	process.exit(2);
}
// A property of the detector (the box width it was trained to see), not a setting to tune.
const targetCellPx = a['target-cell-px'] ? Number(a['target-cell-px']) : TARGET_CELL_PX;
const { items: chosen, problem } = selectItems(manifest.items, {
	sets: wanted,
	role: a.role,
	tuning: Boolean(a.iou),
	final: Boolean(a.final)
});
if (problem) {
	console.error(problem);
	process.exit(2);
}
let items = chosen;
if (a.limit) {
	const per = {};
	items = items.filter((i) => (per[i.set] = (per[i.set] ?? 0) + 1) <= Number(a.limit));
}

if (!detectorPath || !classifierPath) throw new Error('no ONNX models found; pass --detector and --classifier');
// The models are loaded from the bytes that were hashed.
const detectorFile = readRecorded(detectorPath);
const classifierFile = readRecorded(classifierPath);
const record = provenance({
	script: 'eval/run.mjs',
	models: { detector: detectorFile.record, classifier: classifierFile.record },
	inputs: { manifest: manifestFile.record },
	options: {
		sets: wanted,
		role: a.role ?? null,
		limit: a.limit ? Number(a.limit) : null,
		final: Boolean(a.final),
		confThreshold: 0.15,
		iouThreshold: a.iou ? Number(a.iou) : null,
		rotation: rotationOpt,
		light,
		targetCellPx,
		boxShapes: shapes,
		data: a.data ? shortPath(dataRoot) : null
	},
	versions: { sharp: sharp.versions.sharp ?? packageVersion('sharp', import.meta.url), libvips: sharp.versions.vips }
});
const models = {
	detector: await CellDetector.load(detectorFile.bytes),
	classifier: await CellClassifier.load(classifierFile.bytes)
};
const rows = [];
// Paths are recorded without anything above the folder holding the repositories, so a results
// file that gets committed doesn't carry anyone's home directory.
function results() {
	return JSON.stringify({ detectorPath: shortPath(detectorPath), classifierPath: shortPath(classifierPath), targetCellPx, rotation: rotationOpt, light, provenance: record, rows });
}
for (const [k, item] of items.entries()) {
	const path = join(item.root ? join(repos, item.root) : dataRoot, item.image);
	const image = await loadRgb(readListed(path, item));
	if (image.width !== item.width || image.height !== item.height) throw new Error(`${item.image}: size ${image.width}x${image.height} does not match the manifest ${item.width}x${item.height}`);
	rows.push(await scoreItem(item, image, models, rotationOpt, { targetCellPx, light, ...(a.iou ? { iouThreshold: Number(a.iou) } : {}) }, shapes));
	if ((k + 1) % 10 === 0 || k + 1 === items.length) {
		console.error(`${k + 1}/${items.length}`);
		writeFileSync(a.out, results());
	}
}
writeFileSync(a.out, results());
console.log(summarize(rows));
