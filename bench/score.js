// One image's scores, from predicted cells and a manifest item. The same measures as
// eval/run.mjs (TODO: make eval/run.mjs use this once no training run depends on it).
import { layoutCellsIntoLines, layoutToUnicodeBraille } from '../../brailleocr/js/src/lineLayout.js';
import { iou } from '../../brailleocr/js/src/nms.js';
import { editDistance, matchCells, standardBoxes } from '../eval/metrics.js';

export const brailleOf = (cells) => layoutToUnicodeBraille(layoutCellsIntoLines(cells));

// Box shapes as (width, height) over the cell pitch: BOX_SHAPES in
// brailleocr/dot_pattern_utils.py.
export const BOX_SHAPES = { wide: [0.75, 1.16], narrow: [0.54, 1.08] };

/**
 * Cells redrawn about their centres from one box convention to another. A fixed factor for
 * each side: nothing is fitted to the labels being scored.
 */
export function reshape(cells, from, to) {
	if (!from || !to || from === to) return cells;
	const [fw, fh] = BOX_SHAPES[from];
	const [tw, th] = BOX_SHAPES[to];
	return cells.map((c) => ({ ...c, w: (c.w * tw) / fw, h: (c.h * th) / fh }));
}

/**
 * Character-level true positives as Ovodov (2021) defines them: a predicted cell and a
 * labeled cell, paired one to one, with box IoU of at least 0.5 and the same six dots.
 * Pairs are taken in order of decreasing IoU.
 */
export function characterMatches(predicted, truth, threshold = 0.5) {
	const pairs = [];
	for (let i = 0; i < predicted.length; i++) {
		for (let j = 0; j < truth.length; j++) {
			if (predicted[i].bits !== truth[j].bits) continue;
			const v = iou(predicted[i], truth[j]);
			if (v >= threshold) pairs.push([v, i, j]);
		}
	}
	pairs.sort((a, b) => b[0] - a[0]);
	const usedP = new Set();
	const usedT = new Set();
	for (const [, i, j] of pairs) {
		if (usedP.has(i) || usedT.has(j)) continue;
		usedP.add(i);
		usedT.add(j);
	}
	return usedP.size;
}

/**
 * Precision, recall and F1 per set, pooled over images. Every predicted cell that is not a
 * true positive is a false positive, and every labeled cell without one a false negative
 * (Ovodov's definition; Li et al. 2020 count recall differently).
 */
export function characterF1(rows) {
	const sets = {};
	for (const r of rows) {
		if (r.charTP === undefined) continue;
		const s = (sets[r.set] ??= { images: 0, tp: 0, predicted: 0, truth: 0 });
		s.images++;
		s.tp += r.charTP;
		s.predicted += r.predicted;
		s.truth += r.truth;
	}
	for (const s of Object.values(sets)) {
		s.precision = s.predicted ? s.tp / s.predicted : 0;
		s.recall = s.truth ? s.tp / s.truth : 0;
		s.f1 = s.tp ? (2 * s.tp) / (s.predicted + s.truth) : 0;
	}
	return sets;
}

/** `shapes` names the box conventions of the system and of the labels, for the IoU score. */
export function scoreCells(item, predicted, shapes = {}) {
	const truth = item.cells;
	const row = { id: item.id, set: item.set, kind: item.kind ?? null, predicted: predicted.length, truth: truth.length };
	if (item.text !== undefined) {
		return { ...row, braille: brailleOf(predicted), reference: item.text, grade: item.grade };
	}
	if (item.set === 'not-braille') return row;
	if (item.detection === false) return { ...row, detection: false };
	const matches = matchCells(predicted, truth);
	row.matched = matches.length;
	row.recall = truth.length ? matches.length / truth.length : null;
	row.precision = predicted.length ? matches.length / predicted.length : null;
	if (truth.every((c) => c.bits)) {
		row.charTP = characterMatches(reshape(predicted, shapes.from, shapes.to), truth);
		let correct = 0;
		for (const [i, j] of matches) correct += predicted[i].bits === truth[j].bits;
		row.cellAccuracyDetected = matches.length ? correct / matches.length : null;
		row.cellsWrong = matches.length - correct;
		const ref = brailleOf(standardBoxes(truth));
		row.cellErrorRate = ref.length ? editDistance(ref, brailleOf(predicted)) / ref.length : null;
	}
	return row;
}
