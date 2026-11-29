// One image's scores, from predicted cells and a manifest item. The same measures as
// eval/run.mjs (TODO: make eval/run.mjs use this once no training run depends on it).
import { layoutCellsIntoLines, layoutToUnicodeBraille } from '../../brailleocr/js/src/lineLayout.js';
import { editDistance, matchCells, standardBoxes } from '../eval/metrics.js';

export const brailleOf = (cells) => layoutToUnicodeBraille(layoutCellsIntoLines(cells));

export function scoreCells(item, predicted) {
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
		let correct = 0;
		for (const [i, j] of matches) correct += predicted[i].bits === truth[j].bits;
		row.cellAccuracyDetected = matches.length ? correct / matches.length : null;
		row.cellsWrong = matches.length - correct;
		const ref = brailleOf(standardBoxes(truth));
		row.cellErrorRate = ref.length ? editDistance(ref, brailleOf(predicted)) / ref.length : null;
	}
	return row;
}
