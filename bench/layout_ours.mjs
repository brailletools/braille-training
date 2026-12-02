// Our layout (brailleocr lineLayout.js) on cells saved by bench/run_system.mjs --save-cells,
// for experiments/layout_ablation.py. Writes per image: the Unicode Braille, the line each
// cell went to (index into the saved cells; null for none), and, where the manifest has
// labeled cells, the cell-level reference (our layout of the labeled cells in standard boxes,
// as bench/score.js uses). The reference is laid out by this same code: it favours it.
//
//   node bench/layout_ours.mjs --cells RESULTS.json --manifest CELLS.json --out OUT.json
import { readFileSync, writeFileSync } from 'node:fs';
import { layoutCellsIntoLines } from '../../brailleocr/js/src/lineLayout.js';
import { standardBoxes } from '../eval/metrics.js';
import { brailleOf } from './score.js';

const a = {};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 2) a[argv[i].slice(2)] = argv[i + 1];
if (!a.cells || !a.manifest || !a.out) {
	console.error('usage: node bench/layout_ours.mjs --cells RESULTS.json --manifest CELLS.json --out OUT.json');
	process.exit(2);
}
const results = JSON.parse(readFileSync(a.cells, 'utf8'));
const manifest = JSON.parse(readFileSync(a.manifest, 'utf8'));
const items = new Map(manifest.items.map((item) => [item.id, item]));

const rows = {};
for (const r of results.rows) {
	if (!r.cells) continue;
	const lines = layoutCellsIntoLines(r.cells);
	const lineOf = r.cells.map(() => null);
	lines.forEach((line, k) => {
		for (const c of line) {
			if (c.isSpace) continue;
			lineOf[r.cells.indexOf(c)] = k;
		}
	});
	const item = items.get(r.id);
	const labeled = Array.isArray(item?.cells) && item.cells.length && item.cells.every((c) => c.bits);
	rows[r.id] = {
		braille: brailleOf(r.cells),
		lineOf,
		reference: labeled ? brailleOf(standardBoxes(item.cells)) : null
	};
}
writeFileSync(a.out, JSON.stringify(rows));
console.log(`wrote ${a.out}: ${Object.keys(rows).length} images`);
