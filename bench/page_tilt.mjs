// Page tilt (radians, lineLayout.js estimateSkew) per image of a --save-cells results file,
// for experiments/layout_heatmap.py (used only to order images).
//   node bench/page_tilt.mjs --cells RESULTS.json --out OUT.json
import { readFileSync, writeFileSync } from 'node:fs';
import { estimateSkew } from '../../brailleocr/js/src/lineLayout.js';

const a = {};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i += 2) a[argv[i].slice(2)] = argv[i + 1];
if (!a.cells || !a.out) {
	console.error('usage: node bench/page_tilt.mjs --cells RESULTS.json --out OUT.json');
	process.exit(2);
}
const out = {};
for (const r of JSON.parse(readFileSync(a.cells, 'utf8')).rows) {
	if (r.cells) out[r.id] = { tilt: estimateSkew(r.cells), cells: r.cells.length };
}
writeFileSync(a.out, JSON.stringify(out));
console.log(`wrote ${a.out}: ${Object.keys(out).length} images`);
