import { test } from 'node:test';
import assert from 'node:assert/strict';

import { decode, nmsPerClass } from '../bench/yolo64.js';
import { characterF1, characterMatches, reshape, scoreCells } from '../bench/score.js';

test('decode takes the best class of each anchor and reads the (4 + classes, anchors) layout', () => {
	// 2 classes, 2 anchors; rows are cx, cy, w, h, score A, score B
	const data = Float32Array.from([10, 50, 20, 60, 4, 4, 8, 8, 0.2, 0.05, 0.9, 0.1]);
	const out = decode(data, [1, 6, 2], ['100000', '110000'], 0.15);
	assert.equal(out.length, 1);
	assert.deepEqual([out[0].cx, out[0].cy, out[0].w, out[0].h, out[0].bits], [10, 20, 4, 8, '110000']);
	assert.throws(() => decode(data, [1, 5, 2], ['100000', '110000'], 0.15), /unexpected output shape/);
});

test('suppression is within a class only', () => {
	const box = { cx: 10, cy: 10, w: 8, h: 8 };
	const boxes = [{ ...box, conf: 0.9, bits: '100000' }, { ...box, conf: 0.8, bits: '100000' }, { ...box, conf: 0.7, bits: '110000' }];
	assert.deepEqual(nmsPerClass(boxes, 0.7, 300).map((b) => b.conf), [0.9, 0.7]);
	assert.equal(nmsPerClass(boxes, 0.7, 1).length, 1);
});

test('a perfect reading scores full marks', () => {
	const cells = [0, 1, 2, 3].map((i) => ({ cx: 100 + 50 * i, cy: 100, w: 27, h: 54, bits: '100000' }));
	const row = scoreCells({ id: 'x', set: 's', cells }, cells);
	assert.deepEqual([row.recall, row.precision, row.cellAccuracyDetected, row.cellErrorRate], [1, 1, 1, 0]);
});

test('a character counts only with IoU of at least 0.5 and the same dots, once', () => {
	const t = { cx: 100, cy: 100, w: 30, h: 60, bits: '100000' };
	assert.equal(characterMatches([t], [t]), 1);
	assert.equal(characterMatches([{ ...t, bits: '110000' }], [t]), 0);
	assert.equal(characterMatches([{ ...t, cx: 109 }], [t]), 1); // IoU 21/39
	assert.equal(characterMatches([{ ...t, cx: 111 }], [t]), 0); // IoU 19/41
	assert.equal(characterMatches([t, { ...t, cx: 102 }], [t]), 1);
});

test('reshaping keeps centres and turns one box convention into the other', () => {
	const [c] = reshape([{ cx: 5, cy: 6, w: 54, h: 108 }], 'narrow', 'wide');
	assert.deepEqual([c.cx, c.cy, Math.round(c.w), Math.round(c.h)], [5, 6, 75, 116]);
});

test('character F1 pools counts over images', () => {
	const s = characterF1([{ set: 's', charTP: 1, predicted: 2, truth: 1 }, { set: 's', charTP: 3, predicted: 3, truth: 5 }]).s;
	assert.deepEqual([s.precision, s.recall], [0.8, 4 / 6]);
	assert.ok(Math.abs(s.f1 - 8 / 11) < 1e-12);
});

test('eval/run.mjs --summarize prints pooled character precision, recall and F1', async () => {
	const { execFileSync } = await import('node:child_process');
	const { mkdtempSync, writeFileSync } = await import('node:fs');
	const { tmpdir } = await import('node:os');
	const { join } = await import('node:path');
	const row = (charTP, predicted, truth) => ({ id: 'i', set: 's', predicted, truth, matched: charTP, recall: charTP / truth, precision: charTP / predicted, charTP, seconds: 1 });
	const file = join(mkdtempSync(join(tmpdir(), 'p5-')), 'r.json');
	writeFileSync(file, JSON.stringify({ rows: [row(1, 2, 1), row(3, 3, 5)] }));
	const out = execFileSync('node', [new URL('./run.mjs', import.meta.url).pathname, '--summarize', file], { encoding: 'utf8' });
	assert.match(out, /character IoU 0\.5.*precision 80\.0%\s+recall 66\.7%\s+F1 72\.7%/);
});
