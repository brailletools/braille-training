import { test } from 'node:test';
import assert from 'node:assert/strict';

import { decode, nmsPerClass } from '../bench/yolo64.js';
import { scoreCells } from '../bench/score.js';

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
