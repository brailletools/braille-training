// A detector whose 64 classes are the six-dot patterns, behind the same detect() interface as
// our CellDetector, so that our tiling code can drive it.
import { letterbox, hwcToChwNormalized } from '../../brailleocr/js/src/imageOps.js';
import { iou } from '../../brailleocr/js/src/nms.js';

/**
 * Greedy suppression within each class, as ultralytics does by default: two boxes of
 * different classes never suppress each other.
 */
export function nmsPerClass(boxes, iouThreshold, maxDet) {
	const kept = [];
	for (const box of [...boxes].sort((a, b) => b.conf - a.conf)) {
		if (kept.length >= maxDet) break;
		if (!kept.some((k) => k.bits === box.bits && iou(k, box) > iouThreshold)) kept.push(box);
	}
	return kept;
}

/**
 * @param {Float32Array} data - model output (1, 4 + classes, anchors): cx, cy, w, h, scores
 * @param {number[]} dims
 * @param {string[]} classes - six-dot strings, index i of a string is dot i+1
 */
export function decode(data, dims, classes, confThreshold) {
	if (dims.length !== 3 || dims[1] !== 4 + classes.length) {
		throw new Error(`unexpected output shape (${dims.join(', ')}) for ${classes.length} classes`);
	}
	const n = dims[2];
	const out = [];
	for (let i = 0; i < n; i++) {
		let best = 0;
		let conf = -Infinity;
		for (let c = 0; c < classes.length; c++) {
			const score = data[(4 + c) * n + i];
			if (score > conf) {
				conf = score;
				best = c;
			}
		}
		if (conf < confThreshold) continue;
		out.push({ cx: data[i], cy: data[n + i], w: data[2 * n + i], h: data[3 * n + i], conf, bits: classes[best] });
	}
	return out;
}

export class Yolo64Detector {
	/** @param {object} ort - the onnxruntime module that made `session` */
	constructor(ort, session, classes) {
		Object.assign(this, { ort, session, classes });
	}

	async detect(rgbHwc, srcW, srcH, { confThreshold = 0.15, iouThreshold = 0.7, maxDet = 300 } = {}) {
		const lb = letterbox(rgbHwc, srcW, srcH, 640, 640);
		const input = new this.ort.Tensor('float32', hwcToChwNormalized(lb.data, lb.w, lb.h), [1, 3, lb.h, lb.w]);
		const outputs = await this.session.run({ [this.session.inputNames[0]]: input });
		const raw = outputs[this.session.outputNames[0]];
		const found = decode(raw.data, raw.dims, this.classes, confThreshold);
		return nmsPerClass(found, iouThreshold, maxDet).map((b) => ({
			...b,
			cx: (b.cx - lb.padLeft) / lb.scale,
			cy: (b.cy - lb.padTop) / lb.scale,
			w: b.w / lb.scale,
			h: b.h / lb.scale
		}));
	}
}
