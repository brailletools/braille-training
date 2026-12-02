import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import { packageVersion, provenance, readListed, readRecorded, repoState, REPOS, sha256, shortPath } from './provenance.js';

const HELLO = '2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824';

function scratch(t) {
	const dir = mkdtempSync(join(tmpdir(), 'provenance-'));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
}

function checkout(dir) {
	const git = (...args) => execFileSync('git', ['-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', '-c', 'commit.gpgsign=false', ...args], { stdio: 'ignore' });
	mkdirSync(join(dir, 'src'), { recursive: true });
	writeFileSync(join(dir, 'src/a.js'), 'one\n');
	writeFileSync(join(dir, 'notes.md'), 'notes\n');
	git('init', '-q', '--template=');
	git('add', '.');
	git('commit', '-q', '-m', 'first');
}

test('a path is recorded relative to the repositories, or as a file name', () => {
	assert.equal(shortPath(join(REPOS, 'dataset/models/cell_detector.onnx')), 'dataset/models/cell_detector.onnx');
	assert.equal(shortPath(join(homedir(), 'elsewhere/m.onnx'), join(homedir(), 'repos')), 'm.onnx');
});

test('a recorded file carries the hash of the bytes returned', (t) => {
	const path = join(scratch(t), 'cells.json');
	writeFileSync(path, 'hello');
	const { bytes, record } = readRecorded(path);
	assert.equal(bytes.toString(), 'hello');
	assert.deepEqual(record, { file: 'cells.json', sha256: HELLO });
	assert.equal(sha256('hello'), HELLO);
});

test('the state of a checkout tells changed code from other changes', (t) => {
	const dir = scratch(t);
	checkout(dir);
	const clean = repoState(dir, ['src']);
	assert.match(clean.commit, /^[0-9a-f]{40}$/);
	assert.deepEqual([clean.dirty, clean.codeDirty, clean.codeDiffSha256], [false, false, null]);

	writeFileSync(join(dir, 'notes.md'), 'changed\n');
	const notes = repoState(dir, ['src']);
	assert.deepEqual([notes.dirty, notes.codeDirty, notes.codeDiffSha256], [true, false, null]);

	writeFileSync(join(dir, 'src/a.js'), 'two\n');
	const edited = repoState(dir, ['src']);
	assert.equal(edited.codeDirty, true);
	assert.match(edited.codeDiffSha256, /^[0-9a-f]{64}$/);
	assert.equal(repoState(dir, ['src']).codeDiffSha256, edited.codeDiffSha256);

	writeFileSync(join(dir, 'src/new.js'), 'a\n');
	const added = repoState(dir, ['src']).codeDiffSha256;
	assert.notEqual(added, edited.codeDiffSha256);
	writeFileSync(join(dir, 'src/new.js'), 'b\n');
	assert.notEqual(repoState(dir, ['src']).codeDiffSha256, added);
});

test('a folder that is not the top of a checkout has an unknown state', (t) => {
	const dir = scratch(t);
	const unknown = { commit: null, dirty: null, codeDirty: null, codeDiffSha256: null };
	assert.deepEqual(repoState(join(dir, 'missing'), ['.']), unknown);
	checkout(dir);
	assert.deepEqual(repoState(join(dir, 'src'), ['.']), unknown);
});

test('a provenance block names both repositories and holds no local path', () => {
	const block = provenance({ script: 'eval/run.mjs', models: {}, inputs: {}, options: {} });
	assert.deepEqual(Object.keys(block.repos), ['braille-training', 'brailleocr']);
	assert.match(block.date, /^\d{4}-\d\d-\d\dT.*Z$/);
	assert.ok(block.versions['onnxruntime-web']);
	assert.ok(!JSON.stringify(block).includes(homedir()));
	assert.equal(packageVersion('no-such-package', import.meta.url), null);
});

test('--summarize reads a bare list, a dict without provenance and one with it', (t) => {
	const dir = scratch(t);
	const run = fileURLToPath(new URL('run.mjs', import.meta.url));
	const rows = [{ id: 'a', set: 's', truth: 2, predicted: 2, recall: 1, precision: 0.5, seconds: 1 }];
	const outputs = [rows, { rows }, { provenance: { version: 1 }, rows }].map((data, i) => {
		const path = join(dir, `${i}.json`);
		writeFileSync(path, JSON.stringify(data));
		const done = spawnSync(process.execPath, [run, '--summarize', path], { encoding: 'utf8' });
		assert.equal(done.status, 0, done.stderr);
		return done.stdout;
	});
	assert.match(outputs[0], /detection recall.*100\.0%/);
	assert.equal(outputs[1], outputs[0]);
	assert.equal(outputs[2], outputs[0]);
});

test('an image is read only if it is the one the manifest lists', (t) => {
	const path = join(scratch(t), 'page.jpg');
	writeFileSync(path, 'hello');
	const item = { image: 'page.jpg', sha256: HELLO };
	assert.equal(readListed(path, item).toString(), 'hello');
	writeFileSync(path, 'hellp'); // same size, different content
	assert.throws(() => readListed(path, item), /page\.jpg: content does not match/);
	assert.throws(() => readListed(path, { image: 'page.jpg' }), /does not match/);
});
