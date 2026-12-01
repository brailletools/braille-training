// What a results file must record to say how it was made: the commits of this repository and of
// the reader, whether their code had uncommitted changes (and a hash of them), hashes of the
// model files and inputs, library versions and the date. experiments/provenance.py is the same
// for the Python scripts; the two must hash a tree identically (tests/test_provenance.py).
//
// Nothing here may put a local absolute path into a results file: see shortPath.

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

export const PROVENANCE_VERSION = 1;

// The folder holding the repositories.
export const REPOS = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..');

// The code that can change a result, per repository (git pathspecs).
export const CODE_PATHS = {
	'braille-training': ['bench', 'eval', 'experiments', 'systems', 'training', 'package.json', 'package-lock.json', 'pixi.toml', 'pixi.lock', ':(exclude)eval/splits.json', ':(exclude,glob)**/*.md'],
	brailleocr: ['js/src', 'js/package.json', 'js/package-lock.json', '*.py', 'dataset.version', 'liblouis-env.version', 'pixi.toml', 'pixi.lock']
};

export const sha256 = (data) => createHash('sha256').update(data).digest('hex');

/** A path as it may be recorded: relative to the repositories' folder, or else the file name. */
export function shortPath(path, root = REPOS) {
	const rel = relative(root, resolve(path));
	if (rel === '..' || rel.startsWith(`..${sep}`) || isAbsolute(rel)) return basename(path);
	return rel.split(sep).join('/');
}

/** A file read once, with its record: what is hashed is exactly what gets used. */
export function readRecorded(path) {
	const bytes = readFileSync(path);
	return { bytes, record: { file: shortPath(path), sha256: sha256(bytes) } };
}

/** An image's bytes, if they are the ones the manifest lists: a changed or swapped file fails. */
export function readListed(path, item) {
	const bytes = readFileSync(path);
	if (sha256(bytes) !== item.sha256) {
		throw new Error(`${item.image}: content does not match the manifest's SHA-256`);
	}
	return bytes;
}

function git(dir, ...args) {
	const env = { ...process.env };
	delete env.GIT_DIR;
	delete env.GIT_WORK_TREE;
	return execFileSync('git', ['--no-optional-locks', '-C', dir, '-c', 'core.quotepath=false', ...args], { env, maxBuffer: 1 << 30, stdio: ['ignore', 'pipe', 'ignore'] });
}

/**
 * {commit, dirty, codeDirty, codeDiffSha256} of a checkout. `dirty` covers the whole tree,
 * `codeDirty` and the hash only `paths`: the hash is over the diff of tracked files against
 * HEAD and the names and contents of untracked ones, and is null when there is neither.
 * Every value is null if `dir` is not the top of a git checkout.
 */
export function repoState(dir, paths) {
	const unknown = { commit: null, dirty: null, codeDirty: null, codeDiffSha256: null };
	try {
		const top = git(dir, 'rev-parse', '--show-toplevel').toString().trim();
		if (realpathSync(top) !== realpathSync(dir)) return unknown;
		const commit = git(dir, 'rev-parse', 'HEAD').toString().trim();
		const dirty = git(dir, 'status', '--porcelain', '--untracked-files=normal').length > 0;
		const diff = git(dir, 'diff', '--binary', '--full-index', '--no-ext-diff', '--no-textconv', '--no-color', '--no-renames', '--diff-algorithm=myers', '--unified=3', '--inter-hunk-context=0', '--src-prefix=a/', '--dst-prefix=b/', '--submodule=short', '--ignore-submodules=none', 'HEAD', '--', ...paths);
		const untracked = git(dir, 'ls-files', '-z', '--others', '--exclude-standard', '--', ...paths).toString().split('\0').filter(Boolean);
		const codeDirty = diff.length > 0 || untracked.length > 0;
		let codeDiffSha256 = null;
		if (codeDirty) {
			const hash = createHash('sha256').update(diff);
			for (const name of untracked) {
				const path = join(dir, name);
				const content = existsSync(path) && statSync(path).isFile() ? sha256(readFileSync(path)) : 'not-a-file';
				hash.update(`${name}\0${content}\n`);
			}
			codeDiffSha256 = hash.digest('hex');
		}
		return { commit, dirty, codeDirty, codeDiffSha256 };
	} catch {
		return unknown;
	}
}

/** The installed version of a package, as resolved from the file `from`; null if not found. */
export function packageVersion(name, from) {
	try {
		let dir = dirname(createRequire(from).resolve(name));
		while (dir !== dirname(dir)) {
			const manifest = join(dir, 'package.json');
			if (existsSync(manifest)) {
				const pkg = JSON.parse(readFileSync(manifest, 'utf8'));
				if (pkg.name === name) return pkg.version;
			}
			dir = dirname(dir);
		}
	} catch {
		// not installed, or it hides its entry point
	}
	return null;
}

/**
 * The provenance block of a run. Call it when the run starts, as the code is loaded then.
 * onnxruntime-web is the copy the reader imports; sharp's versions are passed by the caller.
 */
export function provenance({ script, models, inputs, options, versions = {}, repos = REPOS }) {
	const states = Object.fromEntries(Object.entries(CODE_PATHS).map(([name, paths]) => [name, repoState(join(repos, name), paths)]));
	for (const [name, state] of Object.entries(states)) {
		if (state.commit === null) console.error(`warning: no git commit found for ${name}; the results will not say which code made them`);
	}
	return {
		version: PROVENANCE_VERSION,
		date: new Date().toISOString(),
		script,
		repos: states,
		models,
		inputs,
		options,
		versions: {
			node: process.versions.node,
			platform: `${process.platform}-${process.arch}`,
			'onnxruntime-web': packageVersion('onnxruntime-web', join(repos, 'brailleocr/js/src/detector.js')),
			...versions
		}
	};
}
