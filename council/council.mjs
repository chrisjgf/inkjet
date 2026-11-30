#!/usr/bin/env node
/**
 * council — 3-worker parallel diverse Council + objective verifier + Synthesizer
 * for local Inkling-2-Mini (or any OpenAI-compatible vLLM endpoint).
 *
 * Modes:
 *   council code   --prompt <text|@file> [--lang python] [--test "<cmd>"] [--repo <dir> --files f1,f2] [--out <dir>]
 *   council ui     --prompt <text|@file> --out <dir> [--json]
 *   council reason --prompt <text|@file> [--n 3] [--effort high] [--out <dir>]
 */

import { spawn, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const RAW_URL = process.env.COUNCIL_URL ?? process.env.OPENAI_BASE_URL ?? "http://127.0.0.1:8000/v1";
const API_URL = RAW_URL.endsWith("/chat/completions") ? RAW_URL : `${RAW_URL.replace(/\/+$/, "")}/chat/completions`;
const API_KEY = process.env.COUNCIL_API_KEY ?? process.env.OPENAI_API_KEY ?? "";
const MODEL = process.env.COUNCIL_MODEL ?? "inkling-2-mini";
const TIMEOUT_MS = Number(process.env.COUNCIL_TIMEOUT_MS ?? 240_000);

function findChrome() {
	if (process.env.COUNCIL_CHROME && fs.existsSync(process.env.COUNCIL_CHROME)) {
		return process.env.COUNCIL_CHROME;
	}
	const home = os.homedir();
	const playwrightDir = path.join(home, ".cache", "ms-playwright");
	if (fs.existsSync(playwrightDir)) {
		const dirs = fs.readdirSync(playwrightDir).filter((d) => d.startsWith("chromium-")).sort().reverse();
		for (const d of dirs) {
			const cand = path.join(playwrightDir, d, "chrome-linux64", "chrome");
			if (fs.existsSync(cand)) return cand;
		}
	}
	for (const p of [
		"/usr/bin/google-chrome",
		"/usr/bin/chromium",
		"/usr/bin/chromium-browser",
		"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
	]) {
		if (fs.existsSync(p)) return p;
	}
	return null;
}

function log(msg) {
	const ts = new Date().toISOString().slice(11, 19);
	process.stderr.write(`[council ${ts}] ${msg}\n`);
}

function parseArgs(argv) {
	const [mode, ...rest] = argv;
	const opts = { flags: new Set() };
	const pos = [];
	for (let i = 0; i < rest.length; i++) {
		const a = rest[i];
		if (a === "--json" || a === "--no-stress") {
			opts.flags.add(a.slice(2));
		} else if (a.startsWith("--") && a.includes("=")) {
			const idx = a.indexOf("=");
			opts[a.slice(2, idx)] = a.slice(idx + 1);
		} else if (a.startsWith("--")) {
			opts[a.slice(2)] = rest[++i] ?? "";
		} else {
			pos.push(a);
		}
	}
	return { mode, opts, pos };
}

function readPrompt(opts, pos) {
	const raw = opts.prompt ?? pos.join(" ").trim();
	if (!raw) throw new Error("missing --prompt <text|@file>");
	if (raw.startsWith("@")) return fs.readFileSync(raw.slice(1), "utf8").trim();
	return raw;
}

function makeOutDir(opts, prefix) {
	const dir = opts.out ? path.resolve(opts.out) : fs.mkdtempSync(path.join(os.tmpdir(), `council-${prefix}-`));
	fs.mkdirSync(dir, { recursive: true });
	return dir;
}

async function callLLM(messages, { maxTokens = 16384, effort = "high", thinkBudget = null } = {}) {
	const body = {
		model: MODEL,
		messages,
		reasoning_effort: effort,
		temperature: 1.0,
		top_p: 1.0,
		max_tokens: maxTokens,
	};
	if (thinkBudget !== null) body.thinking_token_budget = thinkBudget;
	const t0 = Date.now();
	for (let attempt = 0; attempt < 3; attempt++) {
		try {
			const res = await fetch(API_URL, {
				method: "POST",
				headers: { "Content-Type": "application/json", ...(API_KEY ? { Authorization: `Bearer ${API_KEY}` } : {}) },
				body: JSON.stringify(body),
				signal: AbortSignal.timeout(TIMEOUT_MS),
			});
			if (!res.ok) throw new Error(`HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
			const data = await res.json();
			const msg = data.choices?.[0]?.message ?? {};
			const u = data.usage ?? {};
			return {
				content: msg.content ?? "",
				finish: data.choices?.[0]?.finish_reason ?? "unknown",
				compTok: u.completion_tokens ?? 0,
				reasTok: u.completion_tokens_details?.reasoning_tokens ?? 0,
				elapsedS: Number(((Date.now() - t0) / 1000).toFixed(1)),
			};
		} catch (e) {
			if (attempt === 2) throw e;
			await new Promise((r) => setTimeout(r, 1500));
		}
	}
}

function extractBlock(text, langs = []) {
	const langPat = langs.length ? `(?:${langs.join("|")})?` : "[a-zA-Z0-9_-]*";
	const re = new RegExp("```" + langPat + "\\s*\\n([\\s\\S]*?)```", "gi");
	const blocks = [];
	let m;
	while ((m = re.exec(text || "")) !== null) blocks.push(m[1]);
	if (blocks.length) return blocks.reduce((a, b) => (b.length >= a.length ? b : a)).trim();
	return (text || "").trim();
}

function extractHtml(text) {
	const b = extractBlock(text, ["html", "htm"]);
	if (/<html\b|<!doctype\s+html/i.test(b)) return b;
	const m = (text || "").match(/(<!doctype\s+html[\s\S]*<\/html>)/i);
	return m ? m[1].trim() : b;
}

// ==============================================================================
// MODE 1: REASON (N=3..5 diverse lenses + unanimous fast-path + Synthesizer)
// ==============================================================================

const REASON_LENSES = [
	["direct", "Solve rigorously step by step from first principles. Keep your final conclusion clear and concise."],
	["alternative", "Solve using an independent or alternative method (symmetry, boundary/limiting cases, reverse-check, or a second formulation) rather than just the first obvious path."],
	["skeptic", "Act as a skeptical domain auditor. Identify common traps, subtle edge cases, sign/unit/assumption pitfalls, verify every step, and derive the exact answer."],
	["systematic", "Break the problem into explicit numbered sub-claims, verify each independently, check sanity bounds, and conclude precisely."],
	["adversarial", "Solve carefully, then attempt to falsify your own conclusion with counterexamples before committing to a final answer."],
];

function extractBoxed(text) {
	const idx = (text || "").lastIndexOf("\\boxed{");
	if (idx < 0) return null;
	let depth = 1;
	let out = "";
	for (let i = idx + 7; i < text.length && depth > 0; i++) {
		const ch = text[i];
		if (ch === "{") depth++;
		else if (ch === "}") {
			depth--;
			if (depth === 0) break;
		}
		out += ch;
	}
	return out.trim() || null;
}

async function cmdReason(opts, pos) {
	const prompt = readPrompt(opts, pos);
	const n = Math.max(2, Math.min(5, Number(opts.n ?? 3) || 3));
	const effort = opts.effort ?? "high";
	const outDir = makeOutDir(opts, "reason");
	const lenses = REASON_LENSES.slice(0, n);
	log(`reason: launching ${n} diverse workers (effort=${effort})...`);
	const t0 = Date.now();
	const workers = await Promise.all(
		lenses.map(([name, sys]) =>
			callLLM(
				[
					{ role: "system", content: sys },
					{ role: "user", content: prompt },
				],
				{ maxTokens: 16384, effort },
			).then((r) => ({ name, ...r })),
		),
	);
	const r1S = Number(((Date.now() - t0) / 1000).toFixed(1));
	const boxed = workers.map((w) => extractBoxed(w.content));
	const unanimous = boxed.every((b) => b !== null) && new Set(boxed).size === 1;

	let finalAnswer;
	let synthRes = null;
	if (unanimous) {
		log(`reason: unanimous agreement (${boxed[0]}) in ${r1S}s — skipping Round 2!`);
		finalAnswer = workers[0].content;
	} else {
		log(`reason: Round 1 done in ${r1S}s; running cross-critique Synthesizer...`);
		const parts = [`# Question\n${prompt}\n\n# Independent Analyses (${n} analysts)\n`];
		workers.forEach((w, i) => {
			parts.push(`## Analyst ${i + 1} (${w.name})\n${w.content.slice(-3500)}\n`);
		});
		parts.push(
			"Compare all analyses above. Identify where they agree, resolve any disagreement by checking the underlying logic/math (do NOT blindly majority-vote), and give ONE clear, concise final answer.",
		);
		synthRes = await callLLM(
			[
				{ role: "system", content: "You are a rigorous technical referee. Synthesize independent analyses into one verified, concise answer." },
				{ role: "user", content: parts.join("\n") },
			],
			{ maxTokens: 12288, effort },
		);
		finalAnswer = synthRes.content;
	}

	const summary = {
		mode: "reason",
		n,
		effort,
		unanimous,
		r1_s: r1S,
		total_s: Number(((Date.now() - t0) / 1000).toFixed(1)),
		workers: workers.map((w) => ({ name: w.name, compTok: w.compTok, elapsedS: w.elapsedS })),
		synthTok: synthRes?.compTok ?? 0,
		outDir,
	};
	fs.writeFileSync(path.join(outDir, "result.json"), JSON.stringify({ ...summary, workers, finalAnswer }, null, 2));
	fs.writeFileSync(path.join(outDir, "answer.md"), `${finalAnswer}\n`);
	log(`reason: done in ${summary.total_s}s -> ${outDir}/answer.md`);
	if (opts.flags.has("json")) process.stdout.write(`${JSON.stringify({ ...summary, answer: finalAnswer }, null, 2)}\n`);
	else process.stdout.write(`${finalAnswer}\n`);
}

// ==============================================================================
// MODE 2: CODE (N=3 diverse solvers + differential edge tester / repo test gate + Synthesizer)
// ==============================================================================

const CODE_LENSES = [
	["minimalist", "You are a minimalist senior engineer. Write the cleanest, simplest, provably optimal solution with zero unnecessary complexity."],
	["proof_edge", "You are a formal-methods & edge-case specialist. Explicitly verify invariants, complexity, and boundary cases (empty/N=1, ties, overflow, null/error paths) before emitting clean code."],
	["lateral", "You are an algorithmic & architectural lateral thinker. Consider at least two distinct approaches before picking the cleanest, least fragile design."],
];

function runShell(cmd, cwd, timeoutMs = 15_000) {
	const p = spawnSync("/bin/bash", ["-lc", cmd], { cwd, encoding: "utf8", timeout: timeoutMs });
	return {
		code: p.status ?? 1,
		ok: p.status === 0,
		stdout: (p.stdout ?? "").slice(0, 3000),
		stderr: (p.stderr ?? "").slice(0, 3000),
	};
}

async function cmdCode(opts, pos) {
	const prompt = readPrompt(opts, pos);
	const outDir = makeOutDir(opts, "code");
	const testCmd = opts.test ?? "";
	const lang = (opts.lang ?? "python").toLowerCase();
	const repoDir = opts.repo ? path.resolve(opts.repo) : null;
	const fileList = (opts.files ?? "").split(",").map((s) => s.trim()).filter(Boolean);
	const t0 = Date.now();

	// Read referenced files if provided so all 3 workers share the exact prefix cache!
	let contextBlock = "";
	if (fileList.length) {
		const base = repoDir ?? process.cwd();
		const chunks = [];
		for (const f of fileList) {
			const fp = path.resolve(base, f);
			if (fs.existsSync(fp)) {
				chunks.push(`### File: ${f}\n\`\`\`\n${fs.readFileSync(fp, "utf8").slice(0, 24000)}\n\`\`\``);
			}
		}
		if (chunks.length) contextBlock = `\n\n# Existing Code Context\n${chunks.join("\n\n")}\n`;
	}

	const isDiffMode = Boolean(repoDir && fileList.length);
	const fullPrompt = isDiffMode
		? `${prompt}${contextBlock}\nOutput ONLY a unified git diff (\`\`\`diff) against the repo root that implements the complete fix cleanly.`
		: `${prompt}${contextBlock}\nOutput ONLY a single complete self-contained \`\`\`${lang} code block.`;

	log(`code: launching 3 diverse solvers${!isDiffMode && !opts.flags.has("no-stress") ? " + differential edge-case generator" : ""}...`);

	const tasks = CODE_LENSES.map(([name, sys]) =>
		callLLM(
			[
				{ role: "system", content: sys },
				{ role: "user", content: fullPrompt },
			],
			{ maxTokens: 16384, effort: "high" },
		).then((r) => ({ name, ...r })),
	);

	// For standalone Python/script problems, also spawn a 4th worker to generate tricky edge-case inputs!
	const wantStress = !isDiffMode && lang.startsWith("py") && !opts.flags.has("no-stress");
	if (wantStress) {
		const stressPrompt =
			`For this coding problem, write a small Python 3 script that prints a JSON list of 6 tricky/edge-case stdin strings ` +
			`(empty/minimum N=1, boundary values, ties, small non-trivial cases) matching the problem's exact input format. ` +
			`If the problem is function-based (not stdin), print \`[]\`.\nOutput ONLY a \`\`\`python block.\n\n${prompt}`;
		tasks.push(
			callLLM(
				[
					{ role: "system", content: "Generate tricky valid edge-case inputs for differential testing." },
					{ role: "user", content: stressPrompt },
				],
				{ maxTokens: 4096, effort: "medium" },
			).then((r) => ({ name: "stress_gen", ...r })),
		);
	}

	const res = await Promise.all(tasks);
	const solvers = res.slice(0, 3);
	const stressRes = wantStress ? res[3] : null;
	const r1S = Number(((Date.now() - t0) / 1000).toFixed(1));
	log(`code: Round 1 done in ${r1S}s; running verification...`);

	const candidateArtifacts = [];
	const diffNotes = [];

	if (isDiffMode) {
		// Apply each unified diff to an isolated temporary git worktree & run --test!
		const tmpWorktrees = [];
		try {
			for (let i = 0; i < solvers.length; i++) {
				const s = solvers[i];
				const diffTxt = extractBlock(s.content, ["diff", "patch"]);
				const wt = path.join(outDir, `wt_${i + 1}_${s.name}`);
				const add = spawnSync("git", ["-C", repoDir, "worktree", "add", "--detach", wt, "HEAD"], { encoding: "utf8" });
				if (add.status === 0) tmpWorktrees.push(wt);
				// Copy working-tree modifications of listed files so dirty edits are included
				for (const f of fileList) {
					const src = path.resolve(repoDir, f);
					const dst = path.resolve(wt, f);
					if (fs.existsSync(src)) {
						fs.mkdirSync(path.dirname(dst), { recursive: true });
						fs.copyFileSync(src, dst);
					}
				}
				const patchFile = path.join(outDir, `cand_${i + 1}_${s.name}.patch`);
				fs.writeFileSync(patchFile, `${diffTxt}\n`);
				const ap = spawnSync("git", ["-C", wt, "apply", "--whitespace=nowarn", patchFile], { encoding: "utf8" });
				let testRes = { ok: false, code: 1, stdout: "", stderr: "patch failed to apply: " + (ap.stderr ?? "").slice(0, 300) };
				if (ap.status === 0) {
					testRes = testCmd ? runShell(testCmd, wt, 60_000) : { ok: true, code: 0, stdout: "patch applied cleanly (no --test cmd)", stderr: "" };
				}
				candidateArtifacts.push({ name: s.name, code: diffTxt, applied: ap.status === 0, test: testRes });
			}
		} finally {
			for (const wt of tmpWorktrees) {
				spawnSync("git", ["-C", repoDir, "worktree", "remove", "--force", wt], { encoding: "utf8" });
			}
		}
	} else {
		const ext = lang.startsWith("py") ? "py" : lang.startsWith("ts") ? "ts" : lang.startsWith("js") ? "mjs" : "txt";
		const codes = solvers.map((s) => extractBlock(s.content, [lang, "python3", "py", "ts", "js", "javascript", "typescript"]));

		// Optional user --test command (replaces {file} with candidate script path)
		for (let i = 0; i < solvers.length; i++) {
			const fp = path.join(outDir, `cand_${i + 1}_${solvers[i].name}.${ext}`);
			fs.writeFileSync(fp, `${codes[i]}\n`);
			let testRes = { ok: null, stdout: "", stderr: "" };
			if (testCmd) {
				testRes = runShell(testCmd.replaceAll("{file}", fp), process.cwd(), 30_000);
			}
			candidateArtifacts.push({ name: solvers[i].name, file: fp, code: codes[i], test: testRes });
		}

		// Differential edge-case testing for stdin Python scripts
		if (stressRes) {
			const stressCode = extractBlock(stressRes.content, ["python", "python3", "py"]);
			const gp = spawnSync("python3", ["-c", stressCode], { encoding: "utf8", timeout: 4000 });
			if (gp.status === 0) {
				try {
					const inputs = JSON.parse((gp.stdout ?? "").trim());
					if (Array.isArray(inputs) && inputs.length) {
						for (let ti = 0; ti < Math.min(6, inputs.length); ti++) {
							const inp = String(inputs[ti]);
							const outs = candidateArtifacts.map((c) => {
								const p = spawnSync("python3", [c.file], { input: inp, encoding: "utf8", timeout: 2000 });
								if (p.error) return `__TLE__`;
								if (p.status !== 0) return `__RE__:${(p.stderr ?? "").trim().slice(0, 60)}`;
								return (p.stdout ?? "").trim().slice(0, 80);
							});
							if (new Set(outs).size > 1) {
								diffNotes.push(`Edge #${ti + 1} (${JSON.stringify(inp.slice(0, 70))}): C1=${JSON.stringify(outs[0])}, C2=${JSON.stringify(outs[1])}, C3=${JSON.stringify(outs[2])}`);
							} else {
								diffNotes.push(`Edge #${ti + 1}: ALL AGREE -> ${JSON.stringify(outs[0])}`);
							}
						}
					}
				} catch {}
			}
		}
	}

	// Round 2: Single Grandmaster Synthesizer
	const synthPrompt = [`# Problem\n${prompt}${contextBlock}\n# Candidate Solutions & Verification Results\n`];
	candidateArtifacts.forEach((c, i) => {
		const status = c.test.ok === null ? "untested" : c.test.ok ? "PASS" : `FAIL (code ${c.test.code}): ${(c.test.stderr || c.test.stdout).slice(0, 280)}`;
		synthPrompt.push(`## Candidate ${i + 1} (${c.name}) — ${status}\n\`\`\`${isDiffMode ? "diff" : lang}\n${c.code.slice(0, 12000)}\n\`\`\`\n`);
	});
	if (diffNotes.length) {
		synthPrompt.push(`## Differential Edge-Case Check Across Candidates\n${diffNotes.join("\n")}\n`);
	}
	synthPrompt.push(
		isDiffMode
			? "Compare all 3 patches and test outputs. Output ONE clean, verified unified git diff inside a single ```diff code block."
			: `Compare all 3 candidates and verification outputs. Resolve any edge-case disagreement and output ONLY the single best final solution inside one \`\`\`${lang} code block.`,
	);

	log("code: running Synthesizer...");
	const synth = await callLLM(
		[
			{ role: "system", content: "You are a staff engineer and algorithmic judge. Merge the best proven logic into one bug-free, optimal final solution." },
			{ role: "user", content: synthPrompt.join("\n") },
		],
		{ maxTokens: 16384, effort: "high" },
	);

	const finalCode = extractBlock(synth.content, isDiffMode ? ["diff", "patch"] : [lang, "python3", "py", "ts", "js"]);
	const finalFile = path.join(outDir, isDiffMode ? "final.patch" : `final.${lang.startsWith("py") ? "py" : lang.startsWith("ts") ? "ts" : "txt"}`);
	fs.writeFileSync(finalFile, `${finalCode}\n`);

	let finalTest = null;
	if (!isDiffMode && testCmd) {
		finalTest = runShell(testCmd.replaceAll("{file}", finalFile), process.cwd(), 30_000);
	}

	const summary = {
		mode: "code",
		isDiffMode,
		r1_s: r1S,
		total_s: Number(((Date.now() - t0) / 1000).toFixed(1)),
		candidates: candidateArtifacts.map((c) => ({
			name: c.name,
			testOk: c.test.ok,
			...(c.test.ok === false ? { testErr: (c.test.stderr || c.test.stdout).trim().slice(0, 240) } : {}),
		})),
		diffNotes,
		finalFile,
		finalTestOk: finalTest?.ok ?? null,
		...(finalTest?.ok === false ? { finalTestErr: (finalTest.stderr || finalTest.stdout).trim().slice(0, 240) } : {}),
		outDir,
	};
	fs.writeFileSync(path.join(outDir, "result.json"), JSON.stringify(summary, null, 2));
	log(`code: done in ${summary.total_s}s -> ${finalFile}`);
	if (opts.flags.has("json")) process.stdout.write(`${JSON.stringify({ ...summary, code: finalCode }, null, 2)}\n`);
	else process.stdout.write(`${finalCode}\n`);
}

// ==============================================================================
// MODE 3: UI (N=3 art directions + headless Chrome audit + native sm_86 vision + surgical polish)
// ==============================================================================

const UI_LENSES = [
	[
		"editorial_swiss",
		"You are a Swiss-editorial principal product designer (Stripe / Monocle / Linear aesthetic). Prioritize razor-sharp typographic hierarchy, calm alabaster/ink palette with one restrained accent, generous negative space, crisp hairlines, and tabular numerals. Zero generic neon gradients.",
	],
	[
		"expressive_craft",
		"You are a bespoke digital-craft creative director (Arc / Raycast / Teenage Engineering aesthetic). Create a memorable dark-obsidian or deep-slate tactile interface with refined elevation, custom crisp inline SVG craft, tactile controls, and unmistakable visual identity.",
	],
	[
		"compact_highcraft",
		"You are a high-craft product UI architect. Prioritize crystal-clear information hierarchy, balanced responsive Bento grid layout, generous tap targets, flawless mobile stacking, and crisp high-contrast interactive controls.",
	],
];

async function renderAndAudit(chrome, name, htmlPath) {
	const dir = path.dirname(htmlPath);
	const deskPng = path.join(dir, `${name}_desktop.png`);
	const mobPng = path.join(dir, `${name}_mobile.png`);
	const url = `file://${htmlPath}`;

	for (const [png, w, h] of [
		[deskPng, 1440, 900],
		[mobPng, 390, 844],
	]) {
		spawnSync(chrome, ["--headless=new", "--no-sandbox", "--disable-gpu", `--window-size=${w},${h}`, `--screenshot=${png}`, url], {
			stdio: "ignore",
			timeout: 25_000,
		});
	}

	// Automated CDP DOM/layout/console-error audit
	const port = 19300 + Math.floor(Math.random() * 500);
	const proc = spawn(chrome, ["--headless=new", "--no-sandbox", "--disable-gpu", `--remote-debugging-port=${port}`, "--window-size=1440,900", "about:blank"], {
		stdio: "ignore",
	});
	let audit = { error: "cdp_failed" };
	try {
		let wsUrl = null;
		for (let i = 0; i < 40; i++) {
			await new Promise((r) => setTimeout(r, 100));
			try {
				const list = await fetch(`http://127.0.0.1:${port}/json/list`).then((r) => r.json());
				const page = list.find((t) => t.type === "page");
				if (page?.webSocketDebuggerUrl) {
					wsUrl = page.webSocketDebuggerUrl;
					break;
				}
			} catch {}
		}
		if (wsUrl) {
			const ws = new WebSocket(wsUrl);
			await new Promise((res) => ws.addEventListener("open", res, { once: true }));
			let seq = 1;
			const pending = new Map();
			const consoleErrors = [];
			const exceptions = [];
			ws.addEventListener("message", (ev) => {
				const m = JSON.parse(ev.data);
				if (m.id && pending.has(m.id)) {
					pending.get(m.id)(m);
					pending.delete(m.id);
				}
				if (m.method === "Runtime.exceptionThrown") exceptions.push(m.params?.exceptionDetails?.text ?? "exception");
				if (m.method === "Runtime.consoleAPICalled" && m.params?.type === "error") consoleErrors.push(JSON.stringify(m.params.args));
			});
			const send = (method, params = {}) =>
				new Promise((res) => {
					const id = seq++;
					pending.set(id, res);
					ws.send(JSON.stringify({ id, method, params }));
				});
			await send("Page.enable");
			await send("Runtime.enable");
			await send("Page.navigate", { url });
			await new Promise((r) => setTimeout(r, 700));
			const measure = async (w, h) => {
				await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: w < 500 });
				await new Promise((r) => setTimeout(r, 200));
				const r = await send("Runtime.evaluate", {
					returnByValue: true,
					expression: `(() => {
            const sw = document.documentElement.scrollWidth, cw = document.documentElement.clientWidth;
            const svgs = [...document.querySelectorAll('svg')];
            const vis = svgs.filter(s => s.getBoundingClientRect().width > 8 && s.getBoundingClientRect().height > 8).length;
            return { overflowPx: Math.max(0, sw - cw), visibleSvgs: vis, interactive: document.querySelectorAll('input,select,button,a').length, textLen: (document.body.innerText||'').trim().length };
          })()`,
				});
				return r.result?.result?.value ?? {};
			};
			const desktop = await measure(1440, 900);
			const mobile = await measure(390, 844);
			ws.close();
			audit = { desktop, mobile, consoleErrors, exceptions };
		}
	} finally {
		proc.kill("SIGKILL");
	}
	return { htmlPath, bytes: fs.statSync(htmlPath).size, deskPng, mobPng, audit };
}

function imgDataUrl(p) {
	return `data:image/png;base64,${fs.readFileSync(p).toString("base64")}`;
}

async function cmdUi(opts, pos) {
	const prompt = readPrompt(opts, pos);
	const outDir = makeOutDir(opts, "ui");
	const chrome = findChrome();
	if (!chrome) throw new Error("headless Chrome/Chromium not found; set COUNCIL_CHROME");
	const t0 = Date.now();

	const uiBrief =
		`${prompt}\n\nRequirements:\n` +
		`- Single self-contained HTML file (inline CSS, inline SVG, vanilla JS; no external CDN/font dependencies).\n` +
		`- Clean responsive layout on both desktop (1440x900) and mobile (390x844) with 0px horizontal overflow and 0 console errors.\n` +
		`- Never override SVG transform="translate(...)" with CSS transform animations (nest animated child <g> instead).\n` +
		`- Output ONLY the complete HTML document inside one \`\`\`html ... \`\`\` code block ending with </html>.`;

	log("ui: Round 1 — generating 3 diverse art directions in parallel (c=3)...");
	const r1 = await Promise.all(
		UI_LENSES.map(([name, sys]) =>
			callLLM(
				[
					{ role: "system", content: sys },
					{ role: "user", content: uiBrief },
				],
				{ maxTokens: 32768, effort: "high", thinkBudget: 6144 },
			).then((r) => ({ name, ...r })),
		),
	);
	const r1S = Number(((Date.now() - t0) / 1000).toFixed(1));

	const cands = [];
	for (const r of r1) {
		const sub = path.join(outDir, "candidates", r.name);
		fs.mkdirSync(sub, { recursive: true });
		const hp = path.join(sub, "index.html");
		fs.writeFileSync(hp, extractHtml(r.content));
		const info = await renderAndAudit(chrome, r.name, hp);
		cands.push({ name: r.name, compTok: r.compTok, ...info });
		log(
			`  [${r.name}] ${(info.bytes / 1024).toFixed(1)}KB | desk_ovf=${info.audit.desktop?.overflowPx}px mob_ovf=${info.audit.mobile?.overflowPx}px errs=${(info.audit.consoleErrors?.length ?? 0) + (info.audit.exceptions?.length ?? 0)}`,
		);
	}

	// Round 2A: Native sm_86 Vision Critique & Winner Selection (concise — never rewrites 60KB from scratch!)
	log("ui: Round 2A — native sm_86 vision critique & winner selection...");
	const visionParts = [
		{
			type: "text",
			text:
				`You are a Staff Design Engineer judging 3 UI candidates for this brief:\n${prompt}\n\n` +
				`Inspect every Desktop (1440x900) and Mobile (390x844) screenshot carefully alongside its DOM audit. Look for clipped text, broken charts/axes, overlapping elements (especially fixed/floating badges or footers overlapping content at 390px mobile), flipped hero-vs-sidebar proportions (ensure the primary canvas/hero gets the wide column on desktop, never squeezed into a narrow sidebar), weak hierarchy, or awkward mobile stacking.\n\n` +
				`Reply with:\n` +
				`1. Brief visual critique of each candidate (1-3 sentences each).\n` +
				`2. Exact line: \`WINNER: <candidate_name>\` (one of: ${cands.map((c) => c.name).join(", ")}).\n` +
				`3. A concrete 4-6 bullet polish checklist: specific visual flaws to fix in the winner + the 1-2 best typography/accent/UX touches to borrow from the other candidates.`,
		},
	];
	cands.forEach((c, i) => {
		visionParts.push({ type: "text", text: `\n--- Candidate ${i + 1}: ${c.name} ---\nDOM Audit: ${JSON.stringify(c.audit)}` });
		visionParts.push({ type: "image_url", image_url: { url: imgDataUrl(c.deskPng) } });
		visionParts.push({ type: "image_url", image_url: { url: imgDataUrl(c.mobPng) } });
	});

	const critiqueRes = await callLLM(
		[
			{ role: "system", content: "You are a principal design engineer with sharp visual taste. Inspect rendered pixels carefully." },
			{ role: "user", content: visionParts },
		],
		{ maxTokens: 4096, effort: "high", thinkBudget: 2560 },
	);
	fs.writeFileSync(path.join(outDir, "critique.md"), `${critiqueRes.content}\n`);

	const winMatch = critiqueRes.content.match(/WINNER:\s*([a-z0-9_-]+)/i);
	const winner = cands.find((c) => c.name === winMatch?.[1]?.toLowerCase()) ?? cands[0];
	log(`ui: Vision judge selected winner="${winner.name}"; running Round 2B surgical polish...`);

	// Round 2B: Surgical polish of the winning candidate using the Vision Judge checklist
	const polishPrompt =
		`Refine the winning UI candidate (${winner.name}) into a COMPLETE, polished single-file HTML/CSS/JS app (MUST end with </html>).\n` +
		`Apply every fix and cross-candidate upgrade from the design critique below while keeping the winning aesthetic intact.\n\n` +
		`# Design Critique & Checklist\n${critiqueRes.content}\n\n` +
		`# Winning Candidate Source (${winner.name})\n\`\`\`html\n${fs.readFileSync(winner.htmlPath, "utf8")}\n\`\`\`\n\n` +
		`Output ONLY the complete polished HTML document inside a single \`\`\`html ... \`\`\` code block ending with </html>.`;

	const polishRes = await callLLM(
		[
			{ role: "system", content: "You are a staff design engineer executing a crisp, complete visual polish pass." },
			{ role: "user", content: polishPrompt },
		],
		{ maxTokens: 32768, effort: "high", thinkBudget: 4096 },
	);

	let finalHtml = extractHtml(polishRes.content);
	let usedFallback = false;
	if (!/<\/html>/i.test(finalHtml)) {
		log("ui: warning — polish pass truncated; falling back to clean winning candidate!");
		finalHtml = fs.readFileSync(winner.htmlPath, "utf8");
		usedFallback = true;
	}
	const finalPath = path.join(outDir, "index.html");
	fs.writeFileSync(finalPath, finalHtml);
	const finalInfo = await renderAndAudit(chrome, "final", finalPath);

	// Write side-by-side contact sheet gallery.html
	const rel = (p) => path.relative(outDir, p);
	const allCards = [
		{ title: `FINAL (Vision-Polished ${winner.name}${usedFallback ? " fallback" : ""})`, info: finalInfo, hi: true },
		...cands.map((c, i) => ({ title: `Candidate ${i + 1}: ${c.name}`, info: c, hi: false })),
	];
	const cardsHtml = allCards
		.map(({ title, info, hi }) => {
			const a = info.audit;
			const meta = `${(info.bytes / 1024).toFixed(1)} KB · desk ovf ${a.desktop?.overflowPx ?? "?"}px · mob ovf ${a.mobile?.overflowPx ?? "?"}px · errs ${(a.consoleErrors?.length ?? 0) + (a.exceptions?.length ?? 0)}`;
			return `<section class="card${hi ? " win" : ""}"><div class="head"><div><h2>${title}</h2><div class="meta">${meta}</div></div><a class="btn" href="${rel(info.htmlPath)}" target="_blank">Open Live ↗</a></div><div class="shots"><figure><figcaption>Desktop 1440×900</figcaption><img src="${rel(info.deskPng)}"/></figure><figure><figcaption>Mobile 390×844</figcaption><img src="${rel(info.mobPng)}"/></figure></div></section>`;
		})
		.join("\n");
	const escCrit = critiqueRes.content.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
	const galleryPath = path.join(outDir, "gallery.html");
	fs.writeFileSync(
		galleryPath,
		`<!doctype html><html><head><meta charset="utf-8"><title>Inkjet Council UI Gallery</title><style>body{font-family:system-ui,sans-serif;background:#f3f4f6;color:#111827;margin:0;padding:22px}.card{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:16px;margin-bottom:20px}.card.win{border:3px solid #2563eb;background:#f8fbff}.head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}h2{margin:0;font-size:1.1rem}.meta{font-size:.82rem;color:#6b7280}.btn{background:#111827;color:#fff;text-decoration:none;padding:7px 12px;border-radius:8px;font-size:.82rem}.shots{display:grid;grid-template-columns:3.2fr 1fr;gap:12px}figure{margin:0}figcaption{font-size:.75rem;color:#6b7280;margin-bottom:4px}img{width:100%;border:1px solid #d1d5db;border-radius:8px}pre{background:#fff;padding:14px;border-radius:12px;border:1px solid #e5e7eb;white-space:pre-wrap;font-size:.85rem}</style></head><body><h1>Inkjet Council UI Comparison</h1>${cardsHtml}<h2>Vision Judge Critique</h2><pre>${escCrit}</pre></body></html>`,
	);

	const summary = {
		mode: "ui",
		winner: winner.name,
		usedFallback,
		r1_s: r1S,
		total_s: Number(((Date.now() - t0) / 1000).toFixed(1)),
		finalHtml: finalPath,
		galleryHtml: galleryPath,
		finalDesktopPng: finalInfo.deskPng,
		finalMobilePng: finalInfo.mobPng,
		finalAudit: finalInfo.audit,
	};
	fs.writeFileSync(path.join(outDir, "result.json"), JSON.stringify(summary, null, 2));
	log(`ui: done in ${summary.total_s}s -> ${finalPath} (gallery: ${galleryPath})`);
	process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
}

// ==============================================================================
// ENTRYPOINT
// ==============================================================================

async function main() {
	const { mode, opts, pos } = parseArgs(process.argv.slice(2));
	if (!mode || mode === "-h" || mode === "--help" || mode === "help") {
		process.stdout.write(
			"council.mjs — 3-worker parallel diverse Council + objective verifier + Synthesizer\n\n" +
				"  council code   --prompt <text|@file> [--lang python] [--test '<cmd>'] [--repo <dir> --files f1,f2] [--out <dir>]\n" +
				"  council ui     --prompt <text|@file> --out <dir> [--json]\n" +
				"  council reason --prompt <text|@file> [--n 3] [--effort high] [--out <dir>]\n",
		);
		return;
	}
	if (mode === "reason") await cmdReason(opts, pos);
	else if (mode === "code") await cmdCode(opts, pos);
	else if (mode === "ui") await cmdUi(opts, pos);
	else throw new Error(`unknown mode: ${mode} (use code, ui, or reason)`);
}

main().catch((err) => {
	process.stderr.write(`council error: ${err.message}\n`);
	process.exit(1);
});
