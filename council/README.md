# Inkjet Council (`council.mjs`)

Zero-dependency Node.js 22+ CLI that runs a **3-worker parallel diverse Council + objective verifier + single Synthesizer** against a local Inkling-2-Mini server (or any OpenAI-compatible vLLM endpoint).

Because `ingine-v2` serves `c3–c8` concurrency at **440–819 agg tok/s** with prefix caching, 3 parallel passes finish in ~1.5–2× single-worker wall time at $0 cost while dramatically boosting coding, reasoning, and UI quality.

## Requirements

- Node.js 22+ (uses built-in `fetch` and `WebSocket` — no `npm install` needed)
- A running Inkling-2-Mini vLLM endpoint (defaults to `http://127.0.0.1:8000/v1`, model `inkling-2-mini`)
- For `ui` mode: headless Chrome or Chromium (`COUNCIL_CHROME` or auto-discovered from Playwright / system paths) + vision enabled on the server (`VISION=1`)

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `COUNCIL_URL` (or `OPENAI_BASE_URL`) | `http://127.0.0.1:8000/v1` | OpenAI-compatible API base or `/chat/completions` URL |
| `COUNCIL_MODEL` | `inkling-2-mini` | Model ID |
| `COUNCIL_API_KEY` (or `OPENAI_API_KEY`) | _(empty)_ | Optional Bearer token |
| `COUNCIL_CHROME` | _(auto)_ | Path to Chrome/Chromium binary for `ui` mode |
| `COUNCIL_TIMEOUT_MS` | `240000` | Per-request timeout (ms) |

## Usage

### 1. Coding (`code`)
Launches 3 diverse solvers (`minimalist`, `proof_edge`, `lateral`) in parallel + a differential edge-case generator (for standalone Python) or isolated `git worktree` `--test` execution (for repo diffs), followed by 1 Synthesizer pass:

```bash
# Standalone algorithmic problem with optional test command ({file} is replaced per candidate)
node council/council.mjs code \
  --prompt "Implement a fast O(N log N) longest positive-sum subarray solver reading N and array from stdin." \
  --lang python \
  --test "python3 my_tests.py {file}" \
  --out ./out-code

# Multi-file repo patch evaluated in isolated temporary git worktrees
node council/council.mjs code \
  --prompt "Fix off-by-one bug in parser" \
  --repo /path/to/repo \
  --files src/parser.py,tests/test_parser.py \
  --test "pytest tests/test_parser.py" \
  --out ./out-patch
```

### 2. Web / UI Design (`ui`)
Generates 3 distinct art directions (`editorial_swiss`, `expressive_craft`, `compact_highcraft`) in parallel, renders each at Desktop (`1440×900`) and Mobile (`390×844`) in headless Chromium with DOM overflow & console-error audits, runs a native vision critique to pick the winner + polish checklist (Round 2A), executes a surgical polish pass (Round 2B), and writes `index.html` + a side-by-side `gallery.html`:

```bash
node council/council.mjs ui \
  --prompt "Build an interactive 2-operator FM synthesizer with live oscilloscope and 1-octave keyboard." \
  --out ./out-ui
```

### 3. Hard Reasoning (`reason`)
Runs 3 diverse reasoning lenses (`first_principles`, `adversarial_edge`, `alternative_path`). Skips Round 2 automatically on unanimous `\boxed{...}` agreement; otherwise runs a cross-critique Synthesizer:

```bash
node council/council.mjs reason \
  --prompt "How many positive integers n <= 1000 are coprime to 30 with n^2 - 1 divisible by 7?" \
  --out ./out-reason
```
