# Prompt to Recreate `llama-opt` (Full-Stack Edition)

Copy and paste the prompt below into a coding agent or LLM to recreate the complete **`llama-opt`** application (C++20 CLI + `llama-opt.config.json` + Express backend + React 19 / Tailwind v4 Web Workbench) matching every feature, safeguard, report format, and UX detail of the current codebase.

---

```markdown
Build a complete full-stack developer application named **`llama-opt`** — a high-speed C++20 CLI optimizer and web workbench for automatically tuning `llama.cpp` `llama-server` arguments for local LLM code-generation workloads.

Do not add any AI assistant/chatbot widgets or mock telemetry to the app. Keep the UI clean, technical, and functional.

---

## 1. Architecture & File Layout

Create a repository with three integrated layers:

1. **C++20 CLI Engine (`cli/`)** — Zero third-party dependencies (standard C++20 + POSIX sockets/threads on Linux/macOS, compiled with `g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -pthread`):
   - `cli/Makefile` (`llama-opt` binary, `llama-opt-tests` test runner, `make test`, `make clean`)
   - `cli/README.md`
   - `cli/src/types.hpp`
   - `cli/src/config.hpp`, `cli/src/config.cpp` (custom recursive-descent JSON parser & serializer; no hardcoded magic tuning constants)
   - `cli/src/logger.hpp`, `cli/src/logger.cpp` (ANSI console logger + progress/ETA bar + unconditional unbuffered `llama-opt.log` file writer with ANSI escapes stripped)
   - `cli/src/hardware.hpp`, `cli/src/hardware.cpp` (host CPU, RAM, NUMA, SIMD ISA, `ulimit -l` memlock, and GPU/VRAM discovery)
   - `cli/src/gguf.hpp`, `cli/src/gguf.cpp` (binary GGUF v2/v3 metadata & tensor header inspector, MTP/NextN detection, companion auxiliary discovery, directory scanner)
   - `cli/src/http_client.hpp`, `cli/src/http_client.cpp` (minimal POSIX TCP/HTTP client + strict JSON string/number extractors)
   - `cli/src/evaluator.hpp`, `cli/src/evaluator.cpp` (`q-bench/code_generation` 135-point ES module benchmark runner + Node.js sandbox + dry-run simulator)
   - `cli/src/optimizer.hpp`, `cli/src/optimizer.cpp` (`llama-server --help` capability prober, unique non-deprecated arg builder, regime classifier, candidate matrix builder, server lifecycle manager, checkpoint resume)
   - `cli/src/reporter.hpp`, `cli/src/reporter.cpp` (writes `llama-server-config.json`, `llama-server-config.yaml`, `REPORT.md`, `run-llama-server.sh`, `llama-opt.checkpoint.json`)
   - `cli/src/main.cpp` (CLI flag parser, signal handling `SIGINT`/`SIGTERM`, `--scan-models`, `--resume`, `--dry-run`, live runs)
   - `cli/tests/test_suite.cpp` (comprehensive automated C++20 test suite verifying every subsystem)

2. **Central Configuration (`./llama-opt.config.json`)** — Single source of truth shared by both CLI and Node backend so tuning policies, scoring weights, auxiliary discovery rules, dry-run hardware/model profiles, UI presets, and catalog overrides are externally configurable rather than hardcoded:
   - `paths`: `models_dir`, `models_cache_file` (`./llama-opt.models-cache.json`), `reports_dir` (`./reports` — **not** `/tmp`), `llama_server_bin`
   - `defaults`: `host` (`127.0.0.1`), `port` (`18080`), `ctx_size` (`8192`), `max_probes` (`8`), `timeout_sec` (`180`), `live_run_timeout_sec` (`14400`), `goal` (`balanced`), `format` (`both`), `verbosity` (`1`), `seed` (`42`), `parallel_slots` (`1`)
   - `ui`: `default_verbosity`, `context_options`, `model_presets`
   - `tuning`: `cuda_reserve_mb`, `vram_safety_margin_mb`, `moe_shared_overhead_ratio`, `fit_target_primary_mb`, `fit_target_tight_mb`, `spec_draft_n_max`, `spec_draft_p_min`, `rocm_fallback_vram_mb`, `rocm_fallback_free_mb`, `dry_run_step_eta_sec`, `live_step_eta_sec`, `eval_max_tokens`, `reasoning_budget_balanced`, `reasoning_budget_quality`, `reasoning_effort_balanced`, `reasoning_effort_quality`, `reasoning_eval_extra_tokens`
   - `scoring`: `quality_floor`, `quality_scale`, and goal weights for `balanced`, `throughput`, `latency`, `quality`
   - `auxiliary_discovery`: `subfolders`, `mmproj_tokens`, `lora_tokens`, `draft_tokens`, `draft_tensor_tokens`, `mtp_tensor_tokens`, `mtp_kv_suffixes`, `draft_max_block_count`, `draft_auto_max_mb`, `min_parent_match_score`, `generic_tokens`
   - `model_catalog_overrides.files`: map of `{ [filenameOrPath]: { role, parent_model } }`
   - `dry_run_profiles` & `default_profile`: metadata templates for `--dry-run` simulation when testing model filenames offline.

3. **Express + Vite Backend (`server.ts`, port 3000)** & **React 19 + TypeScript + Tailwind v4 Frontend (`src/App.tsx`, `src/components/AnsiLogViewer.tsx`)**.

---

## 2. C++20 CLI Specifications (`cli/`)

### 2.1 CLI Options (`main.cpp`)
Support all flags (reject duplicate/conflicting flags at parse time):
- `-m, --model <path>` (or filename relative to `--models-dir`)
- `--resume <report_dir>` (resumes a partial/interrupted report directory; restores checkpoint options unless explicitly overridden on CLI)
- `--config <path>` (defaults to auto-discovering `./llama-opt.config.json` or `../llama-opt.config.json`)
- `--models-dir <dir>`
- `--scan-models <dir>` (scans directory, prints JSON summary on stdout without noisy info logs, exits)
- `-b, --llama-server <bin>`
- `--host <addr>`, `-p, --port <port>`
- `-c, --ctx-size <tokens>`, `-n, --max-probes <1..12>`, `-t, --threads <count>`, `--timeout <sec>`
- `-g, --goal <balanced|throughput|latency|quality>`
- `-f, --format <both|json|yaml>`
- `-o, --output-dir <dir>` (creates timestamped folder `llama-opt-report-YYYYMMDD-HHMMSS` inside `--output-dir`, default `./reports`)
- Auxiliary paths & explicit enable/disable toggles:
  - `--mmproj <path>`, `--use-mmproj` / `--no-mmproj`
  - `-md, --draft-model <path>`, `--use-draft` / `--no-draft`
  - `--lora <path>`, `--use-lora` / `--no-lora`
  - `--use-mtp` / `--no-mtp`
- `--dry-run` (runs real hardware discovery, GGUF header inspection if file exists, capability probing if available or simulated, and real Node.js unit-test verification with realistic simulated inference timings)
- `-v / -vv / -vvv / --verbose [0..3]`, `--quiet`, `--no-color`, `--no-progress`, `-h/--help`, `--version`

### 2.2 Persistent Logging, Signal Safety & Checkpointing
- Create the active report folder immediately before running probes and open `<report_dir>/llama-opt.log`.
- **Every log message** (INFO, WARN, ERR, DEBUG, TRACE) is written to `llama-opt.log` unconditionally (ignoring `--quiet`/`-v` console filter), with ANSI escape codes stripped and flushed immediately, so users can inspect full diagnostics after timeouts/errors.
- Emit parseable `PROGRESS [<bar>] <pct>% | Step X/Y | Step ETA MM:SS | Full ETA MM:SS | <probe_id> (<stage>)` lines to stdout so both terminal users and the web UI track real-time progress.
- Save report artifacts + `llama-opt.checkpoint.json` incrementally **after every completed probe**, storing completed `ProbeResult` entries, status (`running` / `completed` / `interrupted`), elapsed seconds, and CLI options.
- Handle `SIGINT`/`SIGTERM` gracefully: stop the active `llama-server` child process cleanly, flush partial checkpoint (`status="interrupted"`) and partial `REPORT.md`/`llama-server-config.*`, and exit cleanly so `--resume` can continue from the next unfinished probe.

### 2.3 GGUF Inspection, Auxiliary Discovery & Model Catalog (`gguf.cpp`)
- Parse binary GGUF v2/v3 headers, KV pairs (strings, integers, arrays), and tensor names/infos (no mmap needed).
- Extract `general.architecture`, `general.name`, `block_count`, `context_length`, `embedding_length`, `head_count`, `head_count_kv`, `expert_count`, `expert_used_count`, quantization from filename/KV, and compute `estimated_kv_cache_mb_per_4k`.
- **Detect embedded MTP / NextN heads**: inspect tensor names (`mtp_tensor_tokens`, e.g., `.nextn.`, `.mtp.`) and KV keys (`mtp_kv_suffixes`, e.g., `.nextn_predict_layers`) -> set `has_embedded_mtp = true`.
- **Classify GGUF file roles** cleanly so auxiliary/speculative files don't clutter base model selectors:
  - `mmproj` if clip/vision architecture or filename contains `mmproj_tokens`
  - `lora` if `general.type == "adapter"`, `adapter.type == "lora"`, or filename/tensors match `lora_tokens`
  - `draft` (speculative decoder / EAGLE / Medusa / small speculator) if architecture is `eagle`/`speculator`/`medusa`, tensor names match `draft_tensor_tokens`, filename matches `draft_tokens`, OR file has `block_count <= draft_max_block_count` OR `(size_mb <= draft_auto_max_mb && not marked base model)`
  - Respect user `catalog_overrides` (`role` and `parent_model` = `""` auto, `"*"` all, `"none"` unassigned, or exact parent filename/path).
- **Parent-to-Auxiliary Matching**:
  - Score filename token stems against base model filenames (ignoring `generic_tokens` and rejecting conflicting parameter-size tokens like `4B` vs `35B` on mmproj/lora). Only attach auxiliaries meeting `min_parent_match_score` (or explicit `parent_model` override) so auxiliaries from Model A never accidentally attach to Model B.
- `--scan-models <dir>` outputs JSON containing `{ dir, exists, models: [...], all_files: [...], aux_files: { mmproj, draft, lora } }`, where `models` excludes drafts/mmproj/loras/ignored files, while `all_files` returns every discovered `.gguf` with `detected_role`, `effective_role`, `override_parent`, `resolved_parent`, size, layers, architecture, and MTP metadata.

### 2.4 Modern Non-Deprecated `llama-server` Arg Probing & Deduplication (`optimizer.cpp`)
- Run `llama-server --help` (via `popen` / pipe) and parse supported flags using **exact flag boundary tokenization** (must match `-short` or `--long` as discrete tokens — e.g. `--fit-target` must NOT falsely enable `--fit`, `-nkvo` must NOT enable `-kvo`, `-no-kvu` must NOT enable `-kvu`, `--no-repack` must NOT enable `--repack`, `--reasoning-format` must NOT enable `--reasoning`).
- Reject deprecated flags (`--mlock`, `--no-mmap`, `--draft-max`, etc.); prefer modern equivalents (`-lm / --load-mode`, `--spec-draft-n-max`).
- Enforce `canonical_server_arg_key()` deduplication so no two synonymous flags (e.g., `-m` and `--model`, `-ngl` and `--gpu-layers`, `-nkvo` and `--no-kv-offload`, `--reasoning` and `-rea`) are ever emitted in the same probe command.
- Enforce mutual exclusivity between `--spec-type draft-mtp` and external draft `-md <path>` (`--spec-type` wins when both embedded MTP and `--use-mtp` are enabled; otherwise falls back to `-md` if `--use-draft` is active).
- Respect CLI toggles: if `--no-mmproj` / `--no-draft` / `--no-lora` / `--no-mtp` are passed, suppress those arguments completely even when overrides or discovered paths are present.

### 2.5 Hardware-Aware Candidate Matrix & Reasoning Probes
- Classify into `ModelRegime`:
  - `FullVramFit` (whole model + KV + reserve fits in free VRAM -> `ngl=999`)
  - `MoeCpuExpertOffload` (MoE model whose dense+KV fits VRAM with `ncmoe` expert CPU offload -> **never** test `ncmoe=0` if full experts would overflow VRAM; sweep calculated safe `ncmoe` values, `-ot exps=CPU`, `--fit`, KV cache quantization `f16`/`q8_0`/`q4_0`, batch/ubatch `512/128` -> `2048/512`, thread vs thread_batch sweeps, `-lm` load mode, `--repack`/`-nr`, and `--cache-ram 0`)
  - `PartialOffload` (`ngl` layer budget calculation + `--fit`)
  - `CpuOnly` (`ngl=0`, NUMA/AVX-aware threads, batch/ubatch, `--repack`)
- Include **reasoning probes** (`--reasoning`, `--reasoning-format`, `--reasoning-effort`, `--reasoning-budget`):
  - Keep fast/throughput baseline probes bounded/off (`--reasoning off --reasoning-format deepseek`), and schedule bounded reasoning (`--reasoning on --reasoning-effort medium --reasoning-budget 512`) and deep reasoning (`--reasoning-effort high --reasoning-budget 1024`) when `--goal quality` or higher `max_probes` is selected, adding `reasoning_eval_extra_tokens` to completion `max_tokens` during evaluation so thinking tags don't truncate code output.

### 2.6 `q-bench/code_generation` Evaluator & Accurate Telemetry (`evaluator.cpp`, `http_client.cpp`)
- Evaluate 3 deterministic ES-module JavaScript coding tasks (45 pts each = **135 pts total**):
  1. `cg-lru-ttl` (LRU cache with per-entry TTL expiration & eviction metrics)
  2. `cg-anti-hack-parser` (robust bracket/escape/state-machine expression/config parser)
  3. `cg-reactive-dag-scheduler` (reactive topological DAG scheduler with cycle detection & diamond glitch-freedom)
- Strip `<think>...</think>` blocks and extract fenced JS code blocks; verify via `node --check`, static safety/anti-stub regex hygiene linter, 7 functional assertions, and a multi-step workload trace inside an isolated Node.js ES-module subprocess.
- Send `"cache_prompt": false` on `/v1/chat/completions` requests so probes don't get artificially inflated prompt speeds from cached prefixes.
- **Critical JSON extraction rule (`http_client.cpp`)**: `json_extract_string` and `json_extract_number` must scan using structural JSON tokenization (`find_json_key_colon`), skipping keys inside string literal values (otherwise generated code containing fake JSON snippets like `"predicted_per_second": 9999` corrupts measured tok/s!). Compute `eval_tok_s` and `prompt_tok_s` from `timings.predicted_per_second` / `timings.prompt_per_second`, falling back to `completion_tokens / generation_ms` rather than unrealistically high constants.
- **Dry-run simulator**: derive realistic throughput/TTFT/memory estimates grounded in hardware cores/VRAM/MoE bandwidth and penalize any configuration whose estimated VRAM exceeds free VRAM (`ncmoe=0` overflow).

### 2.7 Report Bundle (`reporter.cpp`)
Save in `<output_dir>/llama-opt-report-YYYYMMDD-HHMMSS/`:
- `llama-server-config.json`: metadata, `status`, `resumed`, `completed_steps`, `total_steps`, `optimal_config` (including `cli_args`), `benchmark_metrics`, and `probes` array where **every probe object includes its exact `cli_args: string[]`**, `server_started`, `startup_ms`, `failure_reason`, sampling, reasoning, aux, metrics, and composite `efficiency_score`.
- `llama-server-config.yaml`
- `REPORT.md` (comprehensive markdown rationale, hardware summary, auxiliary & MTP status, probe comparison table, per-task q-bench breakdown, optimal command)
- `run-llama-server.sh` (executable launch script with winner flags)
- `llama-opt.checkpoint.json` & `llama-opt.log`

---

## 3. Express Backend (`server.ts`) Specifications

Serve on **port 3000** (`server.requestTimeout = 0`) with Vite middleware in dev:
- `GET /api/config` & `POST /api/config`: read/persist `llama-opt.config.json` paths (`models_dir`, `reports_dir`, `llama_server_bin`) and defaults.
- `GET /api/models?dir=...&refresh=1`:
  - When `refresh !== '1'`, serve from `./llama-opt.models-cache.json` immediately if matching `dir`, applying live `model_catalog_overrides` and recalculating base-model vs auxiliary associations without re-reading disk.
  - When `refresh=1` (or cache missing), run `cli/llama-opt --scan-models <dir> --config llama-opt.config.json` asynchronously (`execFileAsync` with generous `maxBuffer`), save raw catalog to `./llama-opt.models-cache.json`, apply overrides, and return JSON. Ensure stdout JSON extraction is clean even if stderr/warnings exist.
- `POST /api/models/overrides`: update `model_catalog_overrides.files[key]` (`role` and `parent_model`) in `llama-opt.config.json`, rebuild the cached catalog from `llama-opt.models-cache.json`, and return the updated catalog immediately.
- `GET /api/cli/info`: check `llama-opt` binary availability, `llama-server` executable status, and return allowed files under `cli/` for source inspection.
- `GET /api/cli/file?path=...`: safely read files from `cli/` allowlist.
- `GET /api/reports` & `GET /api/reports/:folder`: list saved/resumable report folders under configured `reports_dir` (parsing `llama-opt.checkpoint.json`, `llama-server-config.json`, status, completed/total steps, `resumable` flag, model name) and fetch all artifacts (`REPORT.md`, `llama-server-config.json`, `llama-server-config.yaml`, `run-llama-server.sh`, `llama-opt.log`).
- `POST /api/cli/run` & `POST /api/cli/run-stream`:
  - Spawn `cli/llama-opt` with validated flags (prefixing relative model names with `modelsDir`, passing `--use-mmproj`/`--no-mmproj`, `--use-draft`/`--no-draft`, `--use-lora`/`--no-lora`, `--use-mtp`/`--no-mtp`, `--resume <reportDir>` when resuming, `--output-dir <reportsDir>`).
  - `/api/cli/run-stream` streams **real-time NDJSON events** (`start`, `chunk`, `heartbeat`, `done`) cleanly, pipes stdout/stderr unbuffered, monitors active report directory to collect artifacts on completion or interruption, uses extended `live_run_timeout_sec` (default 4h) for live runs vs 120s for dry runs, and kills the entire child process group (`SIGINT` -> grace -> `SIGKILL` to `llama-opt` and any spawned `llama-server`) if the HTTP client disconnects or aborts.

---

## 4. Web UI (`src/App.tsx` & `src/components/AnsiLogViewer.tsx`)

Build a crisp, responsive dark/light-themed workbench (5 top-level sections: **Workbench**, **Models & Aux**, **Probe Matrix**, **Artifacts**, **C++20 Source**):

1. **Top Navigation Bar**: brand title `llama-opt`, 5 tabs (showing catalog file count badge on `Models & Aux`), live/dry-run status pill, Dark/Light theme toggle persisted in `localStorage`.
2. **Workbench Tab**:
   - **Paths & Model Selector**: `Models Directory` with `Scan` (cache-first) & `Re-scan` (refresh disk) buttons, `GGUF Model` dropdown populated by scanned base models + config presets + custom path fallback, `llama-server` binary input with live availability badge.
   - **Auxiliary Files Toggles & Overrides**: checkboxes + optional path overrides for Vision (`--mmproj`), Embedded MTP (`--spec-type draft-mtp`, with detected NextN layer count badge), External Draft (`-md`), and LoRA Adapter (`--lora`), auto-showing the matched auxiliary filenames for the selected model and faithfully passing `--no-*` when unchecked.
   - **Tuning Controls**: `Run Mode` selector (`Dry-Run` vs `Live Benchmark`) plus quick **Dry-Run** and **Run Live** action buttons, **Stop Run** abort button when running, `Optimization Goal` (`balanced`, `throughput`, `latency`, `quality`), `Context (--ctx-size)`, `Max Probes` (1..12), `Verbosity`, `Output Format`, and `Force Threads`.
   - **Saved & Partial / Resumable Runs Strip**: lists recent runs in `./reports` with status (`completed` / `interrupted` / partial step count), `Load Report` button, and `Resume Run` button on incomplete runs.
   - **Auto-Discovered Hardware & Recommended Command Card**: shows CPU/RAM/Backend/Layers metrics, plus an interactive **Probe Command Selector dropdown** defaulting to `Optimal Winner` and listing **every evaluated probe**, letting users switch to any non-optimal probe, see its score/tok/s/q-bench pass rate/failure note, and **Copy Command** with 1 click.
   - **Live CLI Execution Output (`AnsiLogViewer`)**: renders real-time ANSI-colored terminal stream (`\x1b[...m` spans), sticky auto-scroll to bottom (pausing cleanly only if user manually scrolls up, with a "Jump to Latest" affordance), plus live parsed `PROGRESS` bar with Step ETA and Full ETA.
3. **Models & Aux Catalog Tab**:
   - Search & filter (`All`, `Base Models`, `Aux / Hidden`) cards view over all scanned GGUF files in `models_dir`.
   - Displays file size, architecture, layer count, quantization, embedded MTP badge, detected role, and matched auxiliaries.
   - Allows overriding any file's **File Role** (`Auto`, `Base Model`, `Auxiliary: Draft`, `Auxiliary: Vision`, `Auxiliary: LoRA`, `Hidden / Ignore`) and **Parent Model** (`Auto-match`, `Unassigned`, `All (*)`, or specific base model) — persisting immediately to `llama-opt.config.json` and updating the Workbench model dropdown.
4. **Probe Matrix Tab**:
   - Sortable table (`Efficiency Score`, `Gen tok/s`, `Lowest TTFT`) comparing all probes across threads, offload/fit/`ncmoe`/`-ot`, batch/ubatch, FA, KV/aux, sampling/reasoning, `q-bench` points/tasks, Gen tok/s, Prompt tok/s, TTFT, Score, and a **CLI Args** column with a **Copy** button and **Args** expand/collapse drawer showing the exact `llama-server` command + failure reason + "Load in Workbench" shortcut for every probe.
5. **Artifacts Tab**:
   - File tabs for `REPORT.md`, `llama-server-config.json`, `llama-server-config.yaml`, `run-llama-server.sh`, and `llama-opt.log`.
   - `Copy File` button and a **`Markdown` (Preview) / `Raw` view toggle** on `REPORT.md` using `react-markdown` + `remark-gfm` styled cleanly for tables, headings, blockquotes, and fenced/inline code blocks in both light and dark modes.
6. **C++20 Source Tab**:
   - File browser + copyable viewer for all files under `cli/`.

---

## 5. Verification Requirements

1. Compile `cli/llama-opt` cleanly with zero warnings (`make -C cli -j2`) and pass all unit tests (`make -C cli test`) covering GGUF v3 parsing, MTP/aux discovery, catalog overrides, q-bench ESM sandbox, `--help` deprecation/boundary parsing, arg deduplication & exclusivity, JSON string-content speed extraction safety, MoE VRAM overflow penalties, `--no-*` aux suppression, persistent `llama-opt.log`, checkpointing + `--resume`, and per-probe `cli_args` serialization.
2. Pass strict TypeScript (`npm run lint` / `tsc --noEmit`) and production Vite build (`npm run build`).
3. Verify `/api/models`, `/api/reports`, and `/api/cli/run-stream` NDJSON streaming end-to-end against `llama-opt --dry-run`.
```
