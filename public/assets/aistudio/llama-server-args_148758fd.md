For **16 GB VRAM + 32 GB system RAM** on recent `llama.cpp` (`llama-server`), your optimization space splits into **three distinct hardware/model regimes** across your model list:

1. **Full VRAM fit (`<= ~13–14 GB` total footprint):** Smaller dense/edge models like **Qwen3.5 (2B, 4B)** and **Gemma4 E2B** (or tightly quantized **Gemma4 12B** at short context). Every active layer and KV cache stays on GPU—token generation is memory-bandwidth bound on VRAM and latency is minimal.
2. **MoE + CPU expert offload (`26B–35B` MoE models):** Models like **Qwen3.6-35B** (MoE) and **Inkling-2-Mini** (~26B MoE) have large total weights but activate only a small subset of experts per token. Keeping attention/shared layers/KV on GPU while offloading routed experts to the 32 GB CPU/RAM lets you run ~26B–35B MoE models on 16 GB VRAM without blowing out GPU memory.
3. **Partial offload / heavy pressure (`27B` dense / `26B` larger weights):** Dense ~27B models (**Qwen3.8-27B**) or larger quants of **Gemma4 26B / 12B** exceed 16 GB VRAM once KV cache and compute buffers are included, forcing layer or FFN/expert splitting across GPU and CPU.

For **very narrow tasks** (classification, extraction, structured JSON, deterministic transforms, tight tool/routing calls), **accuracy** comes from low-entropy sampling, tight context windows, and schema/grammar constraints when needed, while **performance** comes from keeping compute/KV inside 16 GB VRAM without swapping or over-threading CPUs. *(Note: host/port, `--api-key`, `--no-warmup`, and logging/timeout flags are omitted because they do not directly govern inference speed or token accuracy.)*

---

### 1. Memory, Offload & Compute Arguments (Performance & VRAM/RAM)

| Argument(s) | Candidate / Possible Values | Inference Aspect Affected | Tuning Guidance for 16 GB VRAM + 32 GB RAM |
| --- | --- | --- | --- |
| `-ngl`, `--n-gpu-layers` | `all` (or `999`), `0`, or layer count (e.g., `16`–`48`) | **Throughput & VRAM/RAM split:** Determines how many transformer layers reside in GPU VRAM vs. CPU/RAM. Spilling past VRAM severely drops decode speed. | Use `all` (`999`) for Qwen3.5 2B/4B and Gemma4 E2B; tune downward or pair with MoE/offload flags for 12B–35B models. |
| `-fit`, `--fit` & `--fit-target` | `-fit`: `on`, `off`; `--fit-target`: e.g., `512`, `1024`, `2048` (MiB) | **VRAM headroom & auto-fitting:** Automatically adjusts offload/context to leave `--fit-target` MiB free per device. | Use `-fit on --fit-target 1024` (or `1536` if a desktop compositor uses VRAM) during sweeps; set `-fit off` when benchmarking exact manual offload splits. |
| `-ncmoe`, `--n-cpu-moe` (and `-ot` / `--override-tensor`) | `-ncmoe`: `0` up to total MoE layer count; `-ot`: tensor regex rules (e.g., `exps=CPU`) | **MoE decode speed & VRAM fit:** Keeps routed MoE expert weights in system RAM while keeping attention/shared weights on GPU. | Essential for **Qwen3.6-35B** and **Inkling-2-Mini** on 16 GB VRAM; sweep `-ncmoe` (or `-ot`) to fill ~14–15 GB VRAM without spilling into CPU swap. |
| `-c`, `--ctx-size` | Narrow tasks: `2048`, `4096`, `8192`, `16384`, `32768` | **KV cache VRAM & attention cost:** Pre-allocates KV cache memory up front and affects attention compute. | Narrow tasks rarely need 64K–262K context; keep `-c` tight (`2048`–`8192` when possible) so KV cache doesn't evict model layers from 16 GB VRAM. |
| `-fa`, `--flash-attn` | `on`, `off` | **Prefill speed & peak VRAM:** Computes attention in tiled SRAM without materializing a full `ctx x ctx` matrix in VRAM. | Keep `on` on modern GPUs—reduces peak memory spikes during prompt ingestion and speeds up longer prompts. |
| `-ctk`, `--cache-type-k` & `-ctv`, `--cache-type-v` | `f16`, `q8_0`, `q4_0`, `q5_0`, `q5_1` (or architecture-supported types) | **KV VRAM footprint vs. numerical precision:** Compresses K and V caches below `f16`. | Sweep `f16` vs. `q8_0` (and `q4_0` only if VRAM-starved). `q8_0` cuts KV memory roughly in half with minimal accuracy loss, though very tight/quantized KV can subtly hurt long-context precision. |
| `-kvo`, `--kv-offload` | `on` / enabled, `off` (`-nkvo`) | **KV placement (VRAM vs. CPU):** Controls whether KV cache is offloaded to GPU or kept on CPU. | Keep enabled when VRAM allows; test disabling (`-nkvo`) only when trying to squeeze larger weights into 16 GB VRAM at the cost of slower attention. |
| `-b`, `--batch-size` & `-ub`, `--ubatch-size` | `-b`: `512`, `1024`, `2048`, `4096`; `-ub`: `256`, `512`, `1024`, `2048` (with `-ub <= -b`) | **Prompt processing (prefill) speed & workspace VRAM:** Controls logical batching and physical microbatch size per forward pass. | Larger `-ub` generally boosts prompt ingestion (`pp`) up to a point, while smaller `-ub` lowers peak activation memory. Test pairs like `2048/512`, `2048/1024`, and `4096/2048`. |
| `-t`, `--threads` & `-tb`, `--threads-batch` | e.g., `4`, `8`, `12`, `16` (tuned to physical/P-cores vs. logical threads) | **CPU compute throughput:** Governs CPU threads during token generation (`-t`) and prompt/batch processing (`-tb`). | Oversubscribing threads (e.g., dumping all logical/E-cores blindly) can hurt speed due to cache/synchronization overhead. Crucial when MoE experts or layers run on CPU. |
| `-np`, `--parallel` | `1`, `2`, `4` (or `-1` auto) | **Concurrency & per-slot context:** Sets concurrent request slots; total `-c` is split across slots (`ctx / parallel` per slot). | For a single-worker narrow-task benchmark/pipeline, test `1` first so a single request gets the full context budget and avoids slot KV overhead. |
| `-kvu`, `--kv-unified` | `on` (`-kvu`), `off` (`-no-kvu`) | **KV buffer allocation:** Uses a single unified KV buffer across sequences instead of per-slot buffers. | Test toggling when running multiple slots or long prompts to see if it reduces peak KV waste on your build. |
| `-lm`, `--load-mode` (and `--repack`) | `-lm`: `auto`, `mmap`, `mlock`, `mmap+mlock`, `none`, `dio`; `--repack`: `on` / `off` (`--no-repack`) | **Model load behavior & CPU-offloaded weight layout:** Controls how GGUF weights are mapped/pinned in RAM and repacked for CPU execution. | In newer `llama.cpp`, `-lm` supersedes legacy `--mmap`/`--no-mmap`/`--mlock` flags. `--repack` mainly affects weights that remain on CPU. |
| `--cache-ram` | `0`, `-1`, or MiB limit (e.g., `4096`, `8192`) | **Prompt cache RAM cap:** Caps RAM used by server prompt caching (`0` disables, `-1` unlimited). | For isolated narrow-task evaluation runs, `0` avoids cross-request cache interference; in production with shared system prompts, a positive cap can speed repeated prefixes. |

---

### 2. Sampling, Formatting & Constraint Arguments (Accuracy & Determinism)

For **narrow tasks**, accuracy is heavily shaped by how tightly you constrain randomness and output structure:

| Argument(s) | Candidate / Possible Values | Inference Aspect Affected | Tuning Guidance for Narrow Tasks |
| --- | --- | --- | --- |
| `--temp` | `0.0` (greedy/deterministic) up to `0.2`–`0.8` (or model-recommended `0.6`–`1.0` for reasoning/chat) | **Output randomness vs. reasoning diversity:** Scales logit temperature before sampling. | Start around `0.0`–`0.2` for strict extraction/classification/JSON; if a model (especially reasoning-capable checkpoints) gets stuck in loops or misses edge cases at `0.0`, test `0.2`–`0.6`. |
| `--min-p` | `0.0` (off), `0.05`, `0.10` | **Tail token pruning:** Drops tokens whose probability is less than `min-p * max_token_prob`. | Works well when `--temp > 0` to cut garbage tail tokens without over-clipping flat distributions. |
| `--top-p` & `--top-k` | `--top-p`: `1.0` (off), `0.9`, `0.95`; `--top-k`: `0` (off), `20`, `40`, `64` | **Candidate token pool:** Restricts sampling to top cumulative probability (`top-p`) or top `K` tokens (`top-k`). | At `--temp 0`, sampling is effectively greedy regardless; when sampling is active, test `0` / `1.0` (disable) or model-recommended defaults. |
| `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty` | `--repeat-penalty`: `1.0` (off) to `1.15`; penalties: `0.0` to `0.5` | **Repetition suppression:** Penalizes repeated tokens/sequences over `--repeat-last-n` (e.g., `64` or `256`). | Keep near `1.0` / `0.0` for short structured outputs so you don't penalize required JSON keys, field names, or repeated labels; raise slightly only if verbose loops occur. |
| `-j` / `--json-schema` or `--grammar` / `--grammar-file` | Valid JSON Schema string/file or GBNF grammar | **Structural validity & formatting accuracy:** Masks invalid tokens during decoding so outputs conform to the schema/grammar. | High-leverage for narrow structured tasks; note that grammar/schema masking adds per-token CPU/sampler overhead and can slightly alter reasoning style if forced before final answers. |
| `--jinja` & `--reasoning-format` | `--jinja`: enabled/flag; `--reasoning-format`: `none`, `deepseek`, etc. (varies by `llama.cpp` version) | **Prompt template & thinking-token handling:** Controls chat/tool template rendering and whether reasoning traces are separated or suppressed. | Ensure chat/tool templates match the model family. For narrow low-latency tasks, check whether thinking/reasoning blocks help accuracy or waste tokens/latency. |
| `-s`, `--seed` | Fixed integer (e.g., `42`) during tuning; `-1` for random | **Reproducibility:** Fixes RNG seed for repeatable comparisons across parameter sweeps. | Lock a fixed seed when comparing `--temp > 0` or offload/batch changes so accuracy deltas aren't RNG noise. |

---

### 3. Practical Search Space for Your Optimizer / Sweeper

Because `llama.cpp` CLI flags evolve rapidly across builds, **always parse `llama-server --help` (or JSON `/props` / build info) at runtime** before launching sweeps so deprecated or renamed flags don't fail.

* **Tier 1 — High-impact hardware/memory knobs (sweep first per model & GGUF quant):**
`n_gpu_layers`, `n_cpu_moe` (for MoE models like Qwen3.6-35B and Inkling-2-Mini), `ctx_size`, `flash_attn`, `cache_type_k` / `cache_type_v`, `batch_size`, `ubatch_size`, `threads`, `threads_batch`, and `fit` / `fit_target`.
* **Tier 2 — Task-accuracy & output-control knobs (sweep on your narrow-task eval set):**
`temp`, `min_p`, `top_p`, `top_k`, `repeat_penalty`, `json_schema` / `grammar`, and `reasoning_format` / thinking behavior.

If you share whether your optimizer targets **single-request latency**, **batch/throughput**, or a **Pareto frontier of accuracy vs. tokens/sec** (and which GGUF quants you're testing), I can help structure a compact search grid or scoring objective for your sweep.
