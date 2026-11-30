# llama-opt — C++20 `llama-server` Auto-Tuner for Code Generation

`llama-opt` is a zero-dependency, compiled C++20 command-line optimizer that auto-discovers host hardware (CPU cores/SMT, SIMD extensions, cache topology, NUMA, RAM, and CUDA/ROCm/Metal GPUs), inspects local GGUF model headers, probes candidate `llama-server` configurations against the `migfig/q-bench` Node.js ES module code-generation suite (`cg-lru-ttl`, `cg-anti-hack-parser`, `cg-reactive-dag-scheduler`), and writes a timestamped optimization report (`llama-server-config.json`, `llama-server-config.yaml`, `run-llama-server.sh`, and `REPORT.md`).

Requires `g++` (C++20) to build and `node` (Node.js) in `PATH` to run the sandboxed `q-bench` code-generation verifier.

## Build & Test

```bash
cd cli
make
make test
```

## Quick Start

```bash
# Dry-run verification (real hardware discovery + real unit test verifier)
./llama-opt --model qwen2.5-coder-7b-instruct-q4_k_m.gguf --dry-run -vv

# Live optimization against a local llama-server binary and GGUF model
./llama-opt --model /models/qwen2.5-coder-14b-q4_k_m.gguf \
  --llama-server /usr/local/bin/llama-server \
  --ctx-size 8192 \
  --goal balanced \
  --max-probes 6
```
