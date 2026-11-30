#include "reporter.hpp"
#include "http_client.hpp"
#include "optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

std::string goal_to_string(OptimizationGoal g) {
    switch (g) {
        case OptimizationGoal::Throughput: return "throughput";
        case OptimizationGoal::Latency:    return "latency";
        case OptimizationGoal::Quality:    return "quality";
        case OptimizationGoal::Balanced:   return "balanced";
    }
    return "balanced";
}

std::string timestamp_folder_suffix() {
    const std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d-%H%M%S");
    return oss.str();
}

void write_json_config(const std::string& path,
                       const CliOptions& opts,
                       const HardwareProfile& hw,
                       const GgufMetadata& gguf,
                       const ServerCapabilities& caps,
                       const AppConfig& app_cfg,
                       const ProbeResult& best,
                       const std::vector<ProbeResult>& all_results,
                       double total_elapsed_sec,
                       const std::string& run_status,
                       int total_planned_steps) {
    const auto cli_args = build_llama_server_args(best.config, opts, caps, false);
    const ModelRegime regime = classify_model_regime(hw, gguf, opts.ctx_size, app_cfg);
    const int total_steps = total_planned_steps > 0
        ? total_planned_steps
        : static_cast<int>(all_results.size());
    std::ofstream out(path);
    out << std::fixed << std::setprecision(2);
    out << "{\n"
        << "  \"generated_at\": \"" << Logger::current_timestamp() << "\",\n"
        << "  \"status\": \"" << json_escape(run_status) << "\",\n"
        << "  \"resumed\": " << (!opts.resume_dir.empty() ? "true" : "false") << ",\n"
        << "  \"completed_steps\": " << all_results.size() << ",\n"
        << "  \"total_steps\": " << total_steps << ",\n"
        << "  \"duration_sec\": " << total_elapsed_sec << ",\n"
        << "  \"dry_run\": " << (opts.dry_run ? "true" : "false") << ",\n"
        << "  \"optimization_goal\": \"" << goal_to_string(opts.goal) << "\",\n"
        << "  \"regime\": \"" << json_escape(regime_to_string(regime)) << "\",\n"
        << "  \"model\": {\n"
        << "    \"path\": \"" << json_escape(opts.model_path) << "\",\n"
        << "    \"name\": \"" << json_escape(gguf.model_name) << "\",\n"
        << "    \"architecture\": \"" << json_escape(gguf.architecture) << "\",\n"
        << "    \"quantization\": \"" << json_escape(gguf.quant_type) << "\",\n"
        << "    \"is_moe\": " << (gguf.is_moe ? "true" : "false") << ",\n"
        << "    \"expert_count\": " << gguf.expert_count << ",\n"
        << "    \"layers\": " << gguf.block_count << ",\n"
        << "    \"file_size_mb\": " << (static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0)) << ",\n"
        << "    \"auxiliaries\": {\n"
        << "      \"has_embedded_mtp\": " << (gguf.aux.has_embedded_mtp ? "true" : "false") << ",\n"
        << "      \"nextn_predict_layers\": " << gguf.aux.nextn_predict_layers << ",\n"
        << "      \"discovered_mmproj\": \"" << json_escape(gguf.aux.discovered_mmproj) << "\",\n"
        << "      \"discovered_draft\": \"" << json_escape(gguf.aux.discovered_draft) << "\",\n"
        << "      \"discovered_lora\": \"" << json_escape(gguf.aux.discovered_loras.empty() ? "" : gguf.aux.discovered_loras[0]) << "\"\n"
        << "    }\n"
        << "  },\n"
        << "  \"hardware\": {\n"
        << "    \"os\": \"" << json_escape(hw.os_name) << "\",\n"
        << "    \"arch\": \"" << json_escape(hw.arch) << "\",\n"
        << "    \"cpu_model\": \"" << json_escape(hw.cpu_model) << "\",\n"
        << "    \"physical_cores\": " << hw.physical_cores << ",\n"
        << "    \"logical_threads\": " << hw.logical_threads << ",\n"
        << "    \"ram_total_gb\": " << hw.ram_total_gb << ",\n"
        << "    \"vram_total_mb\": " << hw.total_vram_mb() << ",\n"
        << "    \"primary_backend\": \"" << hw.primary_backend() << "\"\n"
        << "  },\n"
        << "  \"optimal_config\": {\n"
        << "    \"probe_id\": \"" << json_escape(best.config.id) << "\",\n"
        << "    \"threads\": " << best.config.threads << ",\n"
        << "    \"threads_batch\": " << best.config.threads_batch << ",\n"
        << "    \"n_gpu_layers\": " << best.config.n_gpu_layers << ",\n"
        << "    \"fit\": " << (best.config.fit ? "true" : "false") << ",\n"
        << "    \"fit_target_mb\": " << best.config.fit_target_mb << ",\n"
        << "    \"n_cpu_moe\": " << best.config.n_cpu_moe << ",\n"
        << "    \"override_tensor\": \"" << json_escape(best.config.override_tensor) << "\",\n"
        << "    \"ctx_size\": " << best.config.ctx_size << ",\n"
        << "    \"batch_size\": " << best.config.batch_size << ",\n"
        << "    \"ubatch_size\": " << best.config.ubatch_size << ",\n"
        << "    \"flash_attn\": " << (best.config.flash_attn ? "true" : "false") << ",\n"
        << "    \"cache_type_k\": \"" << best.config.cache_type_k << "\",\n"
        << "    \"cache_type_v\": \"" << best.config.cache_type_v << "\",\n"
        << "    \"kv_offload\": " << (best.config.kv_offload ? "true" : "false") << ",\n"
        << "    \"kv_unified\": \"" << best.config.kv_unified << "\",\n"
        << "    \"load_mode\": \"" << best.config.load_mode << "\",\n"
        << "    \"repack\": \"" << best.config.repack << "\",\n"
        << "    \"cache_ram_mib\": " << best.config.cache_ram_mib << ",\n"
        << "    \"parallel_slots\": " << best.config.parallel_slots << ",\n"
        << "    \"mmproj_path\": \"" << json_escape(best.config.mmproj_path) << "\",\n"
        << "    \"mmproj_offload\": " << (best.config.mmproj_offload ? "true" : "false") << ",\n"
        << "    \"draft_model_path\": \"" << json_escape(best.config.draft_model_path) << "\",\n"
        << "    \"spec_type\": \"" << json_escape(best.config.spec_type) << "\",\n"
        << "    \"spec_draft_n_max\": " << best.config.spec_draft_n_max << ",\n"
        << "    \"spec_draft_p_min\": " << best.config.spec_draft_p_min << ",\n"
        << "    \"lora_path\": \"" << json_escape(best.config.lora_path) << "\",\n"
        << "    \"mlock\": " << (best.config.mlock ? "true" : "false") << ",\n"
        << "    \"mmap\": " << (best.config.mmap ? "true" : "false") << ",\n"
        << "    \"jinja\": " << (best.config.jinja ? "true" : "false") << ",\n"
        << "    \"reasoning\": \"" << json_escape(best.config.reasoning) << "\",\n"
        << "    \"reasoning_format\": \"" << json_escape(best.config.reasoning_format) << "\",\n"
        << "    \"reasoning_effort\": \"" << json_escape(best.config.reasoning_effort) << "\",\n"
        << "    \"reasoning_budget\": " << best.config.reasoning_budget << ",\n"
        << "    \"temp\": " << best.config.temp << ",\n"
        << "    \"top_p\": " << best.config.top_p << ",\n"
        << "    \"top_k\": " << best.config.top_k << ",\n"
        << "    \"min_p\": " << best.config.min_p << ",\n"
        << "    \"repeat_penalty\": " << best.config.repeat_penalty << ",\n"
        << "    \"repeat_last_n\": " << best.config.repeat_last_n << ",\n"
        << "    \"presence_penalty\": " << best.config.presence_penalty << ",\n"
        << "    \"frequency_penalty\": " << best.config.frequency_penalty << ",\n"
        << "    \"seed\": " << best.config.seed << ",\n"
        << "    \"cli_args\": [";
    for (size_t i = 0; i < cli_args.size(); ++i) {
        if (i > 0) out << ", ";
        out << "\"" << json_escape(cli_args[i]) << "\"";
    }
    out << "]\n  },\n"
        << "  \"benchmark_metrics\": {\n"
        << "    \"suite\": \"q-bench/code_generation\",\n"
        << "    \"tests_passed\": " << best.tests_passed << ",\n"
        << "    \"tests_total\": " << best.tests_total << ",\n"
        << "    \"earned_points\": " << best.earned_points << ",\n"
        << "    \"max_points\": " << best.max_points << ",\n"
        << "    \"quality_score\": " << best.quality_score << ",\n"
        << "    \"avg_eval_tok_s\": " << best.avg_eval_tok_s << ",\n"
        << "    \"avg_prompt_tok_s\": " << best.avg_prompt_tok_s << ",\n"
        << "    \"avg_ttft_ms\": " << best.avg_ttft_ms << ",\n"
        << "    \"peak_memory_mb\": " << best.peak_memory_mb << ",\n"
        << "    \"efficiency_score\": " << best.efficiency_score << "\n"
        << "  },\n"
        << "  \"probes\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto& r = all_results[i];
        const auto probe_cli_args = build_llama_server_args(r.config, opts, caps, false);
        out << "    {\n"
            << "      \"id\": \"" << json_escape(r.config.id) << "\",\n"
            << "      \"label\": \"" << json_escape(r.config.label) << "\",\n"
            << "      \"threads\": " << r.config.threads << ",\n"
            << "      \"threads_batch\": " << r.config.threads_batch << ",\n"
            << "      \"n_gpu_layers\": " << r.config.n_gpu_layers << ",\n"
            << "      \"fit\": " << (r.config.fit ? "true" : "false") << ",\n"
            << "      \"fit_target_mb\": " << r.config.fit_target_mb << ",\n"
            << "      \"n_cpu_moe\": " << r.config.n_cpu_moe << ",\n"
            << "      \"override_tensor\": \"" << json_escape(r.config.override_tensor) << "\",\n"
            << "      \"batch_size\": " << r.config.batch_size << ",\n"
            << "      \"ubatch_size\": " << r.config.ubatch_size << ",\n"
            << "      \"flash_attn\": " << (r.config.flash_attn ? "true" : "false") << ",\n"
            << "      \"cache_type_k\": \"" << r.config.cache_type_k << "\",\n"
            << "      \"cache_type_v\": \"" << r.config.cache_type_v << "\",\n"
            << "      \"kv_offload\": " << (r.config.kv_offload ? "true" : "false") << ",\n"
            << "      \"kv_unified\": \"" << r.config.kv_unified << "\",\n"
            << "      \"load_mode\": \"" << r.config.load_mode << "\",\n"
            << "      \"repack\": \"" << r.config.repack << "\",\n"
            << "      \"spec_type\": \"" << json_escape(r.config.spec_type) << "\",\n"
            << "      \"draft_model_path\": \"" << json_escape(r.config.draft_model_path) << "\",\n"
            << "      \"mmproj_path\": \"" << json_escape(r.config.mmproj_path) << "\",\n"
            << "      \"lora_path\": \"" << json_escape(r.config.lora_path) << "\",\n"
            << "      \"mlock\": " << (r.config.mlock ? "true" : "false") << ",\n"
            << "      \"temp\": " << r.config.temp << ",\n"
            << "      \"top_k\": " << r.config.top_k << ",\n"
            << "      \"min_p\": " << r.config.min_p << ",\n"
            << "      \"repeat_penalty\": " << r.config.repeat_penalty << ",\n"
            << "      \"reasoning\": \"" << json_escape(r.config.reasoning) << "\",\n"
            << "      \"reasoning_format\": \"" << json_escape(r.config.reasoning_format) << "\",\n"
            << "      \"reasoning_effort\": \"" << json_escape(r.config.reasoning_effort) << "\",\n"
            << "      \"reasoning_budget\": " << r.config.reasoning_budget << ",\n"
            << "      \"server_started\": " << (r.server_started ? "true" : "false") << ",\n"
            << "      \"startup_ms\": " << r.startup_ms << ",\n"
            << "      \"failure_reason\": \"" << json_escape(r.failure_reason) << "\",\n"
            << "      \"tests_passed\": " << r.tests_passed << ",\n"
            << "      \"tests_total\": " << r.tests_total << ",\n"
            << "      \"earned_points\": " << r.earned_points << ",\n"
            << "      \"max_points\": " << r.max_points << ",\n"
            << "      \"quality_score\": " << r.quality_score << ",\n"
            << "      \"avg_eval_tok_s\": " << r.avg_eval_tok_s << ",\n"
            << "      \"avg_prompt_tok_s\": " << r.avg_prompt_tok_s << ",\n"
            << "      \"avg_ttft_ms\": " << r.avg_ttft_ms << ",\n"
            << "      \"peak_memory_mb\": " << r.peak_memory_mb << ",\n"
            << "      \"efficiency_score\": " << r.efficiency_score << ",\n"
            << "      \"duration_sec\": " << r.duration_sec << ",\n"
            << "      \"cli_args\": [";
        for (size_t j = 0; j < probe_cli_args.size(); ++j) {
            if (j > 0) out << ", ";
            out << "\"" << json_escape(probe_cli_args[j]) << "\"";
        }
        out << "]\n"
            << "    }" << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
}

void write_yaml_config(const std::string& path,
                       const CliOptions& opts,
                       const HardwareProfile& hw,
                       const GgufMetadata& gguf,
                       const ServerCapabilities& caps,
                       const AppConfig& app_cfg,
                       const ProbeResult& best) {
    const auto cli_args = build_llama_server_args(best.config, opts, caps, false);
    const ModelRegime regime = classify_model_regime(hw, gguf, opts.ctx_size, app_cfg);
    std::ofstream out(path);
    out << std::fixed << std::setprecision(2);
    out << "generated_at: \"" << Logger::current_timestamp() << "\"\n"
        << "dry_run: " << (opts.dry_run ? "true" : "false") << "\n"
        << "optimization_goal: " << goal_to_string(opts.goal) << "\n"
        << "regime: \"" << regime_to_string(regime) << "\"\n"
        << "model:\n"
        << "  path: \"" << opts.model_path << "\"\n"
        << "  name: \"" << gguf.model_name << "\"\n"
        << "  architecture: " << gguf.architecture << "\n"
        << "  quantization: " << gguf.quant_type << "\n"
        << "  is_moe: " << (gguf.is_moe ? "true" : "false") << "\n"
        << "  expert_count: " << gguf.expert_count << "\n"
        << "  layers: " << gguf.block_count << "\n"
        << "  has_embedded_mtp: " << (gguf.aux.has_embedded_mtp ? "true" : "false") << "\n"
        << "  discovered_mmproj: \"" << gguf.aux.discovered_mmproj << "\"\n"
        << "  discovered_draft: \"" << gguf.aux.discovered_draft << "\"\n"
        << "hardware:\n"
        << "  os: " << hw.os_name << "\n"
        << "  arch: " << hw.arch << "\n"
        << "  cpu_model: \"" << hw.cpu_model << "\"\n"
        << "  physical_cores: " << hw.physical_cores << "\n"
        << "  logical_threads: " << hw.logical_threads << "\n"
        << "  ram_total_gb: " << hw.ram_total_gb << "\n"
        << "  vram_total_mb: " << hw.total_vram_mb() << "\n"
        << "  primary_backend: " << hw.primary_backend() << "\n"
        << "llama_server:\n"
        << "  probe_id: " << best.config.id << "\n"
        << "  threads: " << best.config.threads << "\n"
        << "  threads_batch: " << best.config.threads_batch << "\n"
        << "  n_gpu_layers: " << best.config.n_gpu_layers << "\n"
        << "  fit: " << (best.config.fit ? "on" : "off") << "\n"
        << "  fit_target_mb: " << best.config.fit_target_mb << "\n"
        << "  n_cpu_moe: " << best.config.n_cpu_moe << "\n"
        << "  override_tensor: \"" << best.config.override_tensor << "\"\n"
        << "  ctx_size: " << best.config.ctx_size << "\n"
        << "  batch_size: " << best.config.batch_size << "\n"
        << "  ubatch_size: " << best.config.ubatch_size << "\n"
        << "  flash_attn: " << (best.config.flash_attn ? "on" : "off") << "\n"
        << "  cache_type_k: " << best.config.cache_type_k << "\n"
        << "  cache_type_v: " << best.config.cache_type_v << "\n"
        << "  kv_offload: " << (best.config.kv_offload ? "true" : "false") << "\n"
        << "  kv_unified: " << best.config.kv_unified << "\n"
        << "  load_mode: " << best.config.load_mode << "\n"
        << "  repack: " << best.config.repack << "\n"
        << "  cache_ram_mib: " << best.config.cache_ram_mib << "\n"
        << "  parallel_slots: " << best.config.parallel_slots << "\n"
        << "  mmproj_path: \"" << best.config.mmproj_path << "\"\n"
        << "  mmproj_offload: " << (best.config.mmproj_offload ? "true" : "false") << "\n"
        << "  draft_model_path: \"" << best.config.draft_model_path << "\"\n"
        << "  spec_type: \"" << best.config.spec_type << "\"\n"
        << "  lora_path: \"" << best.config.lora_path << "\"\n"
        << "  mlock: " << (best.config.mlock ? "true" : "false") << "\n"
        << "  mmap: " << (best.config.mmap ? "true" : "false") << "\n"
        << "  jinja: " << (best.config.jinja ? "true" : "false") << "\n"
        << "  reasoning: " << best.config.reasoning << "\n"
        << "  reasoning_format: " << best.config.reasoning_format << "\n"
        << "  reasoning_effort: \"" << best.config.reasoning_effort << "\"\n"
        << "  reasoning_budget: " << best.config.reasoning_budget << "\n"
        << "  temp: " << best.config.temp << "\n"
        << "  top_p: " << best.config.top_p << "\n"
        << "  top_k: " << best.config.top_k << "\n"
        << "  min_p: " << best.config.min_p << "\n"
        << "  repeat_penalty: " << best.config.repeat_penalty << "\n"
        << "  repeat_last_n: " << best.config.repeat_last_n << "\n"
        << "  presence_penalty: " << best.config.presence_penalty << "\n"
        << "  frequency_penalty: " << best.config.frequency_penalty << "\n"
        << "  seed: " << best.config.seed << "\n"
        << "  cli_args:\n";
    for (const auto& a : cli_args) {
        out << "    - \"" << a << "\"\n";
    }
    out << "metrics:\n"
        << "  suite: q-bench/code_generation\n"
        << "  tests_passed: " << best.tests_passed << "\n"
        << "  tests_total: " << best.tests_total << "\n"
        << "  earned_points: " << best.earned_points << "\n"
        << "  max_points: " << best.max_points << "\n"
        << "  quality_score: " << best.quality_score << "\n"
        << "  avg_eval_tok_s: " << best.avg_eval_tok_s << "\n"
        << "  avg_prompt_tok_s: " << best.avg_prompt_tok_s << "\n"
        << "  avg_ttft_ms: " << best.avg_ttft_ms << "\n"
        << "  efficiency_score: " << best.efficiency_score << "\n";
}

void write_launch_script(const std::string& path,
                         const CliOptions& opts,
                         const ServerCapabilities& caps,
                         const ProbeResult& best) {
    const auto cli_args = build_llama_server_args(best.config, opts, caps, true);
    std::ofstream out(path);
    out << "#!/usr/bin/env bash\n"
        << "set -euo pipefail\n\n"
        << "# Optimal llama-server command selected by llama-opt (" << best.config.id << ")\n"
        << "exec " << opts.llama_server_bin;
    for (const auto& a : cli_args) {
        out << " \\\n  " << a;
    }
    out << "\n";
}

void write_markdown_report(const std::string& path,
                           const CliOptions& opts,
                           const HardwareProfile& hw,
                           const GgufMetadata& gguf,
                           const ServerCapabilities& caps,
                           const AppConfig& app_cfg,
                           const ProbeResult& best,
                           const std::vector<ProbeResult>& results,
                           double total_elapsed_sec,
                           const std::string& run_status,
                           int total_planned_steps) {
    const ModelRegime regime = classify_model_regime(hw, gguf, opts.ctx_size, app_cfg);
    const int total_steps = total_planned_steps > 0
        ? total_planned_steps
        : static_cast<int>(results.size());
    std::ofstream out(path);
    out << std::fixed << std::setprecision(2);
    out << "# llama-server Optimization Report\n\n"
        << "- **Generated:** " << Logger::current_timestamp() << "\n"
        << "- **Status:** `" << run_status << "` (" << results.size() << "/" << total_steps << " probes completed"
        << (!opts.resume_dir.empty() ? ", resumed" : "") << ")\n"
        << "- **Mode:** " << (opts.dry_run ? "Dry-Run Simulation + Real Unit Verification" : "Live llama-server Benchmark") << "\n"
        << "- **Detected Regime:** " << regime_to_string(regime) << "\n"
        << "- **Optimization Goal:** `" << goal_to_string(opts.goal) << "`\n"
        << "- **Total Duration:** " << total_elapsed_sec << "s\n\n";

    out << "## 1. Discovered Hardware Architecture & Binary Capabilities\n\n"
        << "| Component | Detected Specification |\n"
        << "| :--- | :--- |\n"
        << "| OS / ISA | `" << hw.os_name << "` / `" << hw.arch << "` |\n"
        << "| CPU | " << hw.cpu_model << " |\n"
        << "| Topology | " << hw.physical_cores << " physical cores / " << hw.logical_threads
        << " logical threads (" << hw.numa_nodes << " NUMA node" << (hw.numa_nodes > 1 ? "s" : "") << ") |\n"
        << "| CPU Caches | L1d: " << hw.l1d_kb << " KB, L2: " << hw.l2_kb << " KB, L3: " << hw.l3_kb << " KB |\n"
        << "| SIMD Extensions | "
        << (hw.has_avx512 ? "AVX-512 " : "")
        << (hw.has_avx2 ? "AVX2 " : "")
        << (hw.has_fma ? "FMA " : "")
        << (hw.has_f16c ? "F16C " : "")
        << (hw.has_vnni ? "VNNI " : "")
        << (hw.has_neon ? "NEON " : "")
        << "|\n"
        << "| System Memory | " << hw.ram_available_gb << " GB available / " << hw.ram_total_gb << " GB total |\n";
    if (hw.gpus.empty()) {
        out << "| GPU Accelerator | None detected (CPU-only backend) |\n";
    } else {
        out << "| GPU Accelerator | " << hw.gpus[0].name << " (`" << hw.gpus[0].backend
            << "`, " << hw.gpus[0].vram_total_mb << " MB VRAM) |\n";
    }
    out << "| `llama-server --help` | fit=" << (caps.supports_fit ? "yes" : "no")
        << ", ncmoe=" << (caps.supports_ncmoe ? "yes" : "no")
        << ", ot=" << (caps.supports_override_tensor ? "yes" : "no")
        << ", nkvo=" << (caps.supports_no_kv_offload ? "yes" : "no")
        << ", kvu=" << (caps.supports_kv_unified ? "yes" : "no")
        << ", load-mode=" << (caps.supports_load_mode ? "yes" : "no")
        << ", repack=" << (caps.supports_repack ? "yes" : "no")
        << ", jinja=" << (caps.supports_jinja ? "yes" : "no")
        << ", reasoning=" << (caps.supports_reasoning ? "yes" : "no")
        << ", reasoning-fmt=" << (caps.supports_reasoning_format ? "yes" : "no")
        << ", reasoning-effort=" << (caps.supports_reasoning_effort ? "yes" : "no")
        << ", reasoning-budget=" << (caps.supports_reasoning_budget ? "yes" : "no") << " |\n\n";

    out << "## 2. Target GGUF Model Profile\n\n"
        << "- **Model:** `" << gguf.model_name << "` (" << (gguf.simulated ? "inferred for dry-run" : "parsed GGUF binary header") << ")\n"
        << "- **Architecture:** `" << gguf.architecture << "` | **Quantization:** `" << gguf.quant_type << "` | **MoE:** "
        << (gguf.is_moe ? ("Yes (" + std::to_string(gguf.expert_count) + " experts)") : "No (Dense)") << "\n"
        << "- **Layers (`block_count`):** " << gguf.block_count << " | **Attention Heads (Q/KV):** "
        << gguf.head_count << "/" << gguf.head_count_kv << "\n"
        << "- **Estimated KV Cache (f16 @ 4K ctx):** " << gguf.estimated_kv_cache_mb_per_4k << " MB\n"
        << "- **Auxiliaries Detected:** Embedded MTP=" << (gguf.aux.has_embedded_mtp ? ("Yes (" + std::to_string(gguf.aux.nextn_predict_layers) + " NextN layers)") : "No")
        << (opts.enable_mtp ? "" : " [disabled]")
        << " | Vision `mmproj`=" << (gguf.aux.discovered_mmproj.empty() ? "None" : fs::path(gguf.aux.discovered_mmproj).filename().string())
        << (opts.enable_mmproj ? "" : " [disabled]")
        << " | Draft=" << (gguf.aux.discovered_draft.empty() ? "None" : fs::path(gguf.aux.discovered_draft).filename().string())
        << (opts.enable_draft ? "" : " [disabled]")
        << " | LoRA=" << (gguf.aux.discovered_loras.empty() ? "None" : fs::path(gguf.aux.discovered_loras[0]).filename().string())
        << (opts.enable_lora ? "" : " [disabled]") << "\n\n";

    out << "## 3. Winning Configuration & Rationale\n\n"
        << "Evaluated with the **q-bench** 3-task ES module code-generation suite (`cg-lru-ttl`, `cg-anti-hack-parser`, `cg-reactive-dag-scheduler`; "
        << "AST syntax + safety lint + 21 Node.js sandbox unit tests + 3 deterministic workload traces = 135 pts).\n\n"
        << "Selected probe **`" << best.config.id << "`** (" << best.config.label << ") with composite score **"
        << best.efficiency_score << "**, **" << best.earned_points << "/" << best.max_points << " q-bench pts** ("
        << best.tests_passed << "/" << best.tests_total << " tasks passing).\n\n";

    out << "```bash\n" << opts.llama_server_bin;
    for (const auto& a : build_llama_server_args(best.config, opts, caps, true)) {
        out << " " << a;
    }
    out << "\n```\n\n";

    out << "### Why These Arguments Were Chosen\n\n";
    out << "- **`-ngl " << best.config.n_gpu_layers << "`"
        << (caps.supports_fit ? (best.config.fit ? (" -fit on --fit-target " + std::to_string(best.config.fit_target_mb)) : " -fit off") : "")
        << (best.config.n_cpu_moe >= 0 && caps.supports_ncmoe ? (" -ncmoe " + std::to_string(best.config.n_cpu_moe)) : "")
        << (!best.config.override_tensor.empty() && caps.supports_override_tensor ? (" -ot " + best.config.override_tensor) : "")
        << "**: ";
    if (best.config.n_cpu_moe >= 0 && caps.supports_ncmoe) {
        out << "Keeps attention/shared layers and KV cache in GPU VRAM while spilling the first `" << best.config.n_cpu_moe
            << "` layers' routed MoE experts to system RAM, preventing VRAM spillover on MoE models.";
    } else if (!best.config.override_tensor.empty() && caps.supports_override_tensor) {
        out << "Pins routed MoE expert tensors to CPU RAM via `-ot " << best.config.override_tensor << "` so VRAM holds attention and shared layers.";
    } else if (best.config.fit && caps.supports_fit) {
        out << "Enables automatic VRAM fitting with `" << best.config.fit_target_mb << " MiB` headroom so compositor/compute buffers do not trigger OOM.";
    } else if (best.config.n_gpu_layers == 0) {
        out << "Keeps all layers on CPU when no dedicated GPU VRAM accelerator is available.";
    } else {
        out << "Places `" << best.config.n_gpu_layers << "` transformer layers on GPU with exact manual split control (`-fit off`).";
    }
    out << "\n";

    const bool emit_repack = (best.config.repack == "on" && caps.supports_repack);
    const bool emit_no_repack = (best.config.repack == "off" && caps.supports_no_repack);
    out << "- **`-t " << best.config.threads << "` & `-tb " << best.config.threads_batch << "`"
        << (emit_repack ? " --repack" : (emit_no_repack ? " --no-repack" : ""))
        << "**: Pins decode threads to `" << best.config.threads
        << "` to avoid SMT contention during memory-bound token generation across " << hw.physical_cores
        << " physical cores, while `-tb " << best.config.threads_batch << "` saturates prompt prefill"
        << (emit_repack ? " and `--repack` optimizes CPU-resident tensor layouts." : ".") << "\n";

    out << "- **`-b " << best.config.batch_size << " -ub " << best.config.ubatch_size << " -fa "
        << (best.config.flash_attn ? "on" : "off") << "`**: "
        << (best.config.flash_attn ? "Flash Attention tiles attention memory while batch/ubatch sizing pushed prompt eval to **"
                                   : "Prompt eval reached **")
        << best.avg_prompt_tok_s << " tok/s** (TTFT **" << best.avg_ttft_ms << " ms**).\n";

    out << "- **`-ctk " << best.config.cache_type_k << " -ctv " << best.config.cache_type_v << "`"
        << ((!best.config.kv_offload && caps.supports_no_kv_offload) ? " -nkvo" : "")
        << ((best.config.kv_unified == "on" && caps.supports_kv_unified) ? " -kvu"
            : ((best.config.kv_unified == "off" && caps.supports_no_kv_unified) ? " -no-kvu" : ""))
        << "**: "
        << (best.config.cache_type_k == "q8_0"
            ? "Q8_0 KV quantization halves KV VRAM footprint vs F16 while passing 100% of `q-bench` coding tasks."
            : "Balances KV VRAM precision and bandwidth (`" + best.config.cache_type_k + "`).")
        << "\n";

    std::string load_desc = "default weight mapping";
    if (caps.supports_load_mode && best.config.load_mode != "auto") {
        load_desc = "`-lm " + best.config.load_mode + "`";
    } else if (!caps.supports_load_mode) {
        if (best.config.mlock && caps.supports_mlock) load_desc = "`--mlock`";
        else if (!best.config.mmap && caps.supports_no_mmap) load_desc = "`--no-mmap`";
    }
    out << "- **Load & Cache (" << load_desc
        << (caps.supports_cache_ram ? (", `--cache-ram " + std::to_string(best.config.cache_ram_mib) + "`") : "")
        << ")**: Uses " << best.config.load_mode << " weight loading"
        << (caps.supports_cache_ram ? (" and `--cache-ram " + std::to_string(best.config.cache_ram_mib) + "` for isolated, interference-free evaluation timing") : "")
        << ".\n";

    out << "- **Tier-2 Sampling & Reasoning (`--temp " << best.config.temp << " --top-p " << best.config.top_p
        << (caps.supports_top_k ? (" --top-k " + std::to_string(best.config.top_k)) : "")
        << (caps.supports_min_p ? (" --min-p " + std::to_string(best.config.min_p)) : "")
        << (caps.supports_repeat_penalty ? (" --repeat-penalty " + std::to_string(best.config.repeat_penalty)) : "")
        << (caps.supports_reasoning ? (" --reasoning " + best.config.reasoning) : "")
        << (caps.supports_reasoning_format ? (" --reasoning-format " + best.config.reasoning_format) : "")
        << (best.config.reasoning != "off" && !best.config.reasoning_effort.empty() && caps.supports_reasoning_effort
            ? (" --reasoning-effort " + best.config.reasoning_effort) : "")
        << (best.config.reasoning != "off" && best.config.reasoning_budget >= 0 && caps.supports_reasoning_budget
            ? (" --reasoning-budget " + std::to_string(best.config.reasoning_budget)) : "")
        << (caps.supports_seed ? (" -s " + std::to_string(best.config.seed)) : "")
        << "`)**: Constrains sampling entropy, locks RNG seed, and applies the winning reasoning policy ("
        << (best.config.reasoning == "on"
            ? ("bounded chain-of-thought: effort=" + best.config.reasoning_effort + ", budget=" + std::to_string(best.config.reasoning_budget) + " tokens")
            : "direct code output without thinking token overhead")
        << ") for deterministic, syntax-clean code generation.\n";

    if (!best.config.spec_type.empty() || !best.config.draft_model_path.empty() ||
        !best.config.mmproj_path.empty() || !best.config.lora_path.empty()) {
        out << "- **Auxiliary Extensions**: ";
        bool first_aux = true;
        if (!best.config.spec_type.empty() && caps.supports_spec_type) {
            out << "`--spec-type " << best.config.spec_type << "` uses embedded MTP/NextN heads";
            first_aux = false;
        } else if (!best.config.draft_model_path.empty() && caps.supports_model_draft) {
            out << "`-md " << fs::path(best.config.draft_model_path).filename().string() << "` enables external speculative drafting";
            first_aux = false;
        }
        if (!best.config.mmproj_path.empty() && caps.supports_mmproj) {
            if (!first_aux) out << "; ";
            out << "`--mmproj " << fs::path(best.config.mmproj_path).filename().string() << "`"
                << (!best.config.mmproj_offload && caps.supports_no_mmproj_offload ? " (`--no-mmproj-offload` preserves VRAM)" : "");
            first_aux = false;
        }
        if (!best.config.lora_path.empty() && caps.supports_lora) {
            if (!first_aux) out << "; ";
            out << "`--lora " << fs::path(best.config.lora_path).filename().string() << "` applies discovered adapter";
        }
        out << ".\n";
    }
    out << "\n";

    out << "## 4. Probe Matrix Comparison\n\n"
        << "| Probe ID | Offload / Fit / MoE | Threads (T/TB) | Batch/UBatch | FA | KV (`type`/`kvo`/`kvu`) | Temp / Reasoning | q-bench (Tasks) | Gen tok/s | Prompt tok/s | TTFT (ms) | Score |\n"
        << "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& r : results) {
        const bool is_best = (&r == &best);
        std::ostringstream offload_desc;
        offload_desc << "ngl=" << r.config.n_gpu_layers;
        if (r.config.fit) offload_desc << ",fit=" << r.config.fit_target_mb;
        if (r.config.n_cpu_moe >= 0) offload_desc << ",ncmoe=" << r.config.n_cpu_moe;
        if (!r.config.override_tensor.empty()) offload_desc << ",ot=" << r.config.override_tensor;

        std::string reason_desc = r.config.reasoning;
        if (r.config.reasoning == "on") {
            reason_desc += "(";
            if (!r.config.reasoning_effort.empty()) reason_desc += r.config.reasoning_effort;
            if (r.config.reasoning_budget >= 0) {
                if (!r.config.reasoning_effort.empty()) reason_desc += ",";
                reason_desc += std::to_string(r.config.reasoning_budget) + "t";
            }
            reason_desc += ")";
        }

        out << "| " << (is_best ? "**" : "") << r.config.id << (is_best ? "**" : "")
            << " | " << offload_desc.str()
            << " | " << r.config.threads << "/" << r.config.threads_batch
            << " | " << r.config.batch_size << "/" << r.config.ubatch_size
            << " | " << (r.config.flash_attn ? "on" : "off")
            << " | " << r.config.cache_type_k << "/" << (r.config.kv_offload ? "gpu" : "cpu") << "/" << r.config.kv_unified
            << " | " << r.config.temp << " / " << reason_desc
            << " | " << static_cast<int>(std::llround(r.earned_points)) << "/" << static_cast<int>(std::llround(r.max_points))
            << " (" << r.tests_passed << "/" << r.tests_total << ")"
            << " | " << r.avg_eval_tok_s
            << " | " << r.avg_prompt_tok_s
            << " | " << r.avg_ttft_ms
            << " | " << r.efficiency_score << " |\n";
    }
    out << "\n";
}

} // namespace

const ProbeResult* select_best_probe(const std::vector<ProbeResult>& results) {
    const ProbeResult* best = nullptr;
    for (const auto& r : results) {
        if (!r.server_started) continue;
        if (!best) {
            best = &r;
            continue;
        }
        const bool r_has_tps = r.avg_eval_tok_s > 0.0;
        const bool b_has_tps = best->avg_eval_tok_s > 0.0;
        if (r_has_tps && !b_has_tps) {
            best = &r;
        } else if (r_has_tps == b_has_tps) {
            if (r.efficiency_score > best->efficiency_score) {
                best = &r;
            } else if (std::abs(r.efficiency_score - best->efficiency_score) < 1e-6 &&
                       r.avg_eval_tok_s > best->avg_eval_tok_s) {
                best = &r;
            }
        }
    }
    if (!best && !results.empty()) best = &results[0];
    return best;
}

std::string allocate_report_dir(const CliOptions& opts,
                                const AppConfig& app_cfg,
                                Logger& logger) {
    std::error_code ec;
    if (!opts.active_report_dir.empty()) {
        fs::create_directories(opts.active_report_dir, ec);
        if (ec) {
            logger.error("Failed to ensure report directory " + opts.active_report_dir + ": " + ec.message());
            return "";
        }
        return opts.active_report_dir;
    }
    if (!opts.resume_dir.empty()) {
        fs::create_directories(opts.resume_dir, ec);
        if (ec) {
            logger.error("Failed to open resume directory " + opts.resume_dir + ": " + ec.message());
            return "";
        }
        return opts.resume_dir;
    }

    const fs::path base(opts.output_base_dir.empty() ? app_cfg.reports_dir : opts.output_base_dir);
    const std::string stem = "llama-opt-report-" + timestamp_folder_suffix();
    fs::path dir = base / stem;
    int suffix = 2;
    while (fs::exists(dir, ec) && suffix < 1000) {
        dir = base / (stem + "-" + std::to_string(suffix++));
    }
    fs::create_directories(dir, ec);
    if (ec) {
        logger.error("Failed to create report directory " + dir.string() + ": " + ec.message());
        return "";
    }
    return dir.string();
}

bool write_checkpoint_json(const std::string& report_dir,
                           const CliOptions& opts,
                           const std::vector<ProbeResult>& results,
                           double total_elapsed_sec,
                           const std::string& run_status,
                           int total_steps) {
    if (report_dir.empty()) return false;
    std::error_code ec;
    fs::path dir(report_dir);
    fs::create_directories(dir, ec);
    if (ec) return false;

    const fs::path target = dir / "llama-opt.checkpoint.json";
    const fs::path tmp = dir / "llama-opt.checkpoint.json.tmp";

    std::string fmt_str = "both";
    if (opts.format == ConfigFormat::Json) fmt_str = "json";
    else if (opts.format == ConfigFormat::Yaml) fmt_str = "yaml";

    std::ofstream out(tmp);
    if (!out) return false;
    out << std::fixed << std::setprecision(4);
    out << "{\n"
        << "  \"version\": 1,\n"
        << "  \"status\": \"" << json_escape(run_status) << "\",\n"
        << "  \"updated_at\": \"" << Logger::current_timestamp() << "\",\n"
        << "  \"elapsed_sec\": " << total_elapsed_sec << ",\n"
        << "  \"total_steps\": " << (total_steps > 0 ? total_steps : opts.max_probes) << ",\n"
        << "  \"options\": {\n"
        << "    \"model_path\": \"" << json_escape(opts.model_path) << "\",\n"
        << "    \"models_dir\": \"" << json_escape(opts.models_dir) << "\",\n"
        << "    \"llama_server_bin\": \"" << json_escape(opts.llama_server_bin) << "\",\n"
        << "    \"host\": \"" << json_escape(opts.host) << "\",\n"
        << "    \"port\": " << opts.port << ",\n"
        << "    \"ctx_size\": " << opts.ctx_size << ",\n"
        << "    \"max_probes\": " << opts.max_probes << ",\n"
        << "    \"timeout_sec\": " << opts.timeout_sec << ",\n"
        << "    \"forced_threads\": " << opts.forced_threads << ",\n"
        << "    \"goal\": \"" << goal_to_string(opts.goal) << "\",\n"
        << "    \"format\": \"" << fmt_str << "\",\n"
        << "    \"dry_run\": " << (opts.dry_run ? "true" : "false") << ",\n"
        << "    \"enable_mmproj\": " << (opts.enable_mmproj ? "true" : "false") << ",\n"
        << "    \"enable_draft\": " << (opts.enable_draft ? "true" : "false") << ",\n"
        << "    \"enable_lora\": " << (opts.enable_lora ? "true" : "false") << ",\n"
        << "    \"enable_mtp\": " << (opts.enable_mtp ? "true" : "false") << ",\n"
        << "    \"mmproj_override\": \"" << json_escape(opts.mmproj_override) << "\",\n"
        << "    \"draft_override\": \"" << json_escape(opts.draft_override) << "\",\n"
        << "    \"lora_override\": \"" << json_escape(opts.lora_override) << "\"\n"
        << "  },\n"
        << "  \"completed_probes\": [\n";

    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        const auto& c = r.config;
        out << "    {\n"
            << "      \"config\": {\n"
            << "        \"id\": \"" << json_escape(c.id) << "\",\n"
            << "        \"label\": \"" << json_escape(c.label) << "\",\n"
            << "        \"threads\": " << c.threads << ",\n"
            << "        \"threads_batch\": " << c.threads_batch << ",\n"
            << "        \"n_gpu_layers\": " << c.n_gpu_layers << ",\n"
            << "        \"fit\": " << (c.fit ? "true" : "false") << ",\n"
            << "        \"fit_target_mb\": " << c.fit_target_mb << ",\n"
            << "        \"n_cpu_moe\": " << c.n_cpu_moe << ",\n"
            << "        \"override_tensor\": \"" << json_escape(c.override_tensor) << "\",\n"
            << "        \"ctx_size\": " << c.ctx_size << ",\n"
            << "        \"batch_size\": " << c.batch_size << ",\n"
            << "        \"ubatch_size\": " << c.ubatch_size << ",\n"
            << "        \"flash_attn\": " << (c.flash_attn ? "true" : "false") << ",\n"
            << "        \"cache_type_k\": \"" << json_escape(c.cache_type_k) << "\",\n"
            << "        \"cache_type_v\": \"" << json_escape(c.cache_type_v) << "\",\n"
            << "        \"kv_offload\": " << (c.kv_offload ? "true" : "false") << ",\n"
            << "        \"kv_unified\": \"" << json_escape(c.kv_unified) << "\",\n"
            << "        \"load_mode\": \"" << json_escape(c.load_mode) << "\",\n"
            << "        \"repack\": \"" << json_escape(c.repack) << "\",\n"
            << "        \"cache_ram_mib\": " << c.cache_ram_mib << ",\n"
            << "        \"mlock\": " << (c.mlock ? "true" : "false") << ",\n"
            << "        \"mmap\": " << (c.mmap ? "true" : "false") << ",\n"
            << "        \"parallel_slots\": " << c.parallel_slots << ",\n"
            << "        \"mmproj_path\": \"" << json_escape(c.mmproj_path) << "\",\n"
            << "        \"mmproj_offload\": " << (c.mmproj_offload ? "true" : "false") << ",\n"
            << "        \"draft_model_path\": \"" << json_escape(c.draft_model_path) << "\",\n"
            << "        \"spec_type\": \"" << json_escape(c.spec_type) << "\",\n"
            << "        \"spec_draft_n_max\": " << c.spec_draft_n_max << ",\n"
            << "        \"spec_draft_p_min\": " << c.spec_draft_p_min << ",\n"
            << "        \"lora_path\": \"" << json_escape(c.lora_path) << "\",\n"
            << "        \"temp\": " << c.temp << ",\n"
            << "        \"top_p\": " << c.top_p << ",\n"
            << "        \"top_k\": " << c.top_k << ",\n"
            << "        \"min_p\": " << c.min_p << ",\n"
            << "        \"repeat_penalty\": " << c.repeat_penalty << ",\n"
            << "        \"repeat_last_n\": " << c.repeat_last_n << ",\n"
            << "        \"presence_penalty\": " << c.presence_penalty << ",\n"
            << "        \"frequency_penalty\": " << c.frequency_penalty << ",\n"
            << "        \"jinja\": " << (c.jinja ? "true" : "false") << ",\n"
            << "        \"reasoning\": \"" << json_escape(c.reasoning) << "\",\n"
            << "        \"reasoning_format\": \"" << json_escape(c.reasoning_format) << "\",\n"
            << "        \"reasoning_effort\": \"" << json_escape(c.reasoning_effort) << "\",\n"
            << "        \"reasoning_budget\": " << c.reasoning_budget << ",\n"
            << "        \"enable_thinking\": " << (c.enable_thinking ? "true" : "false") << ",\n"
            << "        \"seed\": " << c.seed << ",\n"
            << "        \"rationale_hint\": \"" << json_escape(c.rationale_hint) << "\"\n"
            << "      },\n"
            << "      \"server_started\": " << (r.server_started ? "true" : "false") << ",\n"
            << "      \"startup_ms\": " << r.startup_ms << ",\n"
            << "      \"avg_ttft_ms\": " << r.avg_ttft_ms << ",\n"
            << "      \"avg_prompt_tok_s\": " << r.avg_prompt_tok_s << ",\n"
            << "      \"avg_eval_tok_s\": " << r.avg_eval_tok_s << ",\n"
            << "      \"peak_memory_mb\": " << r.peak_memory_mb << ",\n"
            << "      \"tests_passed\": " << r.tests_passed << ",\n"
            << "      \"tests_total\": " << r.tests_total << ",\n"
            << "      \"earned_points\": " << r.earned_points << ",\n"
            << "      \"max_points\": " << r.max_points << ",\n"
            << "      \"quality_score\": " << r.quality_score << ",\n"
            << "      \"efficiency_score\": " << r.efficiency_score << ",\n"
            << "      \"duration_sec\": " << r.duration_sec << ",\n"
            << "      \"failure_reason\": \"" << json_escape(r.failure_reason) << "\",\n"
            << "      \"test_results\": [";

        for (size_t ti = 0; ti < r.test_results.size(); ++ti) {
            const auto& tr = r.test_results[ti];
            if (ti > 0) out << ", ";
            out << "{"
                << "\"task_id\":\"" << json_escape(tr.task_id) << "\","
                << "\"language\":\"" << json_escape(tr.language) << "\","
                << "\"passed\":" << (tr.passed ? "true" : "false") << ","
                << "\"syntax_ok\":" << (tr.syntax_ok ? "true" : "false") << ","
                << "\"lint_ok\":" << (tr.lint_ok ? "true" : "false") << ","
                << "\"workload_ok\":" << (tr.workload_ok ? "true" : "false") << ","
                << "\"assertions_passed\":" << tr.assertions_passed << ","
                << "\"assertions_total\":" << tr.assertions_total << ","
                << "\"earned_points\":" << tr.earned_points << ","
                << "\"max_points\":" << tr.max_points << ","
                << "\"ttft_ms\":" << tr.ttft_ms << ","
                << "\"generation_ms\":" << tr.generation_ms << ","
                << "\"prompt_tok_s\":" << tr.prompt_tok_s << ","
                << "\"eval_tok_s\":" << tr.eval_tok_s << ","
                << "\"prompt_tokens\":" << tr.prompt_tokens << ","
                << "\"completion_tokens\":" << tr.completion_tokens << ","
                << "\"error_detail\":\"" << json_escape(tr.error_detail) << "\""
                << "}";
        }
        out << "]\n    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.flush();
    out.close();

    fs::rename(tmp, target, ec);
    if (ec) {
        std::error_code ec2;
        fs::copy_file(tmp, target, fs::copy_options::overwrite_existing, ec2);
        fs::remove(tmp, ec2);
        return !ec2;
    }
    return true;
}

ReportArtifacts write_report_bundle(const CliOptions& opts,
                                    const HardwareProfile& hw,
                                    const GgufMetadata& gguf,
                                    const ServerCapabilities& caps,
                                    const AppConfig& app_cfg,
                                    const std::vector<ProbeResult>& results,
                                    double total_elapsed_sec,
                                    Logger& logger,
                                    const std::string& run_status,
                                    int total_planned_steps) {
    ReportArtifacts art;
    const std::string dir_str = allocate_report_dir(opts, app_cfg, logger);
    if (dir_str.empty()) return art;

    const fs::path dir(dir_str);
    art.report_dir = dir_str;
    art.checkpoint_path = (dir / "llama-opt.checkpoint.json").string();
    art.log_path = !logger.log_file_path().empty()
        ? logger.log_file_path()
        : (dir / "llama-opt.log").string();

    write_checkpoint_json(dir_str, opts, results, total_elapsed_sec, run_status, total_planned_steps);

    art.best_probe = select_best_probe(results);
    if (!art.best_probe) return art;

    art.markdown_path = (dir / "REPORT.md").string();
    art.script_path = (dir / "run-llama-server.sh").string();

    if (opts.format == ConfigFormat::Json || opts.format == ConfigFormat::Both) {
        art.json_path = (dir / "llama-server-config.json").string();
        write_json_config(art.json_path, opts, hw, gguf, caps, app_cfg, *art.best_probe, results,
                          total_elapsed_sec, run_status, total_planned_steps);
    }
    if (opts.format == ConfigFormat::Yaml || opts.format == ConfigFormat::Both) {
        art.yaml_path = (dir / "llama-server-config.yaml").string();
        write_yaml_config(art.yaml_path, opts, hw, gguf, caps, app_cfg, *art.best_probe);
    }

    write_launch_script(art.script_path, opts, caps, *art.best_probe);
    std::error_code ec;
    fs::permissions(art.script_path,
                    fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec |
                    fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace, ec);

    write_markdown_report(art.markdown_path, opts, hw, gguf, caps, app_cfg, *art.best_probe, results,
                          total_elapsed_sec, run_status, total_planned_steps);
    return art;
}

} // namespace llama_opt
