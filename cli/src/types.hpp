#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace llama_opt {

enum class Verbosity : int {
    Quiet = 0,
    Normal = 1,
    Detailed = 2,
    Trace = 3
};

enum class OptimizationGoal {
    Balanced,
    Throughput,
    Latency,
    Quality
};

enum class ConfigFormat {
    Both,
    Json,
    Yaml
};

enum class ModelRegime {
    FullVramFit,
    MoeCpuExpertOffload,
    PartialOffload,
    CpuOnly
};

struct DryRunProfile {
    std::vector<std::string> match_tokens;
    std::string architecture = "llama";
    bool is_moe = false;
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    uint32_t block_count = 32;
    uint32_t embedding_length = 4096;
    uint32_t head_count = 32;
    uint32_t head_count_kv = 8;
    double file_size_mb = 4680.0;
    uint32_t context_length = 32768;
    bool has_embedded_mtp = false;
};

struct ScoringWeights {
    double quality_floor = 0.02;
    double quality_scale = 0.98;
    double balanced_tg = 1.0;
    double balanced_pp = 0.15;
    double balanced_ttft = 8.0;
    double throughput_tg = 1.4;
    double throughput_pp = 0.25;
    double throughput_ttft = 0.0;
    double latency_tg = 0.8;
    double latency_pp = 0.0;
    double latency_ttft = 18.0;
    double quality_q_mult = 1000.0;
    double quality_tg = 0.5;
    double quality_pp = 0.1;
};

struct TuningPolicy {
    double cuda_reserve_mb = 1150.0;
    double vram_safety_margin_mb = 1024.0;
    double moe_shared_overhead_ratio = 0.14;
    int fit_target_primary_mb = 1024;
    int fit_target_tight_mb = 512;
    int spec_draft_n_max = 3;
    double spec_draft_p_min = 0.8;
    double rocm_fallback_vram_mb = 16384.0;
    double rocm_fallback_free_mb = 15360.0;
    double dry_run_step_eta_sec = 0.35;
    double live_step_eta_sec = 18.0;
    int eval_max_tokens = 2048;
    int reasoning_budget_balanced = 512;
    int reasoning_budget_quality = 1024;
    std::string reasoning_effort_balanced = "medium";
    std::string reasoning_effort_quality = "high";
    int reasoning_eval_extra_tokens = 1024;
};

struct AuxiliaryDiscoveryRules {
    std::vector<std::string> subfolders = {".", "mmproj", "vision", "draft", "drafters", "lora", "loras", "adapters"};
    std::vector<std::string> mmproj_tokens = {"mmproj", "vision-proj", "clip"};
    std::vector<std::string> lora_tokens = {"lora", "adapter"};
    std::vector<std::string> draft_tokens = {"draft", "eagle", "eagle3", "speculator", "medusa"};
    std::vector<std::string> draft_tensor_tokens = {"t2d", "d2t", "midlayer.", "medusa"};
    std::vector<std::string> mtp_tensor_tokens = {".nextn.", "nextn.", ".mtp.", "_mtp_"};
    std::vector<std::string> mtp_kv_suffixes = {".nextn_predict_layers", ".mtp_layers", ".num_nextn_predict_layers"};
    int draft_max_block_count = 6;
    double draft_auto_max_mb = 1024.0;
    int min_parent_match_score = 10;
    std::vector<std::string> generic_tokens = {
        "gguf", "ud", "instruct", "it", "chat", "thinking", "f16", "bf16", "f32",
        "q2", "q3", "q4", "q5", "q6", "q8", "iq2", "iq3", "iq4", "xl", "xs", "xxs",
        "mmproj", "lora", "adapter", "draft", "eagle", "eagle3", "speculator",
        "medusa", "vision", "proj", "ggml", "ckpt", "weights"
    };
};

struct ModelFileOverride {
    std::string role;         // "model", "draft", "mmproj", "lora", "ignored"
    std::string parent_model; // "", "none", "*", or base model filename/path
};

struct AppConfig {
    bool loaded_from_file = false;
    std::string source_path;
    std::string models_dir;
    std::string models_cache_file = "./llama-opt.models-cache.json";
    std::string reports_dir = "./reports";
    std::string llama_server_bin = "llama-server";
    std::string default_host = "127.0.0.1";
    int default_port = 18080;
    int default_ctx_size = 8192;
    int default_max_probes = 8;
    int default_timeout_sec = 180;
    int default_live_run_timeout_sec = 14400;
    std::string default_goal = "balanced";
    std::string default_format = "both";
    int default_verbosity = 1;
    int default_seed = 42;
    int default_parallel_slots = 1;
    std::vector<std::string> model_presets;
    TuningPolicy tuning;
    ScoringWeights scoring;
    AuxiliaryDiscoveryRules aux_rules;
    std::map<std::string, ModelFileOverride> catalog_overrides;
    std::vector<DryRunProfile> dry_run_profiles;
    DryRunProfile default_profile;
};

struct CliOptions {
    std::string config_path;
    std::string models_dir;
    std::string scan_models_dir;
    std::string model_path;
    std::string llama_server_bin = "llama-server";
    std::string host = "127.0.0.1";
    int port = 18080;
    int ctx_size = 8192;
    int max_probes = 8;
    int timeout_sec = 180;
    int forced_threads = 0; // 0 = auto
    OptimizationGoal goal = OptimizationGoal::Balanced;
    ConfigFormat format = ConfigFormat::Both;
    Verbosity verbosity = Verbosity::Normal;
    bool dry_run = false;
    bool no_color = false;
    bool no_progress = false;
    bool show_help = false;
    bool show_version = false;
    std::string output_base_dir = "./reports";
    std::string resume_dir;
    std::string active_report_dir;

    // Auxiliary model feature toggles & overrides
    bool enable_mmproj = true;
    bool enable_draft = true;
    bool enable_lora = true;
    bool enable_mtp = true;
    std::string mmproj_override;
    std::string draft_override;
    std::string lora_override;

    std::set<std::string> explicit_flags;
    std::vector<std::string> raw_args;
};

struct GpuInfo {
    std::string vendor;
    std::string name;
    double vram_total_mb = 0.0;
    double vram_free_mb = 0.0;
    std::string backend; // "cuda", "rocm", "metal", "vulkan", "none"
    std::string compute_capability;
};

struct HardwareProfile {
    std::string os_name;
    std::string arch;
    std::string cpu_model;
    int physical_cores = 1;
    int logical_threads = 1;
    int numa_nodes = 1;
    long l1d_kb = 0;
    long l2_kb = 0;
    long l3_kb = 0;
    double ram_total_gb = 0.0;
    double ram_available_gb = 0.0;
    double memlock_limit_mb = 0.0; // < 0 means unlimited
    bool has_avx2 = false;
    bool has_avx512 = false;
    bool has_fma = false;
    bool has_f16c = false;
    bool has_vnni = false;
    bool has_neon = false;
    bool has_amx = false;
    std::vector<GpuInfo> gpus;

    double total_vram_mb() const {
        double sum = 0.0;
        for (const auto& g : gpus) sum += g.vram_total_mb;
        return sum;
    }

    double free_vram_mb() const {
        double sum = 0.0;
        for (const auto& g : gpus) {
            sum += (g.vram_free_mb > 0.0 ? g.vram_free_mb : g.vram_total_mb);
        }
        return sum;
    }

    std::string primary_backend() const {
        if (!gpus.empty() && gpus[0].backend != "none") {
            return gpus[0].backend;
        }
        return "cpu";
    }
};

struct ModelAuxiliaries {
    bool has_embedded_mtp = false;
    uint32_t nextn_predict_layers = 0;
    std::string gguf_role = "model"; // "model", "mmproj", "lora"
    std::string discovered_mmproj;
    std::string discovered_draft;
    std::vector<std::string> discovered_loras;
};

struct GgufMetadata {
    bool valid_file = false;
    bool simulated = false;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint64_t file_size_bytes = 0;
    std::string architecture = "llama";
    std::string model_name = "unknown-gguf";
    std::string quant_type = "Q4_K_M";
    uint32_t block_count = 32;
    uint32_t context_length = 8192;
    uint32_t embedding_length = 4096;
    uint32_t head_count = 32;
    uint32_t head_count_kv = 8;
    bool is_moe = false;
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    double estimated_kv_cache_mb_per_4k = 256.0;
    ModelAuxiliaries aux;
};

struct ServerCapabilities {
    bool probed = false;
    bool supports_fit = false;
    bool supports_fit_target = false;
    bool supports_ncmoe = false;
    bool supports_override_tensor = false;
    bool supports_kv_offload = false;
    bool supports_no_kv_offload = false;
    bool supports_kv_unified = false;
    bool supports_no_kv_unified = false;
    bool supports_load_mode = false;
    bool supports_repack = false;
    bool supports_no_repack = false;
    bool supports_cache_ram = false;
    bool supports_mlock = false;
    bool supports_no_mmap = false;
    bool supports_jinja = false;
    bool supports_reasoning = false;
    bool supports_reasoning_format = false;
    bool supports_reasoning_effort = false;
    bool supports_reasoning_budget = false;
    bool supports_top_k = true;
    bool supports_min_p = true;
    bool supports_repeat_penalty = true;
    bool supports_repeat_last_n = true;
    bool supports_presence_penalty = false;
    bool supports_frequency_penalty = false;
    bool supports_seed = true;
    // Auxiliary capabilities
    bool supports_mmproj = false;
    bool supports_no_mmproj_offload = false;
    bool supports_model_draft = false;
    bool supports_spec_type = false;
    bool supports_spec_draft_n_max = false;
    bool supports_spec_draft_p_min = false;
    bool supports_lora = false;
};

struct LlamaServerConfig {
    std::string id;
    std::string label;

    // Tier 1: Memory, Offload & Compute
    int threads = 4;
    int threads_batch = 4;
    int n_gpu_layers = 0;
    bool fit = false;
    int fit_target_mb = 1024;
    int n_cpu_moe = -1;            // -1 = unset; >= 0 passes -ncmoe N
    std::string override_tensor;   // e.g. "exps=CPU"
    int ctx_size = 8192;
    int batch_size = 512;
    int ubatch_size = 128;
    bool flash_attn = false;
    std::string cache_type_k = "f16";
    std::string cache_type_v = "f16";
    bool kv_offload = true;        // false -> -nkvo
    std::string kv_unified = "auto"; // "auto", "on", "off"
    std::string load_mode = "auto";  // "auto", "mmap", "mlock", "mmap+mlock", "none", "dio"
    std::string repack = "default";  // "default", "on", "off"
    int cache_ram_mib = 0;           // 0 avoids cross-request interference during eval
    bool mlock = false;
    bool mmap = true;
    int parallel_slots = 1;

    // Auxiliary Model Extensions (Vision mmproj, Speculative Draft / Embedded MTP, LoRA)
    std::string mmproj_path;
    bool mmproj_offload = true;
    std::string draft_model_path;
    std::string spec_type;           // e.g. "draft-mtp"
    int spec_draft_n_max = 0;
    double spec_draft_p_min = 0.0;
    std::string lora_path;

    // Tier 2: Sampling, Formatting & Reproducibility
    double temp = 0.1;
    double top_p = 0.95;
    int top_k = 40;
    double min_p = 0.05;
    double repeat_penalty = 1.0;
    int repeat_last_n = 64;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    bool jinja = true;
    std::string reasoning = "off";             // "auto", "on", "off"
    std::string reasoning_format = "deepseek"; // "auto", "none", "deepseek", "deepseek-legacy"
    std::string reasoning_effort;              // "", "minimal", "low", "medium", "high", "xhigh", "max"
    int reasoning_budget = -1;                 // -1 = unset/unrestricted, 0 = disabled, >0 = token cap
    bool enable_thinking = false;              // fallback chat_template_kwargs when --reasoning absent
    int seed = 42;

    std::string rationale_hint;
};

struct UnitTestResult {
    std::string task_id;
    std::string language;
    bool passed = false;
    bool syntax_ok = false;
    bool lint_ok = false;
    bool workload_ok = false;
    int assertions_passed = 0;
    int assertions_total = 0;
    double earned_points = 0.0;
    double max_points = 45.0;
    double ttft_ms = 0.0;
    double generation_ms = 0.0;
    double prompt_tok_s = 0.0;
    double eval_tok_s = 0.0;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    std::string error_detail;
    std::string generated_snippet;
};

struct ProbeResult {
    LlamaServerConfig config;
    bool server_started = false;
    double startup_ms = 0.0;
    double avg_ttft_ms = 0.0;
    double avg_prompt_tok_s = 0.0;
    double avg_eval_tok_s = 0.0;
    double peak_memory_mb = 0.0;
    int tests_passed = 0;
    int tests_total = 0;
    double earned_points = 0.0;
    double max_points = 135.0;
    double quality_score = 0.0;     // 0.0 .. 1.0 (earned_points / max_points)
    double efficiency_score = 0.0;  // composite score
    double duration_sec = 0.0;
    std::string failure_reason;
    std::vector<UnitTestResult> test_results;
};

struct CheckpointData {
    bool valid = false;
    std::string report_dir;
    std::string status = "running";
    std::string updated_at;
    double elapsed_sec = 0.0;
    int total_steps = 0;

    std::string model_path;
    std::string models_dir;
    std::string llama_server_bin;
    std::string host = "127.0.0.1";
    int port = 18080;
    int ctx_size = 8192;
    int max_probes = 8;
    int timeout_sec = 180;
    int forced_threads = 0;
    OptimizationGoal goal = OptimizationGoal::Balanced;
    ConfigFormat format = ConfigFormat::Both;
    bool dry_run = false;

    bool enable_mmproj = true;
    bool enable_draft = true;
    bool enable_lora = true;
    bool enable_mtp = true;
    std::string mmproj_override;
    std::string draft_override;
    std::string lora_override;

    std::vector<ProbeResult> completed_probes;
};

} // namespace llama_opt
