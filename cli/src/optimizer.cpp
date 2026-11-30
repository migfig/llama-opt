#include "optimizer.hpp"
#include "evaluator.hpp"
#include "http_client.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace llama_opt {

namespace {

double read_proc_vm_hwm_mb(pid_t pid) {
    std::ifstream in("/proc/" + std::to_string(pid) + "/status");
    if (!in) return 0.0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) == 0 || line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            long kb = 0;
            iss >> kb;
            if (kb > 0) return static_cast<double>(kb) / 1024.0;
        }
    }
    return 0.0;
}

std::string join_args(const std::vector<std::string>& args) {
    std::ostringstream oss;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) oss << ' ';
        oss << args[i];
    }
    return oss.str();
}

std::string fmt_num(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << v;
    std::string s = oss.str();
    while (s.size() > 3 && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.push_back('0');
    return s;
}

std::string run_capture_cmd(const std::string& cmd) {
    std::string result;
    std::array<char, 512> buf{};
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return "";
    while (std::fgets(buf.data(), static_cast<int>(buf.size()), pipe) != nullptr) {
        result += buf.data();
    }
    ::pclose(pipe);
    return result;
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::string trim_left_ws(const std::string& s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r')) {
        ++i;
    }
    return s.substr(i);
}

void split_help_option_line(const std::string& trimmed,
                            std::string& opt_col,
                            std::string& desc_col) {
    char last_non_ws = '\0';
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == '\t') {
            opt_col = trimmed.substr(0, i);
            desc_col = trim_left_ws(trimmed.substr(i + 1));
            return;
        }
        if (i + 1 < trimmed.size() && trimmed[i] == ' ' && trimmed[i + 1] == ' ') {
            if (last_non_ws != ',') {
                opt_col = trimmed.substr(0, i);
                desc_col = trim_left_ws(trimmed.substr(i + 2));
                return;
            }
        }
        if (trimmed[i] != ' ') {
            last_non_ws = trimmed[i];
        }
    }
    opt_col = trimmed;
    desc_col.clear();
}

bool is_deprecated_help_line(const std::string& trimmed, const std::string& desc_col) {
    const std::string t_low = to_lower_ascii(trimmed);
    const std::string d_low = to_lower_ascii(desc_col);
    if (t_low.find("deprecated:") != std::string::npos ||
        t_low.find("[deprecated]") != std::string::npos ||
        t_low.find("(deprecated)") != std::string::npos ||
        t_low.find("is deprecated") != std::string::npos) {
        return true;
    }
    if (d_low.rfind("deprecated", 0) == 0 ||
        d_low.find("superseded by") != std::string::npos ||
        d_low.find("removed in") != std::string::npos) {
        return true;
    }
    return false;
}

bool is_opt_left_delim(char ch) {
    return ch == ' ' || ch == ',' || ch == '/' || ch == '|' || ch == '(' || ch == '[';
}

bool is_opt_right_delim(char ch) {
    return ch == ' ' || ch == ',' || ch == '/' || ch == '|' ||
           ch == '=' || ch == '[' || ch == '<' || ch == ')' || ch == ']';
}

bool opt_col_has_token(const std::string& opt_col, const std::string& token) {
    if (token.empty()) return false;
    size_t pos = 0;
    while ((pos = opt_col.find(token, pos)) != std::string::npos) {
        const bool left_ok = (pos == 0) || is_opt_left_delim(opt_col[pos - 1]);
        const size_t end = pos + token.size();
        const bool right_ok = (end == opt_col.size()) || is_opt_right_delim(opt_col[end]);
        if (left_ok && right_ok) {
            return true;
        }
        pos += 1;
    }
    return false;
}

bool has_active_option(const std::string& help_text,
                       std::initializer_list<const char*> tokens) {
    std::istringstream iss(help_text);
    std::string line;
    while (std::getline(iss, line)) {
        const std::string trimmed = trim_left_ws(line);
        if (trimmed.empty() || trimmed[0] != '-') {
            continue;
        }
        std::string opt_col;
        std::string desc_col;
        split_help_option_line(trimmed, opt_col, desc_col);
        if (is_deprecated_help_line(trimmed, desc_col)) {
            continue;
        }
        for (const char* tok : tokens) {
            if (opt_col_has_token(opt_col, tok)) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

ModelRegime classify_model_regime(const HardwareProfile& hw,
                                  const GgufMetadata& gguf,
                                  int ctx_size,
                                  const AppConfig& app_cfg) {
    if (hw.gpus.empty()) {
        return ModelRegime::CpuOnly;
    }
    const double vram_mb = hw.free_vram_mb();
    const double model_mb = static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0);
    const double kv_mb = gguf.estimated_kv_cache_mb_per_4k * (static_cast<double>(ctx_size) / 4096.0);
    if (model_mb + kv_mb + app_cfg.tuning.cuda_reserve_mb <= vram_mb) {
        return ModelRegime::FullVramFit;
    }
    if (gguf.is_moe) {
        return ModelRegime::MoeCpuExpertOffload;
    }
    return ModelRegime::PartialOffload;
}

std::string regime_to_string(ModelRegime regime) {
    switch (regime) {
        case ModelRegime::FullVramFit:         return "Full VRAM Fit (All Layers GPU)";
        case ModelRegime::MoeCpuExpertOffload: return "MoE + CPU Expert Offload (Shared/Attn GPU + Experts RAM)";
        case ModelRegime::PartialOffload:      return "Partial Layer Offload / Heavy VRAM Pressure";
        case ModelRegime::CpuOnly:             return "CPU-Only Inference";
    }
    return "Unknown";
}

ServerCapabilities parse_server_capabilities_from_help(const std::string& help_text) {
    ServerCapabilities caps;
    caps.probed = true;
    if (help_text.empty()) {
        return caps;
    }

    caps.supports_fit = has_active_option(help_text, {"-fit", "--fit"});
    caps.supports_fit_target = has_active_option(help_text, {"-fitt", "--fit-target"});
    caps.supports_ncmoe = has_active_option(help_text, {"-ncmoe", "--n-cpu-moe"});
    caps.supports_override_tensor = has_active_option(help_text, {"-ot", "--override-tensor"});
    caps.supports_kv_offload = has_active_option(help_text, {"-kvo", "--kv-offload"});
    caps.supports_no_kv_offload = has_active_option(help_text, {"-nkvo", "--no-kv-offload"});
    caps.supports_kv_unified = has_active_option(help_text, {"-kvu", "--kv-unified"});
    caps.supports_no_kv_unified = has_active_option(help_text, {"-no-kvu", "--no-kv-unified"});
    caps.supports_load_mode = has_active_option(help_text, {"-lm", "--load-mode"});
    caps.supports_repack = has_active_option(help_text, {"--repack"});
    caps.supports_no_repack = has_active_option(help_text, {"-nr", "--no-repack"});
    caps.supports_cache_ram = has_active_option(help_text, {"-cram", "--cache-ram"});

    // --mlock and --no-mmap are deprecated in modern llama.cpp in favor of -lm / --load-mode.
    // Only allow them as a legacy fallback when -lm is absent AND they are not marked deprecated.
    if (!caps.supports_load_mode) {
        caps.supports_mlock = has_active_option(help_text, {"--mlock"});
        caps.supports_no_mmap = has_active_option(help_text, {"--no-mmap"});
    } else {
        caps.supports_mlock = false;
        caps.supports_no_mmap = false;
    }

    caps.supports_jinja = has_active_option(help_text, {"--jinja"});
    caps.supports_reasoning = has_active_option(help_text, {"-rea", "--reasoning"});
    caps.supports_reasoning_format = has_active_option(help_text, {"--reasoning-format"});
    caps.supports_reasoning_effort = has_active_option(help_text, {"--reasoning-effort"});
    caps.supports_reasoning_budget = has_active_option(help_text, {"--reasoning-budget"});
    caps.supports_top_k = has_active_option(help_text, {"--top-k"});
    caps.supports_min_p = has_active_option(help_text, {"--min-p"});
    caps.supports_repeat_penalty = has_active_option(help_text, {"--repeat-penalty"});
    caps.supports_repeat_last_n = has_active_option(help_text, {"--repeat-last-n"});
    caps.supports_presence_penalty = has_active_option(help_text, {"--presence-penalty"});
    caps.supports_frequency_penalty = has_active_option(help_text, {"--frequency-penalty"});
    caps.supports_seed = has_active_option(help_text, {"-s", "--seed"});

    // Auxiliary model flags (vision mmproj, external draft, embedded MTP, LoRA)
    caps.supports_mmproj = has_active_option(help_text, {"-mm", "--mmproj"});
    caps.supports_no_mmproj_offload = has_active_option(help_text, {"--no-mmproj-offload"});
    caps.supports_model_draft = has_active_option(help_text, {"-md", "--model-draft"});
    caps.supports_spec_type = has_active_option(help_text, {"--spec-type"});
    caps.supports_spec_draft_n_max = has_active_option(help_text, {"--spec-draft-n-max"});
    caps.supports_spec_draft_p_min = has_active_option(help_text, {"--spec-draft-p-min"});
    caps.supports_lora = has_active_option(help_text, {"--lora"});

    return caps;
}

ServerCapabilities discover_server_capabilities(const std::string& llama_server_bin,
                                                bool dry_run,
                                                Logger& logger) {
    if (dry_run) {
        ServerCapabilities caps;
        caps.probed = true;
        caps.supports_fit = true;
        caps.supports_fit_target = true;
        caps.supports_ncmoe = true;
        caps.supports_override_tensor = true;
        caps.supports_kv_offload = true;
        caps.supports_no_kv_offload = true;
        caps.supports_kv_unified = true;
        caps.supports_no_kv_unified = true;
        caps.supports_load_mode = true;
        caps.supports_repack = true;
        caps.supports_no_repack = true;
        caps.supports_cache_ram = true;
        caps.supports_mlock = false;
        caps.supports_no_mmap = false;
        caps.supports_jinja = true;
        caps.supports_reasoning = true;
        caps.supports_reasoning_format = true;
        caps.supports_reasoning_effort = true;
        caps.supports_reasoning_budget = true;
        caps.supports_top_k = true;
        caps.supports_min_p = true;
        caps.supports_repeat_penalty = true;
        caps.supports_repeat_last_n = true;
        caps.supports_presence_penalty = true;
        caps.supports_frequency_penalty = true;
        caps.supports_seed = true;
        caps.supports_mmproj = true;
        caps.supports_no_mmproj_offload = true;
        caps.supports_model_draft = true;
        caps.supports_spec_type = true;
        caps.supports_spec_draft_n_max = true;
        caps.supports_spec_draft_p_min = true;
        caps.supports_lora = true;
        logger.debug("Dry-run capability profile: assuming full modern llama-server CLI flag support");
        return caps;
    }

    const std::string help = run_capture_cmd(llama_server_bin + " --help 2>&1");
    if (help.empty()) {
        ServerCapabilities caps;
        caps.probed = true;
        logger.warn("Unable to capture '" + llama_server_bin + " --help'; falling back to core baseline flags");
        return caps;
    }

    const ServerCapabilities caps = parse_server_capabilities_from_help(help);

    std::ostringstream cap_msg;
    cap_msg << "Probed llama-server --help capabilities:"
            << " fit=" << (caps.supports_fit ? "yes" : "no")
            << ", ncmoe=" << (caps.supports_ncmoe ? "yes" : "no")
            << ", ot=" << (caps.supports_override_tensor ? "yes" : "no")
            << ", kvo=" << (caps.supports_kv_offload ? "yes" : "no")
            << ", nkvo=" << (caps.supports_no_kv_offload ? "yes" : "no")
            << ", kvu=" << (caps.supports_kv_unified ? "yes" : "no")
            << ", load-mode=" << (caps.supports_load_mode ? "yes" : "no")
            << ", repack=" << (caps.supports_repack ? "yes" : "no")
            << ", cache-ram=" << (caps.supports_cache_ram ? "yes" : "no")
            << ", jinja=" << (caps.supports_jinja ? "yes" : "no")
            << ", reasoning=" << (caps.supports_reasoning ? "yes" : "no")
            << ", reasoning-fmt=" << (caps.supports_reasoning_format ? "yes" : "no")
            << ", reasoning-effort=" << (caps.supports_reasoning_effort ? "yes" : "no")
            << ", reasoning-budget=" << (caps.supports_reasoning_budget ? "yes" : "no")
            << ", mmproj=" << (caps.supports_mmproj ? "yes" : "no")
            << ", draft=" << (caps.supports_model_draft ? "yes" : "no")
            << ", spec-type=" << (caps.supports_spec_type ? "yes" : "no")
            << ", lora=" << (caps.supports_lora ? "yes" : "no");
    logger.debug(cap_msg.str());

    return caps;
}

std::vector<LlamaServerConfig> build_candidate_matrix(const CliOptions& opts,
                                                      const HardwareProfile& hw,
                                                      const GgufMetadata& gguf,
                                                      const ServerCapabilities& caps,
                                                      const AppConfig& app_cfg,
                                                      Logger& logger) {
    std::vector<LlamaServerConfig> candidates;

    const int phys = std::max(1, hw.physical_cores);
    const int logical = std::max(phys, hw.logical_threads);
    const int base_threads = opts.forced_threads > 0 ? opts.forced_threads : phys;
    const int trim_threads = opts.forced_threads > 0
        ? opts.forced_threads
        : std::max(1, phys >= 8 ? phys - 4 : std::max(1, phys - 1));
    const int alt_threads = opts.forced_threads > 0
        ? opts.forced_threads
        : ((logical > phys && hw.gpus.empty()) ? logical : trim_threads);

    const double vram_margin_mb = app_cfg.tuning.vram_safety_margin_mb;
    const double moe_shared_ratio = app_cfg.tuning.moe_shared_overhead_ratio;
    const int fit_primary_mb = app_cfg.tuning.fit_target_primary_mb;
    const int fit_tight_mb = app_cfg.tuning.fit_target_tight_mb;

    const double model_mb = static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0);
    const double kv_mb = gguf.estimated_kv_cache_mb_per_4k * (static_cast<double>(opts.ctx_size) / 4096.0);
    const double kv_q8_mb = kv_mb * 0.52;
    const bool memlock_ok = (hw.memlock_limit_mb < 0.0) || (hw.memlock_limit_mb >= (model_mb + kv_mb + 256.0));
    const bool can_mlock = memlock_ok && ((hw.ram_available_gb * 1024.0) > (model_mb + kv_mb + vram_margin_mb));
    if (!memlock_ok) {
        logger.debug("Disabling mlock weight pinning (-lm mmap+mlock) (OS RLIMIT_MEMLOCK is " +
                     std::to_string(static_cast<long>(hw.memlock_limit_mb)) + " MB < model footprint)");
    }

    const ModelRegime regime = classify_model_regime(hw, gguf, opts.ctx_size, app_cfg);
    const int layers = std::max<int>(1, static_cast<int>(gguf.block_count));
    const double vram_mb = hw.free_vram_mb();
    const double compute_reserve_mb = std::max(
        vram_margin_mb * 1.75,
        app_cfg.tuning.cuda_reserve_mb + vram_margin_mb);
    const bool full_model_overflows_vram = !hw.gpus.empty() && ((model_mb + kv_q8_mb + compute_reserve_mb) > vram_mb);
    const int min_cpu_moe = full_model_overflows_vram ? 1 : 0;

    // Resolve active auxiliary assets from CLI overrides + discovered companion files
    const std::string resolved_mmproj = (opts.enable_mmproj && caps.supports_mmproj)
        ? (!opts.mmproj_override.empty() ? opts.mmproj_override : gguf.aux.discovered_mmproj)
        : "";
    const std::string resolved_draft = (opts.enable_draft && caps.supports_model_draft)
        ? (!opts.draft_override.empty() ? opts.draft_override : gguf.aux.discovered_draft)
        : "";
    const std::string resolved_lora = (opts.enable_lora && caps.supports_lora)
        ? (!opts.lora_override.empty()
            ? opts.lora_override
            : (!gguf.aux.discovered_loras.empty() ? gguf.aux.discovered_loras[0] : ""))
        : "";
    const bool can_mtp = opts.enable_mtp && gguf.aux.has_embedded_mtp && caps.supports_spec_type;

    int ngl_all = !hw.gpus.empty() ? std::max(999, layers + 1) : 0;
    int ngl_fit_f16 = 0;
    int ngl_fit_q8 = 0;
    int ncmoe_mid = -1;
    int ncmoe_low = -1;
    int ncmoe_high = -1;

    if (!hw.gpus.empty()) {
        const double per_layer_mb = std::max(20.0, model_mb / static_cast<double>(layers));
        if (regime == ModelRegime::FullVramFit) {
            ngl_fit_f16 = ngl_all;
            ngl_fit_q8 = ngl_all;
        } else if (regime == ModelRegime::MoeCpuExpertOffload) {
            // With -ngl 999 + -ncmoe N, attention/shared weights stay on GPU and first N layers' experts go to CPU RAM
            const double budget_mb = std::max(512.0, vram_mb - kv_q8_mb - compute_reserve_mb);
            const double shared_overhead_mb = model_mb * moe_shared_ratio;
            const double experts_total_mb = std::max(512.0, model_mb - shared_overhead_mb);
            const double gpu_expert_budget_mb = std::max(0.0, budget_mb - shared_overhead_mb);
            const double gpu_expert_frac = std::clamp(gpu_expert_budget_mb / experts_total_mb, 0.08, 0.92);
            const int cpu_layers = static_cast<int>(std::llround(static_cast<double>(layers) * (1.0 - gpu_expert_frac)));
            ncmoe_mid = std::clamp(cpu_layers, std::max(1, min_cpu_moe), layers);
            const int step = std::max(2, layers / 6);
            ncmoe_low = std::clamp(ncmoe_mid - step, min_cpu_moe, layers);
            ncmoe_high = std::clamp(ncmoe_mid + step, std::max(1, min_cpu_moe), layers);

            // Fallback layer-by-layer NGL estimates when -ncmoe is unsupported
            ngl_fit_f16 = std::clamp(static_cast<int>((vram_mb - kv_mb - compute_reserve_mb) / per_layer_mb), 1, layers);
            ngl_fit_q8 = std::clamp(static_cast<int>((vram_mb - kv_q8_mb - compute_reserve_mb) / per_layer_mb), 1, layers);
        } else {
            ngl_fit_f16 = std::clamp(static_cast<int>((vram_mb - kv_mb - compute_reserve_mb) / per_layer_mb), 1, layers);
            ngl_fit_q8 = std::clamp(static_cast<int>((vram_mb - kv_q8_mb - compute_reserve_mb) / per_layer_mb), 1, layers);
        }
    }

    auto make_base = [&](const std::string& id, const std::string& label, const std::string& hint) {
        LlamaServerConfig c;
        c.id = id;
        c.label = label;
        c.threads = base_threads;
        c.threads_batch = base_threads;
        c.n_gpu_layers = ngl_all;
        c.ctx_size = opts.ctx_size;
        c.batch_size = 1024;
        c.ubatch_size = 256;
        c.flash_attn = true;
        c.cache_type_k = "f16";
        c.cache_type_v = "f16";
        c.kv_offload = true;
        c.kv_unified = "auto";
        c.load_mode = "auto";
        c.repack = "default";
        c.cache_ram_mib = 0; // Isolated request latency/accuracy eval
        c.mlock = false;
        c.mmap = true;
        c.parallel_slots = std::max(1, app_cfg.default_parallel_slots);
        c.mmproj_path = resolved_mmproj;
        c.mmproj_offload = true;
        c.lora_path = resolved_lora;
        c.temp = 0.1;
        c.top_p = 0.95;
        c.top_k = 40;
        c.min_p = 0.05;
        c.repeat_penalty = 1.0;
        c.repeat_last_n = 64;
        c.presence_penalty = 0.0;
        c.frequency_penalty = 0.0;
        c.jinja = true;
        c.reasoning = "off";
        c.reasoning_format = "deepseek";
        c.reasoning_effort.clear();
        c.reasoning_budget = -1;
        c.enable_thinking = false;
        c.seed = app_cfg.default_seed;
        c.rationale_hint = hint;
        return c;
    };

    // -------------------------------------------------------------------------
    // Candidate 1: Baseline Reference (conservative upstream defaults, no spec decode)
    // -------------------------------------------------------------------------
    {
        const bool baseline_fit = !hw.gpus.empty() && caps.supports_fit;
        auto c = make_base(
            "probe_01_baseline",
            baseline_fit
                ? "Baseline Reference (f16 KV, standard batch, fit=on)"
                : "Baseline Reference (f16 KV, standard batch)",
            "Conservative baseline matching upstream defaults with safe VRAM margin");
        c.n_gpu_layers = (regime == ModelRegime::FullVramFit) ? ngl_all : (hw.gpus.empty() ? 0 : ngl_fit_f16);
        c.fit = baseline_fit;
        c.fit_target_mb = fit_primary_mb;
        c.batch_size = 512;
        c.ubatch_size = 128;
        c.flash_attn = false;
        c.cache_type_k = "f16";
        c.cache_type_v = "f16";
        c.reasoning = "off";
        c.reasoning_format = "none";
        c.enable_thinking = false;
        candidates.push_back(std::move(c));
    }

    if (regime == ModelRegime::FullVramFit) {
        // Regime 1: Full VRAM Fit (<= ~13-14 GB footprint)
        {
            auto c = make_base(
                "probe_02_full_vram_fa_greedy",
                "Full VRAM + FlashAttn + Greedy Sampling (temp=0.0, top-k=20)",
                "Keeps all layers in VRAM with FlashAttention, unified KV, and greedy code determinism");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.kv_unified = "on";
            c.temp = 0.0;
            c.top_k = 20;
            c.min_p = 0.0;
            c.top_p = 1.0;
            c.reasoning_format = "deepseek";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_03_q8kv_kvu_batch2k",
                "Full VRAM + Q8_0 KV + KV-Unified + Batch 2048/1024",
                "Halves KV footprint with Q8_0 and boosts prompt prefill via larger microbatch");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 1024;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.load_mode = can_mlock ? "mmap+mlock" : "mmap";
            c.mlock = can_mlock;
            c.temp = 0.1;
            c.min_p = 0.05;
            c.top_k = 40;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_04_high_batch_prefill",
                "Max Prefill Batch 4096/2048 + Q8_0 KV + Repack",
                "Maximizes prompt processing speed for multi-file code context");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 4096;
            c.ubatch_size = 2048;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            c.temp = 0.1;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_05_bounded_reasoning",
                "Bounded Reasoning (" + app_cfg.tuning.reasoning_effort_balanced + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_balanced) + "t) + Q8_0 KV",
                "Enables capped chain-of-thought reasoning to boost multi-step code accuracy without runaway latency");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_balanced;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_balanced;
            c.enable_thinking = true;
            c.temp = 0.2;
            c.min_p = 0.05;
            c.top_p = 0.90;
            c.top_k = 40;
            c.repeat_penalty = 1.05;
            c.repeat_last_n = 128;
            c.presence_penalty = 0.10;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_06_q4kv_aggressive",
                "Aggressive Q4_0 KV Cache + Batch 2048/512",
                "Tests whether Q4_0 KV compression maintains 100% q-bench coding accuracy");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q4_0";
            c.cache_type_v = "q4_0";
            c.temp = 0.1;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_07_low_latency_ttft",
                "Low-Latency TTFT (512/128) + F16 KV + Reasoning Off",
                "Minimizes prefill activation overhead and parses inline blocks directly");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.batch_size = 512;
            c.ubatch_size = 128;
            c.flash_attn = true;
            c.cache_type_k = "f16";
            c.cache_type_v = "f16";
            c.kv_unified = "off";
            c.reasoning = "off";
            c.reasoning_format = "none";
            c.temp = 0.05;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_08_deep_reasoning_quality",
                "Deep Reasoning (" + app_cfg.tuning.reasoning_effort_quality + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_quality) + "t) + Load Direct + Q8_0 KV",
                "Preloads weights without mmap jitter and allocates higher reasoning budget for hard DAG/algorithm tasks");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            c.threads_batch = logical;
            c.batch_size = 1536;
            c.ubatch_size = 384;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.load_mode = "none";
            c.mmap = false;
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_quality;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_quality;
            c.enable_thinking = true;
            c.temp = 0.1;
            c.top_k = 20;
            candidates.push_back(std::move(c));
        }
    } else if (regime == ModelRegime::MoeCpuExpertOffload) {
        // Regime 2: MoE + CPU Expert Offload (e.g., Qwen3.6-35B-A3B, Inkling-2-Mini)
        {
            auto c = make_base(
                "probe_02_auto_fit_q8kv",
                "Auto-Fit (fit-target=1024) + FlashAttn + Q8_0 KV",
                "Lets llama-server automatically carve VRAM headroom while keeping KV quantized to Q8_0");
            c.fit = true;
            c.fit_target_mb = 1024;
            c.n_gpu_layers = ngl_all;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            const bool use_ncmoe = caps.supports_ncmoe && ncmoe_mid >= 0;
            auto c = make_base(
                "probe_03_moe_ncmoe_mid",
                use_ncmoe
                    ? ("MoE Expert Split (-ngl 999 -ncmoe " + std::to_string(ncmoe_mid) + ") + Q8_0 KV + Repack")
                    : "MoE Tensor Offload (-ot exps=CPU) + Q8_0 KV",
                "Keeps attention/shared layers & KV in VRAM while offloading routed MoE experts to CPU RAM");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            if (use_ncmoe) {
                c.n_cpu_moe = ncmoe_mid;
            } else {
                c.override_tensor = "exps=CPU";
            }
            c.threads = trim_threads; // P-core sweet spot for CPU expert GEMV
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            c.load_mode = can_mlock ? "mmap+mlock" : "mmap";
            c.mlock = can_mlock;
            c.temp = 0.05;
            c.top_k = 20;
            candidates.push_back(std::move(c));
        }
        {
            const bool use_ncmoe = caps.supports_ncmoe && ncmoe_low >= 0;
            auto c = make_base(
                "probe_04_moe_ncmoe_aggressive",
                use_ncmoe
                    ? ("More GPU Experts (-ncmoe " + std::to_string(ncmoe_low) + ") + Q8_0 KV + Batch 2048/1024")
                    : "MoE Partial Layer Fit + Q8_0 KV + Thread Sweep",
                "Pushes more MoE expert layers into remaining VRAM headroom to minimize PCIe/CPU hops");
            c.fit = false;
            c.n_gpu_layers = use_ncmoe ? ngl_all : ngl_fit_q8;
            if (use_ncmoe) c.n_cpu_moe = ncmoe_low;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 1024;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            c.temp = 0.1;
            candidates.push_back(std::move(c));
        }
        {
            const bool use_ncmoe = caps.supports_ncmoe && ncmoe_high >= 0;
            auto c = make_base(
                "probe_05_moe_bounded_reasoning",
                (use_ncmoe
                    ? ("Safe Headroom (-ncmoe " + std::to_string(ncmoe_high) + ") + F16 KV")
                    : ("CPU Thread Sweep (" + std::to_string(trim_threads) + "T) + F16 KV")) +
                    " + Reasoning (" + app_cfg.tuning.reasoning_effort_balanced + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_balanced) + "t)",
                "Pairs F16 KV headroom with capped chain-of-thought reasoning to verify accuracy gains on MoE");
            c.fit = false;
            c.n_gpu_layers = use_ncmoe ? ngl_all : ngl_fit_f16;
            if (use_ncmoe) c.n_cpu_moe = ncmoe_high;
            c.threads = trim_threads;
            c.threads_batch = base_threads;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "f16";
            c.cache_type_v = "f16";
            c.repack = "on";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_balanced;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_balanced;
            c.enable_thinking = true;
            c.temp = 0.15;
            c.min_p = 0.05;
            c.top_p = 0.95;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_06_moe_q4kv_comp",
                "Aggressive Q4_0 KV + MoE Offload + Batch 2048/512",
                "Tests Q4_0 KV compression on MoE coding correctness vs extra expert VRAM headroom");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            if (caps.supports_ncmoe && ncmoe_mid >= 0) c.n_cpu_moe = std::clamp(ncmoe_mid - 2, min_cpu_moe, layers);
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q4_0";
            c.cache_type_v = "q4_0";
            c.repack = "on";
            c.temp = 0.1;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_07_moe_all_exps_cpu_ot",
                "All Routed Experts CPU (-ot exps=CPU) + Attn GPU + Tight Sampling",
                "Places 100% of routed MoE experts in RAM via -ot so GPU holds only fast attention + KV");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            if (caps.supports_override_tensor) {
                c.override_tensor = "exps=CPU";
            } else if (caps.supports_ncmoe) {
                c.n_cpu_moe = layers;
            }
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.repack = "on";
            c.temp = 0.2;
            c.repeat_penalty = 1.05;
            c.presence_penalty = 0.10;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_08_moe_deep_reasoning",
                "MoE Split + Deep Reasoning (" + app_cfg.tuning.reasoning_effort_quality + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_quality) + "t) + Q8_0 KV",
                "Allocates higher reasoning budget on MoE split to test complex code-gen synthesis quality");
            c.fit = false;
            c.n_gpu_layers = ngl_all;
            if (caps.supports_ncmoe && ncmoe_mid >= 0) c.n_cpu_moe = ncmoe_mid;
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.repack = "on";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_quality;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_quality;
            c.enable_thinking = true;
            c.temp = 0.15;
            c.top_k = 20;
            candidates.push_back(std::move(c));
        }
    } else if (regime == ModelRegime::PartialOffload) {
        // Regime 3: Heavy Dense Partial Offload (e.g., Qwen3.8-27B or 26B dense on 16GB VRAM)
        {
            auto c = make_base(
                "probe_02_auto_fit_q8kv",
                "Auto-Fit (fit-target=1024) + FlashAttn + Q8_0 KV",
                "Auto-calculates maximum safe GPU layer offload while keeping 1 GiB compositor headroom");
            c.fit = true;
            c.fit_target_mb = 1024;
            c.n_gpu_layers = ngl_all;
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_03_manual_split_q8kv",
                "Exact Layer Split (-ngl " + std::to_string(ngl_fit_q8) + ", fit=off) + Q8_0 KV",
                "Locks exact GPU layer count with Q8_0 KV cache and Batch 2048/512");
            c.fit = false;
            c.n_gpu_layers = ngl_fit_q8;
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_04_nkvo_extra_layers",
                "KV on CPU (-nkvo) for Extra GPU Weight Layers",
                "Keeps KV cache on system RAM so more dense weight layers fit in VRAM");
            c.fit = false;
            c.n_gpu_layers = std::min(layers, ngl_fit_q8 + 3);
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.kv_offload = false;
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_05_fit_tight_reasoning",
                "Tight Fit (fit-target=512) + Bounded Reasoning (" +
                    app_cfg.tuning.reasoning_effort_balanced + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_balanced) + "t)",
                "Leaves 512 MiB VRAM margin and pairs capped reasoning with Q8_0 KV");
            c.fit = true;
            c.fit_target_mb = 512;
            c.n_gpu_layers = ngl_all;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_balanced;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_balanced;
            c.enable_thinking = true;
            c.temp = 0.15;
            c.top_k = 20;
            c.top_p = 0.95;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_06_q4kv_aggressive",
                "Aggressive Q4_0 KV Cache + Batch 2048/512",
                "Tests Q4_0 KV memory compression against strict unit-test correctness");
            c.fit = false;
            c.n_gpu_layers = std::min(layers, ngl_fit_q8 + 1);
            c.threads = trim_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q4_0";
            c.cache_type_v = "q4_0";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_07_q5kv_deep_reasoning",
                "Q5_1 KV + Deep Reasoning (" + app_cfg.tuning.reasoning_effort_quality + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_quality) + "t)",
                "Combines Q5_1 KV precision with deeper thinking budget for complex code tasks");
            c.fit = false;
            c.n_gpu_layers = ngl_fit_q8;
            c.threads = trim_threads;
            c.threads_batch = base_threads;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q5_1";
            c.cache_type_v = "q5_1";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_quality;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_quality;
            c.enable_thinking = true;
            c.repeat_penalty = 1.05;
            c.temp = 0.15;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_08_load_mmap_strict",
                "Low-Overhead Batch 512/128 + F16 KV + Reasoning Off",
                "Baseline precision with FlashAttn enabled and direct content output");
            c.fit = false;
            c.n_gpu_layers = ngl_fit_f16;
            c.threads = base_threads;
            c.threads_batch = base_threads;
            c.batch_size = 512;
            c.ubatch_size = 128;
            c.flash_attn = true;
            c.cache_type_k = "f16";
            c.cache_type_v = "f16";
            c.reasoning = "off";
            c.reasoning_format = "none";
            c.temp = 0.05;
            candidates.push_back(std::move(c));
        }
    } else {
        // Regime 4: CPU-Only Inference
        {
            auto c = make_base(
                "probe_02_fa_batch1k_repack",
                "Physical Cores + FlashAttn + Repack + Batch 1024/256",
                "Enables FlashAttention and CPU weight repacking across physical cores");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_03_fa_q8kv_batch2k",
                "FlashAttn + Q8_0 KV Cache + Batch 2048/512 + Repack",
                "Halves KV cache bandwidth via Q8_0 while preserving deterministic accuracy");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.kv_unified = "on";
            c.repack = "on";
            c.load_mode = can_mlock ? "mmap+mlock" : "mmap";
            c.mlock = can_mlock;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_04_thread_sweep",
                "Thread Sweep (" + std::to_string(alt_threads) + "T) + FlashAttn + Q8_0 KV",
                "Evaluates logical vs physical core pinning under CPU memory-bandwidth decode");
            c.n_gpu_layers = 0;
            c.threads = alt_threads;
            c.threads_batch = logical;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_05_cpu_bounded_reasoning",
                "Bounded Reasoning (" + app_cfg.tuning.reasoning_effort_balanced + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_balanced) + "t) + Q8_0 KV",
                "Capped chain-of-thought reasoning on CPU to trade moderate decode time for higher unit-test pass rate");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = base_threads;
            c.batch_size = 1024;
            c.ubatch_size = 256;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.load_mode = can_mlock ? "mmap+mlock" : "mmap";
            c.mlock = can_mlock;
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_balanced;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_balanced;
            c.enable_thinking = true;
            c.temp = 0.15;
            c.top_p = 0.95;
            c.top_k = 40;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_06_q4kv_aggressive",
                "Aggressive Q4_0 KV Cache + Batch 2048/512",
                "Tests aggressive Q4_0 KV quantization against strict unit-test correctness");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "q4_0";
            c.cache_type_v = "q4_0";
            c.repack = "on";
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_07_low_latency_greedy",
                "Low-Latency TTFT (512/128) + Greedy Sampling (temp=0.0)",
                "Minimizes prompt batch latency with greedy top-k=20 code generation");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = base_threads;
            c.batch_size = 512;
            c.ubatch_size = 128;
            c.flash_attn = true;
            c.cache_type_k = "q8_0";
            c.cache_type_v = "q8_0";
            c.reasoning = "off";
            c.reasoning_format = "none";
            c.temp = 0.0;
            c.min_p = 0.0;
            c.top_p = 1.0;
            c.top_k = 20;
            candidates.push_back(std::move(c));
        }
        {
            auto c = make_base(
                "probe_08_f16kv_deep_reasoning",
                "Precision-First F16 KV + Deep Reasoning (" + app_cfg.tuning.reasoning_effort_quality + "/" +
                    std::to_string(app_cfg.tuning.reasoning_budget_quality) + "t)",
                "Pairs unquantized F16 KV cache with deeper reasoning budget for maximum coding accuracy");
            c.n_gpu_layers = 0;
            c.threads = base_threads;
            c.threads_batch = logical;
            c.batch_size = 2048;
            c.ubatch_size = 512;
            c.flash_attn = true;
            c.cache_type_k = "f16";
            c.cache_type_v = "f16";
            c.reasoning = "on";
            c.reasoning_format = "deepseek";
            c.reasoning_effort = app_cfg.tuning.reasoning_effort_quality;
            c.reasoning_budget = app_cfg.tuning.reasoning_budget_quality;
            c.enable_thinking = true;
            c.repeat_penalty = 1.05;
            c.temp = 0.1;
            candidates.push_back(std::move(c));
        }
    }

    // Apply discovered auxiliary speculative decoding (embedded MTP or external draft) & mmproj offload policy
    for (size_t idx = 1; idx < candidates.size(); ++idx) {
        auto& c = candidates[idx];
        if (c.fit && c.fit_target_mb == 1024) {
            c.fit_target_mb = (idx % 2 == 0) ? fit_primary_mb : fit_tight_mb;
        }
        // Keep probe_05 (index 4) without speculative decoding as an A/B control probe
        const bool allow_spec = (idx != 4);
        if (allow_spec) {
            if (can_mtp && (idx != 3 || resolved_draft.empty())) {
                c.spec_type = "draft-mtp";
                c.spec_draft_n_max = app_cfg.tuning.spec_draft_n_max;
                c.spec_draft_p_min = app_cfg.tuning.spec_draft_p_min;
                c.label += " + MTP";
            } else if (!resolved_draft.empty()) {
                c.draft_model_path = resolved_draft;
                c.spec_draft_n_max = app_cfg.tuning.spec_draft_n_max;
                c.spec_draft_p_min = app_cfg.tuning.spec_draft_p_min;
                c.label += " + Draft";
            }
        }
        if (!resolved_mmproj.empty() && regime != ModelRegime::FullVramFit &&
            caps.supports_no_mmproj_offload && idx == 3) {
            c.mmproj_offload = false;
            c.label += " + mmproj CPU";
        }
    }

    if (opts.goal == OptimizationGoal::Quality && candidates.size() > 2) {
        // Prioritize reasoning-enabled probes right after baseline when optimizing for quality
        std::stable_partition(candidates.begin() + 1, candidates.end(),
                              [](const LlamaServerConfig& c) { return c.reasoning == "on"; });
    }

    if (static_cast<int>(candidates.size()) > opts.max_probes) {
        candidates.resize(static_cast<size_t>(opts.max_probes));
    }

    logger.debug("Regime [" + regime_to_string(regime) + "] -> generated " +
                 std::to_string(candidates.size()) + " candidate probe configuration(s)");
    return candidates;
}

std::string canonical_server_arg_key(const std::string& flag) {
    if (flag == "-m" || flag == "--model") return "model";
    if (flag == "--host") return "host";
    if (flag == "--port") return "port";
    if (flag == "-c" || flag == "--ctx-size") return "ctx-size";
    if (flag == "-t" || flag == "--threads") return "threads";
    if (flag == "-tb" || flag == "--threads-batch") return "threads-batch";
    if (flag == "-ngl" || flag == "--n-gpu-layers") return "n-gpu-layers";
    if (flag == "-fit" || flag == "--fit") return "fit";
    if (flag == "-fitt" || flag == "--fit-target") return "fit-target";
    if (flag == "-ncmoe" || flag == "--n-cpu-moe") return "n-cpu-moe";
    if (flag == "-ot" || flag == "--override-tensor") return "override-tensor";
    if (flag == "-b" || flag == "--batch-size") return "batch-size";
    if (flag == "-ub" || flag == "--ubatch-size") return "ubatch-size";
    if (flag == "-fa" || flag == "--flash-attn") return "flash-attn";
    if (flag == "-ctk" || flag == "--cache-type-k") return "cache-type-k";
    if (flag == "-ctv" || flag == "--cache-type-v") return "cache-type-v";
    if (flag == "-kvo" || flag == "--kv-offload" || flag == "-nkvo" || flag == "--no-kv-offload") return "kv-offload";
    if (flag == "-kvu" || flag == "--kv-unified" || flag == "-no-kvu" || flag == "--no-kv-unified") return "kv-unified";
    if (flag == "-lm" || flag == "--load-mode") return "load-mode";
    if (flag == "--mlock") return "mlock";
    if (flag == "--no-mmap" || flag == "--mmap") return "mmap";
    if (flag == "--repack" || flag == "-nr" || flag == "--no-repack") return "repack";
    if (flag == "--cache-ram" || flag == "-cram") return "cache-ram";
    if (flag == "-np" || flag == "--parallel") return "parallel";
    if (flag == "-mm" || flag == "--mmproj") return "mmproj";
    if (flag == "--no-mmproj-offload" || flag == "--mmproj-offload") return "mmproj-offload";
    if (flag == "-md" || flag == "--model-draft") return "model-draft";
    if (flag == "--spec-type") return "spec-type";
    if (flag == "--spec-draft-n-max") return "spec-draft-n-max";
    if (flag == "--spec-draft-p-min") return "spec-draft-p-min";
    if (flag == "--lora") return "lora";
    if (flag == "--jinja" || flag == "--no-jinja") return "jinja";
    if (flag == "-rea" || flag == "--reasoning") return "reasoning";
    if (flag == "--reasoning-format") return "reasoning-format";
    if (flag == "--reasoning-effort") return "reasoning-effort";
    if (flag == "--reasoning-budget") return "reasoning-budget";
    if (flag == "--temp") return "temp";
    if (flag == "--top-p") return "top-p";
    if (flag == "--top-k") return "top-k";
    if (flag == "--min-p") return "min-p";
    if (flag == "--repeat-penalty") return "repeat-penalty";
    if (flag == "--repeat-last-n") return "repeat-last-n";
    if (flag == "--presence-penalty") return "presence-penalty";
    if (flag == "--frequency-penalty") return "frequency-penalty";
    if (flag == "-s" || flag == "--seed") return "seed";
    if (flag == "--metrics") return "metrics";
    return flag;
}

std::vector<std::string> build_llama_server_args(const LlamaServerConfig& cfg,
                                                 const CliOptions& opts,
                                                 const ServerCapabilities& caps,
                                                 bool include_runtime_bind) {
    std::vector<std::string> args;
    std::unordered_set<std::string> seen_keys;

    auto claim_key = [&](const std::string& flag) -> bool {
        const std::string key = canonical_server_arg_key(flag);
        return seen_keys.insert(key).second;
    };
    auto emit_flag = [&](const std::string& flag) {
        if (claim_key(flag)) {
            args.push_back(flag);
        }
    };
    auto emit_kv = [&](const std::string& flag, const std::string& value) {
        if (claim_key(flag)) {
            args.push_back(flag);
            args.push_back(value);
        }
    };

    emit_kv("-m", opts.model_path);
    if (include_runtime_bind) {
        emit_kv("--host", opts.host);
        emit_kv("--port", std::to_string(opts.port));
    }
    emit_kv("-c", std::to_string(cfg.ctx_size));
    emit_kv("-t", std::to_string(cfg.threads));
    emit_kv("-tb", std::to_string(cfg.threads_batch));
    emit_kv("-ngl", std::to_string(cfg.n_gpu_layers));

    if (caps.supports_fit) {
        emit_kv("-fit", cfg.fit ? "on" : "off");
        if (cfg.fit && caps.supports_fit_target && cfg.fit_target_mb > 0) {
            emit_kv("--fit-target", std::to_string(cfg.fit_target_mb));
        }
    }
    if (cfg.n_cpu_moe >= 0 && caps.supports_ncmoe) {
        emit_kv("-ncmoe", std::to_string(cfg.n_cpu_moe));
    }
    if (!cfg.override_tensor.empty() && caps.supports_override_tensor) {
        emit_kv("-ot", cfg.override_tensor);
    }

    emit_kv("-b", std::to_string(cfg.batch_size));
    emit_kv("-ub", std::to_string(cfg.ubatch_size));
    emit_kv("-fa", cfg.flash_attn ? "on" : "off");
    emit_kv("-ctk", cfg.cache_type_k);
    emit_kv("-ctv", cfg.cache_type_v);

    if (!cfg.kv_offload && caps.supports_no_kv_offload) {
        emit_flag("-nkvo");
    } else if (cfg.kv_offload && caps.supports_kv_offload) {
        emit_flag("-kvo");
    }
    if (cfg.kv_unified == "on" && caps.supports_kv_unified) {
        emit_flag("-kvu");
    } else if (cfg.kv_unified == "off" && caps.supports_no_kv_unified) {
        emit_flag("-no-kvu");
    }

    if (caps.supports_load_mode) {
        if (cfg.load_mode != "auto") {
            emit_kv("-lm", cfg.load_mode);
        }
    } else {
        // Legacy fallback only when modern -lm / --load-mode is unavailable and flags are non-deprecated
        if (cfg.mlock && caps.supports_mlock) emit_flag("--mlock");
        if (!cfg.mmap && caps.supports_no_mmap) emit_flag("--no-mmap");
    }

    if (cfg.repack == "on" && caps.supports_repack) {
        emit_flag("--repack");
    } else if (cfg.repack == "off" && caps.supports_no_repack) {
        emit_flag("--no-repack");
    }
    if (caps.supports_cache_ram) {
        emit_kv("--cache-ram", std::to_string(cfg.cache_ram_mib));
    }

    emit_kv("-np", std::to_string(cfg.parallel_slots));

    // Auxiliary model flags (Vision projector, Speculative Draft / Embedded MTP, LoRA)
    if (!cfg.mmproj_path.empty() && caps.supports_mmproj) {
        emit_kv("--mmproj", cfg.mmproj_path);
        if (!cfg.mmproj_offload && caps.supports_no_mmproj_offload) {
            emit_flag("--no-mmproj-offload");
        }
    }
    if (!cfg.lora_path.empty() && caps.supports_lora) {
        emit_kv("--lora", cfg.lora_path);
    }
    // Embedded MTP (--spec-type draft-mtp) and external draft (-md) are mutually exclusive
    bool has_spec_mode = false;
    if (!cfg.spec_type.empty() && caps.supports_spec_type) {
        emit_kv("--spec-type", cfg.spec_type);
        has_spec_mode = true;
    } else if (!cfg.draft_model_path.empty() && caps.supports_model_draft) {
        emit_kv("-md", cfg.draft_model_path);
        has_spec_mode = true;
    }
    if (has_spec_mode) {
        if (cfg.spec_draft_n_max > 0 && caps.supports_spec_draft_n_max) {
            emit_kv("--spec-draft-n-max", std::to_string(cfg.spec_draft_n_max));
        }
        if (cfg.spec_draft_p_min > 0.0 && caps.supports_spec_draft_p_min) {
            emit_kv("--spec-draft-p-min", fmt_num(cfg.spec_draft_p_min));
        }
    }

    // Tier 2: Template, Reasoning & Sampling Defaults
    if (cfg.jinja && caps.supports_jinja) {
        emit_flag("--jinja");
    }
    if (!cfg.reasoning.empty() && caps.supports_reasoning) {
        emit_kv("--reasoning", cfg.reasoning);
    }
    if (!cfg.reasoning_format.empty() && caps.supports_reasoning_format) {
        emit_kv("--reasoning-format", cfg.reasoning_format);
    }
    if (cfg.reasoning != "off") {
        if (!cfg.reasoning_effort.empty() && caps.supports_reasoning_effort) {
            emit_kv("--reasoning-effort", cfg.reasoning_effort);
        }
        if (cfg.reasoning_budget >= 0 && caps.supports_reasoning_budget) {
            emit_kv("--reasoning-budget", std::to_string(cfg.reasoning_budget));
        }
    } else if (!caps.supports_reasoning && caps.supports_reasoning_budget) {
        emit_kv("--reasoning-budget", "0");
    }
    emit_kv("--temp", fmt_num(cfg.temp));
    emit_kv("--top-p", fmt_num(cfg.top_p));
    if (caps.supports_top_k) {
        emit_kv("--top-k", std::to_string(cfg.top_k));
    }
    if (caps.supports_min_p) {
        emit_kv("--min-p", fmt_num(cfg.min_p));
    }
    if (caps.supports_repeat_penalty) {
        emit_kv("--repeat-penalty", fmt_num(cfg.repeat_penalty));
    }
    if (caps.supports_repeat_last_n) {
        emit_kv("--repeat-last-n", std::to_string(cfg.repeat_last_n));
    }
    if (caps.supports_presence_penalty) {
        emit_kv("--presence-penalty", fmt_num(cfg.presence_penalty));
    }
    if (caps.supports_frequency_penalty) {
        emit_kv("--frequency-penalty", fmt_num(cfg.frequency_penalty));
    }
    if (caps.supports_seed) {
        emit_kv("-s", std::to_string(cfg.seed));
    }

    emit_flag("--metrics");
    return args;
}

double compute_efficiency_score(const ProbeResult& res,
                                OptimizationGoal goal,
                                const AppConfig& app_cfg) {
    if (!res.server_started || res.tests_total == 0) return 0.0;

    const auto& sw = app_cfg.scoring;
    const double q = res.quality_score; // earned_points / max_points
    const double tg = res.avg_eval_tok_s;
    const double pp = res.avg_prompt_tok_s;
    const double ttft_factor = 1000.0 / std::max(50.0, res.avg_ttft_ms);
    const double quality_weight = sw.quality_floor + sw.quality_scale * (q * q);

    double perf = 0.0;
    switch (goal) {
        case OptimizationGoal::Throughput:
            perf = tg * sw.throughput_tg + pp * sw.throughput_pp + ttft_factor * sw.throughput_ttft;
            return quality_weight * perf;
        case OptimizationGoal::Latency:
            perf = tg * sw.latency_tg + pp * sw.latency_pp + ttft_factor * sw.latency_ttft;
            return quality_weight * perf;
        case OptimizationGoal::Quality:
            return q * sw.quality_q_mult + tg * sw.quality_tg + pp * sw.quality_pp;
        case OptimizationGoal::Balanced:
        default:
            perf = tg * sw.balanced_tg + pp * sw.balanced_pp + ttft_factor * sw.balanced_ttft;
            return quality_weight * perf;
    }
}

std::vector<ProbeResult> run_optimization_pipeline(const CliOptions& opts,
                                                   const HardwareProfile& hw,
                                                   const GgufMetadata& gguf,
                                                   const ServerCapabilities& caps,
                                                   const AppConfig& app_cfg,
                                                   Logger& logger,
                                                   const CheckpointData* checkpoint,
                                                   const StepProgressSaveFn& on_step_saved,
                                                   const std::function<bool()>& should_stop) {
    const auto candidates = build_candidate_matrix(opts, hw, gguf, caps, app_cfg, logger);
    const int total_steps = static_cast<int>(candidates.size());
    std::vector<ProbeResult> results;
    results.reserve(candidates.size());

    const auto pipeline_t0 = std::chrono::steady_clock::now();
    const double prior_elapsed_sec = (checkpoint && checkpoint->valid) ? checkpoint->elapsed_sec : 0.0;
    auto total_elapsed_now = [&]() -> double {
        return prior_elapsed_sec +
               std::chrono::duration<double>(std::chrono::steady_clock::now() - pipeline_t0).count();
    };

    std::unordered_map<std::string, ProbeResult> restored_by_id;
    if (checkpoint && checkpoint->valid) {
        for (const auto& cp_res : checkpoint->completed_probes) {
            if (!cp_res.config.id.empty()) {
                restored_by_id[cp_res.config.id] = cp_res;
            }
        }
        if (!restored_by_id.empty()) {
            logger.info("Checkpoint loaded: " + std::to_string(restored_by_id.size()) +
                        " completed probe(s) available to resume (" + std::to_string(total_steps) + " planned).");
        }
    }

    double ema_step_sec = opts.dry_run
        ? app_cfg.tuning.dry_run_step_eta_sec
        : app_cfg.tuning.live_step_eta_sec;

    // Emit initial running checkpoint so interrupted Step 1 runs remain inspectable & resumable
    if (on_step_saved && restored_by_id.empty()) {
        on_step_saved(results, total_elapsed_now(), "running", total_steps);
    }

    bool interrupted = false;
    for (int idx = 0; idx < total_steps; ++idx) {
        if (should_stop && should_stop()) {
            interrupted = true;
            logger.warn("Stop signal received before starting Step " + std::to_string(idx + 1) + "/" +
                        std::to_string(total_steps) + "; saving partial progress.");
            break;
        }

        const auto& cfg = candidates[static_cast<size_t>(idx)];
        const int step_num = idx + 1;

        if (auto it = restored_by_id.find(cfg.id); it != restored_by_id.end()) {
            ProbeResult restored = it->second;
            if (restored.duration_sec > 0.0) {
                ema_step_sec = (idx == 0)
                    ? restored.duration_sec
                    : (0.45 * restored.duration_sec + 0.55 * ema_step_sec);
            }
            const double remaining_after = static_cast<double>(total_steps - step_num);
            std::ostringstream skip_msg;
            skip_msg.precision(1);
            skip_msg << std::fixed
                     << "Step " << step_num << "/" << total_steps
                     << ": Restored completed probe [" << cfg.id << "] from checkpoint | "
                     << "q-bench " << restored.earned_points << "/" << restored.max_points << " pts | "
                     << "Gen " << restored.avg_eval_tok_s << " tok/s | "
                     << "Score " << restored.efficiency_score;
            logger.info(skip_msg.str());
            logger.render_progress(step_num, total_steps,
                                   remaining_after > 0 ? ema_step_sec : 0.0,
                                   ema_step_sec * remaining_after,
                                   cfg.id + " (restored)");
            results.push_back(std::move(restored));
            continue;
        }

        const auto step_t0 = std::chrono::steady_clock::now();
        const double remaining_steps_before = static_cast<double>(total_steps - idx);
        logger.step("Step " + std::to_string(step_num) + "/" + std::to_string(total_steps) +
                    ": Probing [" + cfg.label + "] (Step ETA " +
                    Logger::format_duration(ema_step_sec) + ", Full ETA " +
                    Logger::format_duration(ema_step_sec * remaining_steps_before) + ")");

        const auto server_args = build_llama_server_args(cfg, opts, caps, true);
        logger.debug("Command: " + opts.llama_server_bin + " " + join_args(server_args));

        ProbeResult res;
        res.config = cfg;

        auto make_task_cb = [&](int base_idx) {
            return [&, base_idx](int done_tasks, int total_tasks, const std::string& task_id) {
                const double frac = total_tasks > 0
                    ? (static_cast<double>(done_tasks) / static_cast<double>(total_tasks))
                    : 0.0;
                const double elapsed_in_step = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - step_t0).count();
                const double est_step_total = std::max(ema_step_sec, elapsed_in_step / std::max(0.15, frac));
                const double step_eta = std::max(0.0, est_step_total - elapsed_in_step);
                const double rem_steps = static_cast<double>(total_steps - base_idx - 1);
                const double full_eta = step_eta + rem_steps * est_step_total;
                logger.render_progress_fractional(
                    static_cast<double>(base_idx) + frac,
                    base_idx + 1,
                    total_steps,
                    step_eta,
                    full_eta,
                    cfg.id + " (" + task_id + " " + std::to_string(done_tasks) + "/" + std::to_string(total_tasks) + ")");
            };
        };

        logger.render_progress_fractional(
            static_cast<double>(idx),
            step_num,
            total_steps,
            ema_step_sec,
            ema_step_sec * remaining_steps_before,
            cfg.id + " (starting)");

        if (opts.dry_run) {
            res.server_started = true;
            res.startup_ms = 140.0 + idx * 12.0;
            const double model_mb = static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0);
            const double kv_mult = (cfg.cache_type_k == "q4_0") ? 0.32
                                 : ((cfg.cache_type_k == "q5_1") ? 0.42
                                 : ((cfg.cache_type_k == "q8_0") ? 0.56 : 1.0));
            const double active_kv_mb = cfg.kv_offload
                ? gguf.estimated_kv_cache_mb_per_4k * (cfg.ctx_size / 4096.0) * kv_mult
                : 48.0;
            res.peak_memory_mb = model_mb + active_kv_mb + 180.0;
            res.test_results = run_dry_evaluation(cfg, hw, gguf, logger, make_task_cb(idx));
        } else {
            // Live execution against real llama-server binary
            int pipefd[2]{-1, -1};
            if (::pipe(pipefd) != 0) {
                pipefd[0] = pipefd[1] = -1;
            }

            pid_t pid = ::fork();
            if (pid == 0) {
                // Child process
                if (pipefd[0] >= 0) ::close(pipefd[0]);
                if (pipefd[1] >= 0) {
                    ::dup2(pipefd[1], STDOUT_FILENO);
                    ::dup2(pipefd[1], STDERR_FILENO);
                    ::close(pipefd[1]);
                }
                std::vector<char*> c_args;
                c_args.push_back(const_cast<char*>(opts.llama_server_bin.c_str()));
                for (const auto& a : server_args) {
                    c_args.push_back(const_cast<char*>(a.c_str()));
                }
                c_args.push_back(nullptr);
                ::execvp(opts.llama_server_bin.c_str(), c_args.data());
                ::_exit(127);
            }

            if (pipefd[1] >= 0) ::close(pipefd[1]);
            if (pipefd[0] >= 0) {
                int flags = ::fcntl(pipefd[0], F_GETFL, 0);
                ::fcntl(pipefd[0], F_SETFL, flags | O_NONBLOCK);
            }

            if (pid < 0) {
                res.failure_reason = "Failed to fork llama-server process";
                logger.error(res.failure_reason);
            } else {
                std::string server_log_tail;
                auto drain_server_pipe = [&]() {
                    if (pipefd[0] < 0) return;
                    char buf[1024];
                    ssize_t r = 0;
                    while ((r = ::read(pipefd[0], buf, sizeof(buf) - 1)) > 0) {
                        buf[r] = '\0';
                        server_log_tail.append(buf, static_cast<size_t>(r));
                        if (server_log_tail.size() > 4096) {
                            server_log_tail.erase(0, server_log_tail.size() - 4096);
                        }
                        logger.trace(std::string("[llama-server] ") + buf);
                    }
                };

                // Wait for /health == 200
                const auto boot_t0 = std::chrono::steady_clock::now();
                bool ready = false;
                while (true) {
                    drain_server_pipe();
                    if (should_stop && should_stop()) {
                        interrupted = true;
                        res.failure_reason = "Interrupted by stop signal during startup";
                        break;
                    }
                    int wstatus = 0;
                    pid_t exited = ::waitpid(pid, &wstatus, WNOHANG);
                    if (exited == pid) {
                        res.failure_reason = "llama-server exited prematurely during startup";
                        break;
                    }
                    HttpResponse h = http_get(opts.host, opts.port, "/health", 2);
                    if (h.connected && h.status_code == 200) {
                        ready = true;
                        break;
                    }
                    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - boot_t0).count();
                    if (elapsed_s > static_cast<double>(opts.timeout_sec)) {
                        res.failure_reason = "Timed out waiting for llama-server /health";
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }

                drain_server_pipe();

                if (ready && !interrupted) {
                    res.server_started = true;
                    res.startup_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - boot_t0).count();
                    logger.debug("llama-server healthy in " + std::to_string(static_cast<long>(res.startup_ms)) + " ms");

                    logger.render_progress_fractional(
                        static_cast<double>(idx) + 0.1,
                        step_num,
                        total_steps,
                        std::max(0.0, ema_step_sec - (res.startup_ms / 1000.0)),
                        ema_step_sec * remaining_steps_before,
                        cfg.id + " (evaluating unit tests)");

                    res.test_results = run_live_evaluation(opts.host, opts.port, cfg, caps, opts.timeout_sec, app_cfg, logger, make_task_cb(idx));
                    drain_server_pipe();
                    res.peak_memory_mb = read_proc_vm_hwm_mb(pid);
                    if (should_stop && should_stop()) {
                        interrupted = true;
                    }
                } else if (!interrupted) {
                    if (!server_log_tail.empty()) {
                        std::istringstream iss(server_log_tail);
                        std::string line, last_nonempty;
                        while (std::getline(iss, line)) {
                            if (line.find_first_not_of(" \t\r\n") != std::string::npos) {
                                last_nonempty = line;
                            }
                        }
                        if (!last_nonempty.empty()) {
                            res.failure_reason += " (" + last_nonempty.substr(0, 160) + ")";
                        }
                        logger.debug("llama-server failure log tail for " + cfg.id + ":\n" + server_log_tail);
                    }
                    logger.warn("Probe failed: " + res.failure_reason);
                }

                // Graceful shutdown
                ::kill(pid, SIGTERM);
                bool reaped = false;
                for (int w = 0; w < 30; ++w) {
                    int st = 0;
                    if (::waitpid(pid, &st, WNOHANG) == pid) {
                        reaped = true;
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
                if (!reaped) {
                    ::kill(pid, SIGKILL);
                    int st = 0;
                    ::waitpid(pid, &st, 0);
                }
                drain_server_pipe();
            }
            if (pipefd[0] >= 0) ::close(pipefd[0]);
        }

        if (interrupted || (should_stop && should_stop())) {
            interrupted = true;
            logger.warn("Probe [" + cfg.id + "] interrupted before completion; not recording incomplete probe.");
            break;
        }

        // Aggregate q-bench task points, unit assertions & timings
        int passed_tasks = 0;
        double sum_earned = 0.0, sum_max = 0.0;
        double sum_ttft = 0.0, sum_pp = 0.0, sum_tg = 0.0;
        for (const auto& tr : res.test_results) {
            sum_earned += tr.earned_points;
            sum_max += tr.max_points;
            if (tr.passed) ++passed_tasks;
            sum_ttft += tr.ttft_ms;
            sum_pp += tr.prompt_tok_s;
            sum_tg += tr.eval_tok_s;
        }
        res.tests_total = static_cast<int>(res.test_results.size());
        res.tests_passed = passed_tasks;
        res.earned_points = sum_earned;
        res.max_points = sum_max > 0.0 ? sum_max : 135.0;
        res.quality_score = (res.max_points > 0.0) ? (sum_earned / res.max_points) : 0.0;
        if (!res.test_results.empty()) {
            const double n = static_cast<double>(res.test_results.size());
            res.avg_ttft_ms = sum_ttft / n;
            res.avg_prompt_tok_s = sum_pp / n;
            res.avg_eval_tok_s = sum_tg / n;
        }
        res.efficiency_score = compute_efficiency_score(res, opts.goal, app_cfg);

        const auto step_t1 = std::chrono::steady_clock::now();
        res.duration_sec = std::chrono::duration<double>(step_t1 - step_t0).count();

        if (idx == 0) {
            ema_step_sec = res.duration_sec;
        } else {
            ema_step_sec = 0.45 * res.duration_sec + 0.55 * ema_step_sec;
        }

        const double remaining_after = static_cast<double>(total_steps - step_num);
        const double step_eta_next = remaining_after > 0 ? ema_step_sec : 0.0;
        const double total_eta_next = ema_step_sec * remaining_after;

        std::ostringstream summary;
        summary.precision(1);
        summary << std::fixed;
        summary << "Completed " << cfg.id << " in " << res.duration_sec << "s | "
                << "q-bench " << res.earned_points << "/" << res.max_points << " pts ("
                << static_cast<int>(std::llround(res.quality_score * 100.0)) << "%, "
                << res.tests_passed << "/" << res.tests_total << " tasks) | "
                << "Gen " << res.avg_eval_tok_s << " tok/s | "
                << "Prompt " << res.avg_prompt_tok_s << " tok/s | "
                << "TTFT " << res.avg_ttft_ms << " ms | "
                << "Score " << res.efficiency_score;
        if (res.tests_passed == res.tests_total && res.server_started) {
            logger.ok(summary.str());
        } else {
            logger.warn(summary.str());
        }

        results.push_back(std::move(res));

        if (on_step_saved) {
            const std::string step_status = (step_num < total_steps) ? "partial" : "completed";
            on_step_saved(results, total_elapsed_now(), step_status, total_steps);
            logger.debug("Saved incremental checkpoint/report progress (" +
                         std::to_string(results.size()) + "/" + std::to_string(total_steps) +
                         " probes) to " + opts.active_report_dir);
        }

        logger.render_progress(step_num, total_steps, step_eta_next, total_eta_next,
                               remaining_after > 0 ? "Advancing to next probe" : "All probes complete");
    }

    if (interrupted && on_step_saved) {
        on_step_saved(results, total_elapsed_now(), "interrupted", total_steps);
    }

    logger.clear_progress_line();
    return results;
}

} // namespace llama_opt
