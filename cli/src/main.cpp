#include "config.hpp"
#include "evaluator.hpp"
#include "gguf.hpp"
#include "hardware.hpp"
#include "logger.hpp"
#include "optimizer.hpp"
#include "reporter.hpp"
#include "types.hpp"

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_set>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

constexpr const char* kVersion = "1.1.0";

void print_help() {
    std::cout <<
R"(llama-opt v)" << kVersion << R"( — High-speed C++20 optimizer for llama.cpp llama-server (code generation)

USAGE:
  llama-opt --model <path.gguf> [OPTIONS]
  llama-opt --resume <report_dir> [OPTIONS]
  llama-opt --scan-models <dir> [--config <llama-opt.config.json>]

REQUIRED (for optimization runs):
  -m, --model <path>          Path or filename (relative to --models-dir) of GGUF model
      --resume <report_dir>   Resume a partial/interrupted run from its report directory

OPTIONS:
      --config <path>         Path to llama-opt.config.json (auto-discovered if omitted)
      --models-dir <dir>      Directory prefix for relative GGUF model/aux paths
      --scan-models <dir>     Scan directory for GGUF models + auxiliaries, emit JSON, and exit
  -b, --llama-server <bin>    Path or binary name for llama-server (default from config)
      --host <addr>           Bind host for probing (default from config)
  -p, --port <port>           Bind port for probing (default from config)
  -c, --ctx-size <tokens>     Target context window size (default from config)
  -n, --max-probes <count>    Maximum candidate configurations to evaluate (1..12)
  -t, --threads <count>       Force decode thread count instead of auto-sweeping
      --timeout <sec>         Server startup & request timeout in seconds
  -g, --goal <mode>           Objective: balanced | throughput | latency | quality
  -f, --format <fmt>          Config output format: both | json | yaml
  -o, --output-dir <dir>      Parent directory for timestamped report folder (default: ./reports)
      --mmproj <path>         Override discovered vision projector GGUF path
      --use-mmproj / --no-mmproj   Enable or disable vision projector (--mmproj) in probes
      --draft-model <path>    Override discovered external draft GGUF path
      --use-draft / --no-draft     Enable or disable external draft (-md) in probes
      --lora <path>           Override discovered LoRA adapter GGUF path
      --use-lora / --no-lora       Enable or disable LoRA adapter (--lora) in probes
      --use-mtp / --no-mtp         Enable or disable embedded MTP (--spec-type draft-mtp)
      --dry-run               Run real hardware discovery + unit-test verifier with simulated inference
  -v, --verbose [level]       Verbosity 0..3 (or repeat -v / -vv / -vvv)
      --quiet                 Equivalent to --verbose 0
      --no-color              Disable ANSI color escapes in logs
      --no-progress           Disable global progress bar updates
  -h, --help                  Show this help text
      --version               Print version and exit
)";
}

volatile std::sig_atomic_t g_stop_requested = 0;

void handle_stop_signal(int /*sig*/) {
    g_stop_requested = 1;
}

bool is_executable_available(const std::string& bin) {
    if (bin.empty()) return false;
    std::error_code ec;
    if (bin.find('/') != std::string::npos) {
        fs::path p(bin);
        return fs::exists(p, ec) && !fs::is_directory(p, ec) && ::access(p.c_str(), X_OK) == 0;
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::istringstream iss(path_env);
    std::string dir;
    while (std::getline(iss, dir, ':')) {
        if (dir.empty()) continue;
        fs::path cand = fs::path(dir) / bin;
        if (fs::exists(cand, ec) && !fs::is_directory(cand, ec) && ::access(cand.c_str(), X_OK) == 0) {
            return true;
        }
    }
    return false;
}

std::string resolve_under_models_dir(const std::string& models_dir, const std::string& raw_path) {
    if (raw_path.empty() || models_dir.empty()) return raw_path;
    fs::path p(raw_path);
    if (p.is_absolute()) return raw_path;
    return (fs::path(models_dir) / p).lexically_normal().string();
}

bool parse_int_val(const std::string& flag, const std::string& raw, int& out, std::string& err) {
    try {
        size_t idx = 0;
        long val = std::stol(raw, &idx, 10);
        if (idx != raw.size()) {
            err = "Invalid integer value for " + flag + ": " + raw;
            return false;
        }
        out = static_cast<int>(val);
        return true;
    } catch (...) {
        err = "Invalid integer value for " + flag + ": " + raw;
        return false;
    }
}

void apply_app_config_defaults(const AppConfig& cfg, CliOptions& opts) {
    opts.models_dir = cfg.models_dir;
    opts.output_base_dir = cfg.reports_dir.empty() ? "./reports" : cfg.reports_dir;
    opts.llama_server_bin = cfg.llama_server_bin.empty() ? "llama-server" : cfg.llama_server_bin;
    opts.host = cfg.default_host.empty() ? "127.0.0.1" : cfg.default_host;
    opts.port = cfg.default_port > 0 ? cfg.default_port : 18080;
    opts.ctx_size = cfg.default_ctx_size >= 128 ? cfg.default_ctx_size : 8192;
    opts.max_probes = std::max(1, std::min(12, cfg.default_max_probes));
    opts.timeout_sec = std::max(5, cfg.default_timeout_sec);
    if (cfg.default_goal == "throughput") opts.goal = OptimizationGoal::Throughput;
    else if (cfg.default_goal == "latency") opts.goal = OptimizationGoal::Latency;
    else if (cfg.default_goal == "quality") opts.goal = OptimizationGoal::Quality;
    else opts.goal = OptimizationGoal::Balanced;

    if (cfg.default_format == "json") opts.format = ConfigFormat::Json;
    else if (cfg.default_format == "yaml") opts.format = ConfigFormat::Yaml;
    else opts.format = ConfigFormat::Both;

    int v = std::max(0, std::min(3, cfg.default_verbosity));
    opts.verbosity = static_cast<Verbosity>(v);
}

std::string prescan_config_flag(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--config") {
            return argv[i + 1];
        }
    }
    return "";
}

bool parse_args(int argc, char** argv, const AppConfig& app_cfg, CliOptions& opts, std::string& err) {
    std::unordered_set<std::string> seen_opts;
    bool verbosity_locked = false;

    auto claim_opt = [&](const std::string& key, const std::string& flag) -> bool {
        if (!seen_opts.insert(key).second) {
            err = "Duplicate argument: " + flag + " (already specified)";
            return false;
        }
        opts.explicit_flags.insert(key);
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        opts.raw_args.push_back(arg);

        auto need_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                err = "Missing value for option: " + flag;
                return "";
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            opts.show_help = true;
            return true;
        } else if (arg == "--version") {
            opts.show_version = true;
            return true;
        } else if (arg == "--config") {
            if (!claim_opt("config", arg)) return false;
            opts.config_path = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--models-dir") {
            if (!claim_opt("models-dir", arg)) return false;
            opts.models_dir = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--scan-models") {
            if (!claim_opt("scan-models", arg)) return false;
            opts.scan_models_dir = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "-m" || arg == "--model") {
            if (!claim_opt("model", arg)) return false;
            opts.model_path = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "-b" || arg == "--llama-server") {
            if (!claim_opt("llama-server", arg)) return false;
            opts.llama_server_bin = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--host") {
            if (!claim_opt("host", arg)) return false;
            opts.host = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "-p" || arg == "--port") {
            if (!claim_opt("port", arg)) return false;
            std::string raw = need_val(arg);
            if (!err.empty()) return false;
            int v = 0;
            if (!parse_int_val(arg, raw, v, err) || v < 1 || v > 65535) {
                if (err.empty()) err = "Port out of range (1..65535): " + raw;
                return false;
            }
            opts.port = v;
        } else if (arg == "-c" || arg == "--ctx-size") {
            if (!claim_opt("ctx-size", arg)) return false;
            std::string raw = need_val(arg);
            if (!err.empty()) return false;
            int v = 0;
            if (!parse_int_val(arg, raw, v, err) || v < 128) {
                if (err.empty()) err = "Invalid --ctx-size (must be >= 128): " + raw;
                return false;
            }
            opts.ctx_size = v;
        } else if (arg == "-n" || arg == "--max-probes") {
            if (!claim_opt("max-probes", arg)) return false;
            std::string raw = need_val(arg);
            if (!err.empty()) return false;
            int v = 0;
            if (!parse_int_val(arg, raw, v, err)) return false;
            opts.max_probes = std::max(1, std::min(12, v));
        } else if (arg == "-t" || arg == "--threads") {
            if (!claim_opt("threads", arg)) return false;
            std::string raw = need_val(arg);
            if (!err.empty()) return false;
            int v = 0;
            if (!parse_int_val(arg, raw, v, err)) return false;
            opts.forced_threads = std::max(1, v);
        } else if (arg == "--timeout") {
            if (!claim_opt("timeout", arg)) return false;
            std::string raw = need_val(arg);
            if (!err.empty()) return false;
            int v = 0;
            if (!parse_int_val(arg, raw, v, err)) return false;
            opts.timeout_sec = std::max(5, v);
        } else if (arg == "-o" || arg == "--output-dir") {
            if (!claim_opt("output-dir", arg)) return false;
            opts.output_base_dir = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--resume") {
            if (!claim_opt("resume", arg)) return false;
            opts.resume_dir = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--mmproj") {
            if (!claim_opt("mmproj", arg)) return false;
            opts.mmproj_override = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--use-mmproj") {
            if (!claim_opt("toggle-mmproj", arg)) return false;
            opts.enable_mmproj = true;
        } else if (arg == "--no-mmproj") {
            if (!claim_opt("toggle-mmproj", arg)) return false;
            opts.enable_mmproj = false;
        } else if (arg == "-md" || arg == "--draft-model") {
            if (!claim_opt("draft-model", arg)) return false;
            opts.draft_override = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--use-draft") {
            if (!claim_opt("toggle-draft", arg)) return false;
            opts.enable_draft = true;
        } else if (arg == "--no-draft") {
            if (!claim_opt("toggle-draft", arg)) return false;
            opts.enable_draft = false;
        } else if (arg == "--lora") {
            if (!claim_opt("lora", arg)) return false;
            opts.lora_override = need_val(arg);
            if (!err.empty()) return false;
        } else if (arg == "--use-lora") {
            if (!claim_opt("toggle-lora", arg)) return false;
            opts.enable_lora = true;
        } else if (arg == "--no-lora") {
            if (!claim_opt("toggle-lora", arg)) return false;
            opts.enable_lora = false;
        } else if (arg == "--use-mtp") {
            if (!claim_opt("toggle-mtp", arg)) return false;
            opts.enable_mtp = true;
        } else if (arg == "--no-mtp") {
            if (!claim_opt("toggle-mtp", arg)) return false;
            opts.enable_mtp = false;
        } else if (arg == "-g" || arg == "--goal") {
            if (!claim_opt("goal", arg)) return false;
            std::string g = need_val(arg);
            if (!err.empty()) return false;
            if (g == "balanced") opts.goal = OptimizationGoal::Balanced;
            else if (g == "throughput") opts.goal = OptimizationGoal::Throughput;
            else if (g == "latency") opts.goal = OptimizationGoal::Latency;
            else if (g == "quality") opts.goal = OptimizationGoal::Quality;
            else {
                err = "Invalid --goal value: " + g;
                return false;
            }
        } else if (arg == "-f" || arg == "--format") {
            if (!claim_opt("format", arg)) return false;
            std::string f = need_val(arg);
            if (!err.empty()) return false;
            if (f == "both") opts.format = ConfigFormat::Both;
            else if (f == "json") opts.format = ConfigFormat::Json;
            else if (f == "yaml") opts.format = ConfigFormat::Yaml;
            else {
                err = "Invalid --format value: " + f;
                return false;
            }
        } else if (arg == "--dry-run") {
            if (!claim_opt("dry-run", arg)) return false;
            opts.dry_run = true;
        } else if (arg == "--no-color") {
            if (!claim_opt("no-color", arg)) return false;
            opts.no_color = true;
        } else if (arg == "--no-progress") {
            if (!claim_opt("no-progress", arg)) return false;
            opts.no_progress = true;
        } else if (arg == "--quiet") {
            if (verbosity_locked || seen_opts.count("verbose-flag") > 0) {
                err = "Duplicate or conflicting verbosity argument: " + arg;
                return false;
            }
            verbosity_locked = true;
            opts.verbosity = Verbosity::Quiet;
        } else if (arg == "-vvv") {
            if (verbosity_locked || seen_opts.count("verbose-flag") > 0) {
                err = "Duplicate verbosity argument: " + arg;
                return false;
            }
            verbosity_locked = true;
            opts.verbosity = Verbosity::Trace;
        } else if (arg == "-vv") {
            if (verbosity_locked || seen_opts.count("verbose-flag") > 0) {
                err = "Duplicate verbosity argument: " + arg;
                return false;
            }
            verbosity_locked = true;
            opts.verbosity = Verbosity::Detailed;
        } else if (arg == "-v" || arg == "--verbose") {
            if (verbosity_locked) {
                err = "Duplicate or conflicting verbosity argument: " + arg;
                return false;
            }
            if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '3' && argv[i + 1][1] == '\0') {
                if (seen_opts.count("verbose-flag") > 0) {
                    err = "Duplicate verbosity argument: " + arg;
                    return false;
                }
                int lvl = std::stoi(argv[++i]);
                opts.verbosity = static_cast<Verbosity>(lvl);
                verbosity_locked = true;
            } else {
                seen_opts.insert("verbose-flag");
                int cur = static_cast<int>(opts.verbosity);
                opts.verbosity = static_cast<Verbosity>(std::min(3, cur + 1));
            }
        } else {
            err = "Unknown argument: " + arg;
            return false;
        }
    }

    if (!opts.scan_models_dir.empty()) {
        return true;
    }

    if (opts.model_path.empty() && opts.resume_dir.empty()) {
        if (opts.dry_run) {
            opts.model_path = !app_cfg.model_presets.empty()
                ? app_cfg.model_presets[0]
                : "model.gguf";
        } else {
            err = "Missing required --model <path.gguf> or --resume <report_dir> argument";
            return false;
        }
    }

    if (!opts.model_path.empty()) {
        opts.model_path = resolve_under_models_dir(opts.models_dir, opts.model_path);
    }
    opts.mmproj_override = resolve_under_models_dir(opts.models_dir, opts.mmproj_override);
    opts.draft_override = resolve_under_models_dir(opts.models_dir, opts.draft_override);
    opts.lora_override = resolve_under_models_dir(opts.models_dir, opts.lora_override);
    return true;
}

void apply_checkpoint_to_options(const CheckpointData& cp, CliOptions& opts) {
    auto has_flag = [&](const std::string& k) { return opts.explicit_flags.count(k) > 0; };
    if (!has_flag("models-dir") && !cp.models_dir.empty()) opts.models_dir = cp.models_dir;
    if (!has_flag("model") && !cp.model_path.empty()) opts.model_path = cp.model_path;
    if (!has_flag("llama-server") && !cp.llama_server_bin.empty()) opts.llama_server_bin = cp.llama_server_bin;
    if (!has_flag("host") && !cp.host.empty()) opts.host = cp.host;
    if (!has_flag("port") && cp.port > 0) opts.port = cp.port;
    if (!has_flag("ctx-size") && cp.ctx_size >= 128) opts.ctx_size = cp.ctx_size;
    if (!has_flag("max-probes") && cp.max_probes >= 1) opts.max_probes = std::max(1, std::min(12, cp.max_probes));
    if (!has_flag("timeout") && cp.timeout_sec >= 5) opts.timeout_sec = cp.timeout_sec;
    if (!has_flag("threads")) opts.forced_threads = cp.forced_threads;
    if (!has_flag("goal")) opts.goal = cp.goal;
    if (!has_flag("format")) opts.format = cp.format;
    if (!has_flag("dry-run")) opts.dry_run = cp.dry_run;
    if (!has_flag("toggle-mmproj")) opts.enable_mmproj = cp.enable_mmproj;
    if (!has_flag("toggle-draft")) opts.enable_draft = cp.enable_draft;
    if (!has_flag("toggle-lora")) opts.enable_lora = cp.enable_lora;
    if (!has_flag("toggle-mtp")) opts.enable_mtp = cp.enable_mtp;
    if (!has_flag("mmproj") && !cp.mmproj_override.empty()) opts.mmproj_override = cp.mmproj_override;
    if (!has_flag("draft-model") && !cp.draft_override.empty()) opts.draft_override = cp.draft_override;
    if (!has_flag("lora") && !cp.lora_override.empty()) opts.lora_override = cp.lora_override;

    opts.model_path = resolve_under_models_dir(opts.models_dir, opts.model_path);
    opts.mmproj_override = resolve_under_models_dir(opts.models_dir, opts.mmproj_override);
    opts.draft_override = resolve_under_models_dir(opts.models_dir, opts.draft_override);
    opts.lora_override = resolve_under_models_dir(opts.models_dir, opts.lora_override);
}

std::string format_goal(OptimizationGoal g) {
    switch (g) {
        case OptimizationGoal::Throughput: return "throughput";
        case OptimizationGoal::Latency: return "latency";
        case OptimizationGoal::Quality: return "quality";
        case OptimizationGoal::Balanced: return "balanced";
    }
    return "balanced";
}

std::string format_fmt(ConfigFormat f) {
    switch (f) {
        case ConfigFormat::Json: return "json";
        case ConfigFormat::Yaml: return "yaml";
        case ConfigFormat::Both: return "both";
    }
    return "both";
}

} // namespace

} // namespace llama_opt

int main(int argc, char** argv) {
    using namespace llama_opt;

    Logger bootstrap_logger(Verbosity::Quiet, false, false);
    const std::string cfg_hint = prescan_config_flag(argc, argv);
    AppConfig app_cfg = load_app_config(cfg_hint, argc > 0 ? argv[0] : "", bootstrap_logger);

    CliOptions opts;
    apply_app_config_defaults(app_cfg, opts);

    std::string parse_err;
    if (!parse_args(argc, argv, app_cfg, opts, parse_err)) {
        std::cerr << "Error: " << parse_err << "\nRun 'llama-opt --help' for usage.\n";
        return 2;
    }
    if (opts.show_help) {
        print_help();
        return 0;
    }
    if (opts.show_version) {
        std::cout << "llama-opt " << kVersion << "\n";
        return 0;
    }

    if (!opts.models_dir.empty()) {
        app_cfg.models_dir = opts.models_dir;
    }

    if (!opts.scan_models_dir.empty()) {
        Logger quiet_logger(Verbosity::Quiet, false, false);
        std::cout << scan_models_directory_json(opts.scan_models_dir, app_cfg, quiet_logger) << "\n";
        return 0;
    }

    const bool env_no_color = (std::getenv("NO_COLOR") != nullptr);
    Logger logger(opts.verbosity, !opts.no_color && !env_no_color, !opts.no_progress);
    const auto global_t0 = std::chrono::steady_clock::now();

    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);

    CheckpointData checkpoint;
    const CheckpointData* checkpoint_ptr = nullptr;
    if (!opts.resume_dir.empty()) {
        checkpoint = load_checkpoint_json(opts.resume_dir, logger);
        if (!checkpoint.valid) {
            return 1;
        }
        apply_checkpoint_to_options(checkpoint, opts);
        opts.active_report_dir = checkpoint.report_dir.empty() ? opts.resume_dir : checkpoint.report_dir;
        checkpoint_ptr = &checkpoint;
    } else {
        opts.active_report_dir = allocate_report_dir(opts, app_cfg, logger);
    }

    if (!opts.active_report_dir.empty()) {
        const std::string log_path = (fs::path(opts.active_report_dir) / "llama-opt.log").string();
        if (logger.set_log_file(log_path, !opts.resume_dir.empty())) {
            if (!opts.resume_dir.empty()) {
                logger.info("=== RESUME RUN from " + opts.active_report_dir + " (" +
                            std::to_string(checkpoint.completed_probes.size()) + " completed probes loaded) ===");
            } else {
                logger.debug("Full persistent log file opened: " + log_path);
            }
        } else {
            logger.warn("Could not open log file: " + log_path);
        }
    }

    std::vector<ProbeResult> results_so_far = checkpoint.completed_probes;
    try {
        if (app_cfg.loaded_from_file) {
            logger.debug("Loaded configuration from: " + app_cfg.source_path);
        }

        // Log parsed CLI arguments
        std::ostringstream arg_summary;
        arg_summary << "CLI Arguments: model=" << opts.model_path
                    << ", llama_server=" << opts.llama_server_bin
                    << ", endpoint=" << opts.host << ":" << opts.port
                    << ", ctx=" << opts.ctx_size
                    << ", max_probes=" << opts.max_probes
                    << ", goal=" << format_goal(opts.goal)
                    << ", format=" << format_fmt(opts.format)
                    << ", report_dir=" << opts.active_report_dir
                    << ", dry_run=" << (opts.dry_run ? "true" : "false")
                    << ", verbosity=" << static_cast<int>(opts.verbosity);
        if (!opts.resume_dir.empty()) arg_summary << ", resumed=true";
        if (!opts.models_dir.empty()) arg_summary << ", models_dir=" << opts.models_dir;
        if (opts.forced_threads > 0) arg_summary << ", forced_threads=" << opts.forced_threads;
        arg_summary << ", aux(mmproj=" << (opts.enable_mmproj ? "on" : "off")
                    << ", draft=" << (opts.enable_draft ? "on" : "off")
                    << ", mtp=" << (opts.enable_mtp ? "on" : "off")
                    << ", lora=" << (opts.enable_lora ? "on" : "off") << ")";
        logger.info(arg_summary.str());

        if (!is_executable_available("node")) {
            logger.error("Could not find 'node' (Node.js) in PATH, which is required by the q-bench ES module sandbox.");
            return 1;
        }

        if (!opts.dry_run) {
            if (!is_executable_available(opts.llama_server_bin)) {
                logger.error("Could not find executable '" + opts.llama_server_bin +
                             "'. Pass --llama-server <path> or use --dry-run.");
                return 1;
            }
        }

        // Macro Stage 1: Hardware Auto-Discovery
        logger.step("Phase 1/4: Auto-discovering host CPU, SIMD, cache hierarchy, RAM, and GPU accelerators...");
        const HardwareProfile hw = discover_hardware(app_cfg, logger);
        logger.ok("Hardware: " + format_hardware_summary(hw));
        const ServerCapabilities caps = discover_server_capabilities(opts.llama_server_bin, opts.dry_run, logger);

        // Macro Stage 2: GGUF Model Inspection + Auxiliary Discovery
        logger.step("Phase 2/4: Inspecting GGUF model header, embedded MTP heads & companion auxiliaries...");
        GgufMetadata gguf = inspect_gguf(opts.model_path, opts.dry_run, app_cfg, logger);
        if (!gguf.valid_file) {
            return 1;
        }
        gguf.aux = discover_model_auxiliaries(opts.model_path, gguf, opts.dry_run, app_cfg, logger);

        const ModelRegime regime = classify_model_regime(hw, gguf, opts.ctx_size, app_cfg);
        {
            std::ostringstream gm;
            gm.precision(1);
            gm << std::fixed;
            gm << "Model: " << gguf.model_name << " | Arch: " << gguf.architecture
               << " | Quant: " << gguf.quant_type
               << (gguf.is_moe ? (" (MoE " + std::to_string(gguf.expert_count) + "E)") : " (Dense)")
               << " | Layers: " << gguf.block_count
               << " | Heads: " << gguf.head_count << "/" << gguf.head_count_kv
               << " | Size: " << (static_cast<double>(gguf.file_size_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GB"
               << " | KV/4K: " << gguf.estimated_kv_cache_mb_per_4k << " MB"
               << " | Regime: " << regime_to_string(regime);
            logger.ok(gm.str());
        }
        {
            std::ostringstream am;
            am << "Auxiliaries: Embedded MTP="
               << (gguf.aux.has_embedded_mtp ? ("yes(" + std::to_string(gguf.aux.nextn_predict_layers) + ")") : "no")
               << (opts.enable_mtp ? "" : " [disabled]")
               << " | Vision mmproj=" << (!opts.mmproj_override.empty()
                                         ? opts.mmproj_override
                                         : (gguf.aux.discovered_mmproj.empty() ? "none" : fs::path(gguf.aux.discovered_mmproj).filename().string()))
               << (opts.enable_mmproj ? "" : " [disabled]")
               << " | Draft=" << (!opts.draft_override.empty()
                                  ? opts.draft_override
                                  : (gguf.aux.discovered_draft.empty() ? "none" : fs::path(gguf.aux.discovered_draft).filename().string()))
               << (opts.enable_draft ? "" : " [disabled]")
               << " | LoRA=" << (!opts.lora_override.empty()
                                 ? opts.lora_override
                                 : (gguf.aux.discovered_loras.empty() ? "none" : fs::path(gguf.aux.discovered_loras[0]).filename().string()))
               << (opts.enable_lora ? "" : " [disabled]");
            logger.info(am.str());
        }

        // Macro Stage 3: Parameter Probe Matrix + Unit Test Suite (with per-step incremental saves)
        logger.step("Phase 3/4: Benchmarking candidate llama-server flags against code-generation unit tests...");
        int last_total_steps = opts.max_probes;
        auto on_step_saved = [&](const std::vector<ProbeResult>& step_results,
                                 double elapsed_sec,
                                 const std::string& step_status,
                                 int total_steps) {
            results_so_far = step_results;
            last_total_steps = total_steps;
            write_report_bundle(opts, hw, gguf, caps, app_cfg, step_results, elapsed_sec,
                                logger, step_status, total_steps);
        };
        auto should_stop = []() -> bool {
            return g_stop_requested != 0;
        };

        const std::vector<ProbeResult> results = run_optimization_pipeline(
            opts, hw, gguf, caps, app_cfg, logger, checkpoint_ptr, on_step_saved, should_stop);

        const double run_elapsed_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - global_t0).count();
        const double total_elapsed_sec =
            (checkpoint_ptr ? checkpoint_ptr->elapsed_sec : 0.0) + run_elapsed_sec;

        const bool was_interrupted = (g_stop_requested != 0);
        const std::string final_status = was_interrupted ? "interrupted" : "completed";

        // Macro Stage 4: Final Report & Checkpoint
        logger.step(was_interrupted
            ? "Phase 4/4: Writing interrupted partial report bundle..."
            : "Phase 4/4: Writing timestamped JSON/YAML config and Markdown rationale report...");
        const ReportArtifacts art = write_report_bundle(
            opts, hw, gguf, caps, app_cfg, results, total_elapsed_sec,
            logger, final_status, last_total_steps);

        if (art.report_dir.empty()) {
            logger.error("Failed to generate report bundle.");
            return 1;
        }
        if (art.best_probe) {
            const auto& best = *art.best_probe;
            std::ostringstream winner;
            winner.precision(1);
            winner << std::fixed;
            winner << (was_interrupted ? "Best Partial Configuration: " : "Optimal Configuration: ")
                   << best.config.id
                   << " | q-bench: " << best.earned_points << "/" << best.max_points << " pts ("
                   << best.tests_passed << "/" << best.tests_total << " tasks)"
                   << " | Gen: " << best.avg_eval_tok_s << " tok/s"
                   << " | Prompt: " << best.avg_prompt_tok_s << " tok/s"
                   << " | TTFT: " << best.avg_ttft_ms << " ms"
                   << " | Score: " << best.efficiency_score;
            logger.ok(winner.str());
        } else {
            logger.warn("Run ended before any probe completed; checkpoint & log saved for resume.");
        }
        logger.info("Report folder: " + art.report_dir);
        if (!art.json_path.empty()) logger.info("  JSON config : " + art.json_path);
        if (!art.yaml_path.empty()) logger.info("  YAML config : " + art.yaml_path);
        if (!art.markdown_path.empty()) logger.info("  Markdown doc: " + art.markdown_path);
        if (!art.script_path.empty()) logger.info("  Launch script: " + art.script_path);
        if (!art.log_path.empty()) logger.info("  Full log    : " + art.log_path);
        logger.ok((was_interrupted ? "Saved partial run (" : "Finished entire optimization run in ") +
                  Logger::format_duration(total_elapsed_sec) + (was_interrupted ? ")" : ""));

        return was_interrupted ? 130 : 0;
    } catch (const std::exception& ex) {
        logger.error(std::string("Unhandled exception: ") + ex.what());
        const double run_elapsed_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - global_t0).count();
        write_checkpoint_json(
            opts.active_report_dir,
            opts,
            results_so_far,
            (checkpoint_ptr ? checkpoint_ptr->elapsed_sec : 0.0) + run_elapsed_sec,
            "failed",
            opts.max_probes);
        return 1;
    } catch (...) {
        logger.error("Unhandled unknown exception occurred during optimization.");
        const double run_elapsed_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - global_t0).count();
        write_checkpoint_json(
            opts.active_report_dir,
            opts,
            results_so_far,
            (checkpoint_ptr ? checkpoint_ptr->elapsed_sec : 0.0) + run_elapsed_sec,
            "failed",
            opts.max_probes);
        return 1;
    }
}
