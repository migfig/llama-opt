#include "config.hpp"
#include "evaluator.hpp"
#include "gguf.hpp"
#include "hardware.hpp"
#include "http_client.hpp"
#include "logger.hpp"
#include "optimizer.hpp"
#include "reporter.hpp"

#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_set>

namespace fs = std::filesystem;
using namespace llama_opt;

namespace {

void write_gguf_header_and_kvs(std::ofstream& out,
                               uint64_t tensor_count,
                               uint64_t kv_count) {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    uint32_t version = 3;
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    out.write(reinterpret_cast<const char*>(&tensor_count), sizeof(tensor_count));
    out.write(reinterpret_cast<const char*>(&kv_count), sizeof(kv_count));
}

void write_kv_str(std::ofstream& out, const std::string& k, const std::string& v) {
    uint64_t kl = k.size();
    uint32_t vt = 8; // STRING
    uint64_t vl = v.size();
    out.write(reinterpret_cast<const char*>(&kl), sizeof(kl));
    out.write(k.data(), static_cast<std::streamsize>(kl));
    out.write(reinterpret_cast<const char*>(&vt), sizeof(vt));
    out.write(reinterpret_cast<const char*>(&vl), sizeof(vl));
    out.write(v.data(), static_cast<std::streamsize>(vl));
}

void write_kv_u32(std::ofstream& out, const std::string& k, uint32_t v) {
    uint64_t kl = k.size();
    uint32_t vt = 4; // UINT32
    out.write(reinterpret_cast<const char*>(&kl), sizeof(kl));
    out.write(k.data(), static_cast<std::streamsize>(kl));
    out.write(reinterpret_cast<const char*>(&vt), sizeof(vt));
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

void write_tensor_info(std::ofstream& out, const std::string& name, uint32_t n_dims = 2) {
    uint64_t nl = name.size();
    out.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
    out.write(name.data(), static_cast<std::streamsize>(nl));
    out.write(reinterpret_cast<const char*>(&n_dims), sizeof(n_dims));
    for (uint32_t d = 0; d < n_dims; ++d) {
        uint64_t dim = 64;
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    }
    uint32_t ttype = 1; // F16
    uint64_t offset = 0;
    out.write(reinterpret_cast<const char*>(&ttype), sizeof(ttype));
    out.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
}

void write_synthetic_gguf_v3(const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    write_gguf_header_and_kvs(out, 2, 3);
    write_kv_str(out, "general.architecture", "qwen2");
    write_kv_str(out, "general.name", "Qwen2.5-Coder-7B-Test");
    write_kv_u32(out, "qwen2.block_count", 28);
    write_tensor_info(out, "token_embd.weight");
    write_tensor_info(out, "blk.0.attn_q.weight");
}

void write_synthetic_mtp_gguf(const std::string& path, uint32_t pad_bytes = 0) {
    std::ofstream out(path, std::ios::binary);
    write_gguf_header_and_kvs(out, 2, 4);
    write_kv_str(out, "general.architecture", "qwen35moe");
    write_kv_str(out, "general.name", "Qwen3.6-35B-A3B-Test");
    write_kv_u32(out, "qwen35moe.block_count", 41);
    write_kv_u32(out, "qwen35moe.nextn_predict_layers", 1);
    write_tensor_info(out, "blk.0.attn_q.weight");
    write_tensor_info(out, "blk.40.nextn.eh_proj.weight");
    if (pad_bytes > 0) {
        std::string zeros(pad_bytes, '\0');
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
}

void write_synthetic_aux_gguf(const std::string& path, const std::string& role, uint32_t pad_bytes = 0) {
    std::ofstream out(path, std::ios::binary);
    if (role == "mmproj") {
        write_gguf_header_and_kvs(out, 1, 2);
        write_kv_str(out, "general.architecture", "clip");
        write_kv_str(out, "clip.projector_type", "mlp");
        write_tensor_info(out, "v.patch_embd.weight");
    } else if (role == "lora") {
        write_gguf_header_and_kvs(out, 1, 2);
        write_kv_str(out, "general.type", "adapter");
        write_kv_str(out, "adapter.type", "lora");
        write_tensor_info(out, "blk.0.attn_q.weight.lora_a");
    } else {
        write_gguf_header_and_kvs(out, 1, 3);
        write_kv_str(out, "general.architecture", "qwen35moe");
        write_kv_str(out, "general.name", "Qwen3.6-0.5B-Draft");
        write_kv_u32(out, "qwen35moe.block_count", 12);
        write_tensor_info(out, "blk.0.attn_q.weight");
    }
    if (pad_bytes > 0) {
        std::string zeros(pad_bytes, '\0');
        out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
}

} // namespace

int main() {
    Logger logger(Verbosity::Quiet, false, false);

    // 0. AppConfig load & JSON parsing
    AppConfig app_cfg = load_app_config("../llama-opt.config.json", "", logger);
    if (!app_cfg.loaded_from_file) {
        app_cfg = load_app_config("llama-opt.config.json", "", logger);
    }
    assert(app_cfg.reports_dir == "./reports");
    assert(app_cfg.tuning.cuda_reserve_mb > 0.0);
    assert(app_cfg.scoring.balanced_tg > 0.0);
    assert(!app_cfg.model_presets.empty());

    // 1. Duration formatting
    assert(Logger::format_duration(0) == "00:00");
    assert(Logger::format_duration(65) == "01:05");
    assert(Logger::format_duration(3661) == "01:01:01");

    // 2. Hardware discovery returns sane defaults
    HardwareProfile hw = discover_hardware(app_cfg, logger);
    assert(hw.physical_cores >= 1);
    assert(hw.logical_threads >= hw.physical_cores);
    assert(hw.ram_total_gb > 0.0);

    // 3. Binary GGUF v3 header parser
    const std::string tmp_gguf = "/tmp/test_model_probe.gguf";
    write_synthetic_gguf_v3(tmp_gguf);
    GgufMetadata meta = inspect_gguf(tmp_gguf, false, app_cfg, logger);
    fs::remove(tmp_gguf);
    assert(meta.valid_file);
    assert(!meta.simulated);
    assert(meta.version == 3);
    assert(meta.tensor_count == 2);
    assert(meta.architecture == "qwen2");
    assert(meta.model_name == "Qwen2.5-Coder-7B-Test");
    assert(meta.block_count == 28);
    assert(!meta.aux.has_embedded_mtp);

    // 3b. Embedded MTP + companion mmproj / draft / lora + directory scan
    const fs::path aux_dir = fs::temp_directory_path() / "llama_opt_aux_test";
    std::error_code ec;
    fs::remove_all(aux_dir, ec);
    fs::create_directories(aux_dir / "loras", ec);
    const std::string base_path = (aux_dir / "Qwen3.6-35B-A3B-Q4_K_M.gguf").string();
    const std::string mmproj_path = (aux_dir / "mmproj-Qwen3.6-F16.gguf").string();
    const std::string draft_path = (aux_dir / "Qwen3.6-0.5B-draft-Q8_0.gguf").string();
    const std::string lora_path = (aux_dir / "loras" / "qwen3.6-code-lora.gguf").string();
    write_synthetic_mtp_gguf(base_path, 4096);
    write_synthetic_aux_gguf(mmproj_path, "mmproj", 512);
    write_synthetic_aux_gguf(draft_path, "draft", 256);
    write_synthetic_aux_gguf(lora_path, "lora", 128);

    GgufMetadata mtp_meta = inspect_gguf(base_path, false, app_cfg, logger);
    assert(mtp_meta.valid_file);
    assert(mtp_meta.aux.has_embedded_mtp);
    assert(mtp_meta.aux.nextn_predict_layers == 1);

    ModelAuxiliaries discovered = discover_model_auxiliaries(base_path, mtp_meta, false, app_cfg, logger);
    assert(discovered.has_embedded_mtp);
    assert(!discovered.discovered_mmproj.empty());
    assert(!discovered.discovered_draft.empty());
    assert(discovered.discovered_loras.size() == 1);

    // Unrelated base model and 1-layer EAGLE/speculator file in same directory
    const std::string other_base = (aux_dir / "Inkling-2-Mini-26B-Q4_K_M.gguf").string();
    write_synthetic_gguf_v3(other_base);
    const std::string eagle_spec = (aux_dir / "Inkling-Spec-Q8_0.gguf").string();
    {
        std::ofstream eo(eagle_spec, std::ios::binary);
        write_gguf_header_and_kvs(eo, 1, 3);
        write_kv_str(eo, "general.architecture", "eagle");
        write_kv_str(eo, "general.name", "Inkling-2-Eagle3");
        write_kv_u32(eo, "eagle.block_count", 1);
        write_tensor_info(eo, "midlayer.0.attn_q.weight");
    }

    const GgufMetadata other_meta = inspect_gguf(other_base, false, app_cfg, logger);
    const ModelAuxiliaries other_aux = discover_model_auxiliaries(other_base, other_meta, false, app_cfg, logger);
    assert(other_aux.discovered_mmproj.empty());
    assert(other_aux.discovered_loras.empty());
    assert(!other_aux.discovered_draft.empty()); // matched Inkling-Spec-Q8_0.gguf!

    const std::string scan_json = scan_models_directory_json(aux_dir.string(), app_cfg, logger);
    assert(scan_json.find("\"exists\":true") != std::string::npos);
    assert(scan_json.find("\"has_embedded_mtp\":true") != std::string::npos);
    assert(scan_json.find("mmproj-Qwen3.6-F16.gguf") != std::string::npos);
    assert(scan_json.find("\"all_files\":[") != std::string::npos);

    const size_t models_pos = scan_json.find("\"models\":[");
    const size_t all_pos = scan_json.find(",\"all_files\":[");
    assert(models_pos != std::string::npos && all_pos != std::string::npos && all_pos > models_pos);
    const std::string models_slice = scan_json.substr(models_pos, all_pos - models_pos);
    assert(models_slice.find("\"filename\":\"Qwen3.6-35B-A3B-Q4_K_M.gguf\"") != std::string::npos);
    assert(models_slice.find("\"filename\":\"Inkling-2-Mini-26B-Q4_K_M.gguf\"") != std::string::npos);
    assert(models_slice.find("\"filename\":\"Qwen3.6-0.5B-draft-Q8_0.gguf\"") == std::string::npos);
    assert(models_slice.find("\"filename\":\"Inkling-Spec-Q8_0.gguf\"") == std::string::npos);

    // Explicit catalog override binds mmproj to Inkling and hides Qwen3.6 draft
    AppConfig ov_cfg = app_cfg;
    ov_cfg.catalog_overrides["mmproj-Qwen3.6-F16.gguf"] = ModelFileOverride{"mmproj", "Inkling-2-Mini-26B-Q4_K_M.gguf"};
    ov_cfg.catalog_overrides["Qwen3.6-0.5B-draft-Q8_0.gguf"] = ModelFileOverride{"ignored", ""};
    const ModelAuxiliaries ov_other = discover_model_auxiliaries(other_base, other_meta, false, ov_cfg, logger);
    assert(ov_other.discovered_mmproj.find("mmproj-Qwen3.6-F16.gguf") != std::string::npos);
    const ModelAuxiliaries ov_qwen = discover_model_auxiliaries(base_path, mtp_meta, false, ov_cfg, logger);
    assert(ov_qwen.discovered_mmproj.empty());
    assert(ov_qwen.discovered_draft.empty());

    fs::remove_all(aux_dir, ec);

    // 4. Code block extraction & q-bench ESM sandbox verification (135/135 pts)
    const std::string fenced = "Here is the code:\n```javascript\nexport function add(a, b) { return a + b; }\n```\n";
    assert(extract_code_block(fenced).find("export function add") != std::string::npos);

    const std::string thinking_output =
        "<think>Let me design createCache...</think>\n```js\nexport function addThink(a, b) { return a + b; }\n```\n";
    std::string extracted_think = extract_code_block(thinking_output);
    assert(extracted_think.find("<think>") == std::string::npos);
    assert(extracted_think.find("export function addThink") != std::string::npos);

    auto tasks = get_code_eval_suite();
    assert(tasks.size() == 3);
    for (const auto& t : tasks) {
        UnitTestResult r = verify_generated_code(t, t.dry_run_reference_code, logger);
        assert(r.syntax_ok);
        assert(r.lint_ok);
        assert(r.workload_ok);
        assert(r.passed);
        assert(r.assertions_passed == r.assertions_total);
        assert(r.earned_points == 45.0);
    }

    // 5. Regime classification, candidate pruning, full CLI args, JSON helpers & winner tie-breaking
    CliOptions opts;
    opts.model_path = "Qwen3.6-35B-A3B-UD-Q3_K_XL.gguf";
    opts.dry_run = true;
    opts.max_probes = 6;
    opts.output_base_dir = "./reports";

    ServerCapabilities caps = discover_server_capabilities("llama-server", true, logger);
    assert(caps.probed && caps.supports_fit && caps.supports_ncmoe && caps.supports_load_mode);
    assert(caps.supports_mmproj && caps.supports_model_draft && caps.supports_spec_type && caps.supports_lora);
    assert(!caps.supports_mlock && !caps.supports_no_mmap);

    // 5b. Verify --help capability parser rejects deprecated flags and avoids substring false positives
    const std::string mock_help =
        "usage: llama-server [options]\n"
        "  -fitt, --fit-target MiB                 target free memory per device\n"
        "  -nkvo, --no-kv-offload                  disable KV offload\n"
        "  -no-kvu, --no-kv-unified                disable unified KV buffer\n"
        "  -nr, --no-repack                        disable weight repacking\n"
        "  -lm, --load-mode MODE                   how to load model (replaces deprecated --mlock)\n"
        "  --mlock                                 DEPRECATED: use -lm mlock\n"
        "  --no-mmap                               DEPRECATED: use -lm none\n"
        "  -mm, --mmproj FNAME                     path to multimodal projector file\n"
        "  --no-mmproj-offload                     do not offload multimodal projector\n"
        "  -md, --model-draft FNAME                draft model for speculative decoding\n"
        "  --spec-type TYPE                        speculative decoding type\n"
        "  --spec-draft-n-max N                    max draft tokens\n"
        "  --spec-draft-p-min P                    min draft probability\n"
        "  --lora FNAME                            path to LoRA adapter\n"
        "  -rea, --reasoning [on|off|auto]         enable or disable reasoning blocks\n"
        "  --reasoning-format FORMAT               reasoning output parser format\n"
        "  --reasoning-effort LEVEL                template reasoning effort\n"
        "  --reasoning-budget N                    sampler token budget for thinking\n"
        "  -s,    --seed SEED                      RNG seed\n";
    ServerCapabilities parsed_caps = parse_server_capabilities_from_help(mock_help);
    assert(!parsed_caps.supports_fit);           // --fit-target must NOT imply --fit
    assert(parsed_caps.supports_fit_target);
    assert(!parsed_caps.supports_kv_offload);    // -nkvo must NOT imply -kvo
    assert(parsed_caps.supports_no_kv_offload);
    assert(!parsed_caps.supports_kv_unified);    // -no-kvu must NOT imply -kvu
    assert(parsed_caps.supports_no_kv_unified);
    assert(!parsed_caps.supports_repack);        // --no-repack must NOT imply --repack
    assert(parsed_caps.supports_no_repack);
    assert(parsed_caps.supports_load_mode);
    assert(!parsed_caps.supports_mlock);         // DEPRECATED must be ignored
    assert(!parsed_caps.supports_no_mmap);       // DEPRECATED must be ignored
    assert(parsed_caps.supports_mmproj && parsed_caps.supports_no_mmproj_offload);
    assert(parsed_caps.supports_model_draft && parsed_caps.supports_spec_type);
    assert(parsed_caps.supports_spec_draft_n_max && parsed_caps.supports_spec_draft_p_min);
    assert(parsed_caps.supports_lora);
    assert(parsed_caps.supports_reasoning && parsed_caps.supports_reasoning_format);
    assert(parsed_caps.supports_reasoning_effort && parsed_caps.supports_reasoning_budget);
    assert(parsed_caps.supports_seed);

    // Ensure --reasoning-format alone does not falsely imply --reasoning
    ServerCapabilities fmt_only = parse_server_capabilities_from_help("  --reasoning-format FORMAT   format\n");
    assert(fmt_only.supports_reasoning_format);
    assert(!fmt_only.supports_reasoning);
    assert(!fmt_only.supports_reasoning_effort);
    assert(!fmt_only.supports_reasoning_budget);

    HardwareProfile gpu_hw = hw;
    gpu_hw.gpus.clear();
    GpuInfo rtx{};
    rtx.vendor = "NVIDIA";
    rtx.name = "NVIDIA GeForce RTX 4060 Ti";
    rtx.backend = "cuda";
    rtx.vram_total_mb = 16380.0;
    rtx.vram_free_mb = 15600.0;
    gpu_hw.gpus.push_back(rtx);

    GgufMetadata moe_meta = inspect_gguf(opts.model_path, true, app_cfg, logger);
    assert(moe_meta.is_moe);
    assert(moe_meta.aux.has_embedded_mtp);
    assert(classify_model_regime(gpu_hw, moe_meta, 8192, app_cfg) == ModelRegime::MoeCpuExpertOffload);
    assert(classify_model_regime(gpu_hw, meta, 4096, app_cfg) == ModelRegime::FullVramFit);

    auto assert_unique_non_deprecated = [&](const std::vector<std::string>& args) {
        std::unordered_set<std::string> seen;
        bool has_spec_type = false;
        bool has_model_draft = false;
        for (size_t idx = 0; idx < args.size(); ++idx) {
            const std::string& tok = args[idx];
            if (!tok.empty() && tok[0] == '-') {
                if (tok.size() > 1 && (tok[1] >= '0' && tok[1] <= '9')) continue;
                assert(tok != "--mlock" && tok != "--no-mmap" && tok != "--draft-max");
                if (tok == "--spec-type") has_spec_type = true;
                if (tok == "-md" || tok == "--model-draft") has_model_draft = true;
                const std::string ckey = canonical_server_arg_key(tok);
                assert(seen.insert(ckey).second && "Duplicate llama-server argument emitted!");
            }
        }
        assert(!(has_spec_type && has_model_draft) && "--spec-type and -md must be mutually exclusive!");
    };

    CliOptions full_opts = opts;
    full_opts.max_probes = 12;
    full_opts.mmproj_override = "/models/mmproj.gguf";
    full_opts.lora_override = "/models/coder-lora.gguf";
    full_opts.draft_override = "/models/draft.gguf";
    for (const auto& candidate : build_candidate_matrix(full_opts, gpu_hw, moe_meta, caps, app_cfg, logger)) {
        assert_unique_non_deprecated(build_llama_server_args(candidate, full_opts, caps, true));
    }
    for (const auto& candidate : build_candidate_matrix(full_opts, gpu_hw, meta, caps, app_cfg, logger)) {
        assert_unique_non_deprecated(build_llama_server_args(candidate, full_opts, caps, true));
    }
    HardwareProfile cpu_hw = hw;
    cpu_hw.gpus.clear();
    for (const auto& candidate : build_candidate_matrix(full_opts, cpu_hw, meta, caps, app_cfg, logger)) {
        assert_unique_non_deprecated(build_llama_server_args(candidate, full_opts, caps, true));
    }

    auto matrix = build_candidate_matrix(full_opts, gpu_hw, moe_meta, caps, app_cfg, logger);
    assert(matrix.size() == 8);
    const auto args2 = build_llama_server_args(matrix[1], full_opts, caps, false);
    std::string joined2;
    for (const auto& a : args2) joined2 += a + " ";
    assert(joined2.find("--mmproj /models/mmproj.gguf") != std::string::npos);
    assert(joined2.find("--lora /models/coder-lora.gguf") != std::string::npos);
    assert(joined2.find("--spec-type draft-mtp") != std::string::npos);
    assert(joined2.find("--spec-draft-n-max ") != std::string::npos);

    const auto args3 = build_llama_server_args(matrix[2], opts, caps, false);
    std::string joined;
    for (const auto& a : args3) joined += a + " ";
    assert(joined.find("-ncmoe ") != std::string::npos);
    assert(joined.find("--repack ") != std::string::npos);
    assert(joined.find("--reasoning off ") != std::string::npos);
    assert(joined.find("--reasoning-format ") != std::string::npos);
    assert(joined.find("--reasoning-effort ") == std::string::npos);
    assert(joined.find("--cache-ram 0 ") != std::string::npos);

    // Verify bounded/deep reasoning probes & Quality-goal prioritization
    CliOptions qual_opts = opts;
    qual_opts.goal = OptimizationGoal::Quality;
    qual_opts.max_probes = 4;
    const auto qual_matrix = build_candidate_matrix(qual_opts, gpu_hw, moe_meta, caps, app_cfg, logger);
    assert(qual_matrix.size() == 4);
    assert(qual_matrix[0].reasoning == "off");
    assert(qual_matrix[1].reasoning == "on");
    assert(qual_matrix[2].reasoning == "on");
    const auto r_args = build_llama_server_args(qual_matrix[1], qual_opts, caps, false);
    assert_unique_non_deprecated(r_args);
    std::string r_joined;
    for (const auto& a : r_args) r_joined += a + " ";
    assert(r_joined.find("--reasoning on ") != std::string::npos);
    assert(r_joined.find("--reasoning-effort ") != std::string::npos);
    assert(r_joined.find("--reasoning-budget ") != std::string::npos);

    std::string extracted;
    assert(json_extract_string("{\"reasoning_content\":\"\\\"content\\\": \\\"fake\\\"\",\"content\":\"hello\\nworld\"}", "content", extracted));
    assert(extracted == "hello\nworld");

    double num = 0.0;
    assert(json_extract_number("{\"predicted_per_second\": 42.5}", "predicted_per_second", num));
    assert(num > 42.4 && num < 42.6);

    // Ensure json_extract_number skips string literals inside generated code/content
    double real_tps = 0.0;
    const std::string tricky_json =
        "{\"choices\":[{\"message\":{\"content\":\"const s = '{\\\"predicted_per_second\\\": 9999.9}';\"}}],"
        "\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":250},"
        "\"timings\":{\"prompt_per_second\":185.2,\"predicted_per_second\":21.4}}";
    assert(json_extract_number(tricky_json, "predicted_per_second", real_tps));
    assert(real_tps > 21.3 && real_tps < 21.5);

    // Ensure a 16 GB MoE model on a 16 GB GPU never probes ncmoe=0 (VRAM oversubscription)
    {
        HardwareProfile rtx4060_hw;
        rtx4060_hw.physical_cores = 16;
        rtx4060_hw.logical_threads = 22;
        rtx4060_hw.ram_total_gb = 30.8;
        rtx4060_hw.ram_available_gb = 27.0;
        rtx4060_hw.has_avx2 = true;
        GpuInfo gpu;
        gpu.vendor = "nvidia";
        gpu.name = "RTX 4060 Ti";
        gpu.vram_total_mb = 16380.0;
        gpu.vram_free_mb = 15800.0;
        gpu.backend = "cuda";
        rtx4060_hw.gpus.push_back(gpu);

        GgufMetadata moe35b;
        moe35b.architecture = "qwen35moe";
        moe35b.is_moe = true;
        moe35b.block_count = 41;
        moe35b.head_count = 16;
        moe35b.head_count_kv = 2;
        moe35b.file_size_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        moe35b.estimated_kv_cache_mb_per_4k = 164.0;

        CliOptions moe_opts;
        moe_opts.ctx_size = 8192;
        moe_opts.max_probes = 8;
        moe_opts.dry_run = true;

        const ServerCapabilities full_caps = discover_server_capabilities("llama-server", true, logger);
        const auto moe_candidates = build_candidate_matrix(moe_opts, rtx4060_hw, moe35b, full_caps, app_cfg, logger);
        for (const auto& c : moe_candidates) {
            if (c.n_cpu_moe >= 0) {
                assert(c.n_cpu_moe >= 1);
            }
        }

        // Verify dry-run speeds are realistic and VRAM overflow (ncmoe=0) is penalized below a clean ncmoe split
        LlamaServerConfig fit_cfg = moe_candidates[1];
        fit_cfg.n_cpu_moe = 9;
        fit_cfg.fit = false;
        LlamaServerConfig overflow_cfg = fit_cfg;
        overflow_cfg.n_cpu_moe = 0;

        const auto fit_eval = run_dry_evaluation(fit_cfg, rtx4060_hw, moe35b, logger);
        const auto overflow_eval = run_dry_evaluation(overflow_cfg, rtx4060_hw, moe35b, logger);
        assert(!fit_eval.empty() && !overflow_eval.empty());
        assert(fit_eval[0].eval_tok_s > 10.0 && fit_eval[0].eval_tok_s < 120.0);
        assert(overflow_eval[0].eval_tok_s < fit_eval[0].eval_tok_s);

        // Verify disabled auxiliary toggles (--no-mmproj, --no-draft, --no-lora, --no-mtp) suppress flags even if paths exist
        moe35b.aux.has_embedded_mtp = true;
        moe35b.aux.nextn_predict_layers = 1;
        moe35b.aux.discovered_mmproj = "/models/mmproj-Qwen3.6-F16.gguf";
        moe35b.aux.discovered_draft = "/models/draft-Qwen3.6.gguf";
        moe35b.aux.discovered_loras = {"/models/coding-lora.gguf"};

        CliOptions aux_off_opts = moe_opts;
        aux_off_opts.enable_mmproj = false;
        aux_off_opts.enable_draft = false;
        aux_off_opts.enable_lora = false;
        aux_off_opts.enable_mtp = false;
        aux_off_opts.mmproj_override = "/models/override-mmproj.gguf";
        aux_off_opts.draft_override = "/models/override-draft.gguf";
        aux_off_opts.lora_override = "/models/override-lora.gguf";

        const auto disabled_candidates = build_candidate_matrix(aux_off_opts, rtx4060_hw, moe35b, full_caps, app_cfg, logger);
        for (const auto& c : disabled_candidates) {
            const auto args = build_llama_server_args(c, aux_off_opts, full_caps, true);
            for (const auto& a : args) {
                assert(a != "--mmproj" && a != "-mm" && a != "--no-mmproj-offload");
                assert(a != "-md" && a != "--model-draft");
                assert(a != "--lora");
                assert(a != "--spec-type");
            }
        }
    }

    ProbeResult p_timeout{};
    p_timeout.config.id = "timeout";
    p_timeout.server_started = true;
    p_timeout.avg_eval_tok_s = 0.0;
    p_timeout.efficiency_score = 0.0;

    ProbeResult p_working{};
    p_working.config.id = "working";
    p_working.server_started = true;
    p_working.avg_eval_tok_s = 16.7;
    p_working.efficiency_score = 0.0;

    std::vector<ProbeResult> tie_list = {p_timeout, p_working};
    assert(select_best_probe(tie_list)->config.id == "working");

    // 6. Verify persistent llama-opt.log records all levels (including TRACE/DEBUG even under Quiet console verbosity),
    //    incremental step-save preserves partial runs, and --resume skips completed probes cleanly.
    {
        const fs::path resume_tmp = fs::temp_directory_path() / "llama_opt_resume_test";
        std::error_code ec;
        fs::remove_all(resume_tmp, ec);
        fs::create_directories(resume_tmp, ec);

        const fs::path log_file = resume_tmp / "llama-opt.log";
        {
            Logger quiet_file_logger(Verbosity::Quiet, true, false);
            assert(quiet_file_logger.set_log_file(log_file.string(), false));
            quiet_file_logger.info("\033[36mInfo message\033[0m");
            quiet_file_logger.warn("Warning message");
            quiet_file_logger.debug("Debug hidden from console");
            quiet_file_logger.trace("Trace hidden from console");
            quiet_file_logger.error("Error details");
        }
        {
            std::ifstream in(log_file);
            std::ostringstream ss;
            ss << in.rdbuf();
            const std::string log_text = ss.str();
            assert(log_text.find("[INFO ] Info message") != std::string::npos);
            assert(log_text.find("[WARN ] Warning message") != std::string::npos);
            assert(log_text.find("[DEBUG] Debug hidden from console") != std::string::npos);
            assert(log_text.find("[TRACE] Trace hidden from console") != std::string::npos);
            assert(log_text.find("[ERR  ] Error details") != std::string::npos);
            assert(log_text.find("\033[") == std::string::npos); // ANSI stripped in log file
        }

        CliOptions partial_opts;
        partial_opts.model_path = "Qwen3.5-4B-Q8_0.gguf";
        partial_opts.dry_run = true;
        partial_opts.max_probes = 3;
        partial_opts.ctx_size = 4096;
        partial_opts.active_report_dir = resume_tmp.string();

        const auto sim_hw = discover_hardware(app_cfg, logger);
        const auto sim_caps = discover_server_capabilities("llama-server", true, logger);
        const auto sim_gguf = inspect_gguf(partial_opts.model_path, true, app_cfg, logger);

        int steps_saved = 0;
        // Stop after completing step 2 of 3
        const auto partial_results = run_optimization_pipeline(
            partial_opts, sim_hw, sim_gguf, sim_caps, app_cfg, logger, nullptr,
            [&](const std::vector<ProbeResult>& res, double elapsed, const std::string& status, int total_steps) {
                if (!res.empty()) {
                    ++steps_saved;
                }
                write_report_bundle(partial_opts, sim_hw, sim_gguf, sim_caps, app_cfg, res, elapsed, logger, status, total_steps);
            },
            [&]() { return steps_saved >= 2; });

        assert(partial_results.size() == 2);
        assert(fs::exists(resume_tmp / "llama-opt.checkpoint.json"));
        assert(fs::exists(resume_tmp / "REPORT.md"));
        assert(fs::exists(resume_tmp / "llama-server-config.json"));

        CheckpointData loaded_cp = load_checkpoint_json(resume_tmp.string(), logger);
        assert(loaded_cp.valid);
        assert(loaded_cp.status == "interrupted");
        assert(loaded_cp.completed_probes.size() == 2);
        assert(loaded_cp.total_steps == 3);

        // Resume: only the 3rd probe should actually run, preserving the first 2 probes
        int resumed_new_saves = 0;
        const auto resumed_results = run_optimization_pipeline(
            partial_opts, sim_hw, sim_gguf, sim_caps, app_cfg, logger, &loaded_cp,
            [&](const std::vector<ProbeResult>& res, double elapsed, const std::string& status, int total_steps) {
                ++resumed_new_saves;
                write_report_bundle(partial_opts, sim_hw, sim_gguf, sim_caps, app_cfg, res, elapsed, logger, status, total_steps);
            },
            nullptr);

        assert(resumed_results.size() == 3);
        assert(resumed_new_saves == 1); // Only probe 3 triggered a new save
        assert(resumed_results[0].config.id == loaded_cp.completed_probes[0].config.id);
        assert(resumed_results[1].config.id == loaded_cp.completed_probes[1].config.id);
        assert(std::abs(resumed_results[0].efficiency_score - loaded_cp.completed_probes[0].efficiency_score) < 1e-4);

        CheckpointData finished_cp = load_checkpoint_json(resume_tmp.string(), logger);
        assert(finished_cp.valid);
        assert(finished_cp.status == "completed");
        assert(finished_cp.completed_probes.size() == 3);

        {
            std::ifstream cfg_in(resume_tmp / "llama-server-config.json");
            std::ostringstream cfg_ss;
            cfg_ss << cfg_in.rdbuf();
            const std::string cfg_text = cfg_ss.str();
            const size_t probes_pos = cfg_text.find("\"probes\": [");
            assert(probes_pos != std::string::npos);
            const std::string probes_slice = cfg_text.substr(probes_pos);
            assert(probes_slice.find("\"cli_args\": [") != std::string::npos);
        }

        fs::remove_all(resume_tmp, ec);
    }

    std::cout << "All C++20 unit tests passed successfully.\n";
    return 0;
}
