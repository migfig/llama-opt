#include "config.hpp"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <variant>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

struct JsonVal;
using JsonArr = std::vector<JsonVal>;
using JsonObj = std::map<std::string, JsonVal>;
struct JsonVal {
    std::variant<std::nullptr_t, bool, double, std::string, JsonArr, JsonObj> data;

    bool is_obj() const { return std::holds_alternative<JsonObj>(data); }
    bool is_arr() const { return std::holds_alternative<JsonArr>(data); }
    bool is_str() const { return std::holds_alternative<std::string>(data); }
    bool is_num() const { return std::holds_alternative<double>(data); }
    bool is_bool() const { return std::holds_alternative<bool>(data); }

    const JsonObj* as_obj() const { return std::get_if<JsonObj>(&data); }
    const JsonArr* as_arr() const { return std::get_if<JsonArr>(&data); }

    std::string as_str(const std::string& def = "") const {
        if (auto p = std::get_if<std::string>(&data)) return *p;
        return def;
    }
    double as_num(double def = 0.0) const {
        if (auto p = std::get_if<double>(&data)) return *p;
        return def;
    }
    int as_int(int def = 0) const {
        if (auto p = std::get_if<double>(&data)) return static_cast<int>(*p);
        return def;
    }
    uint32_t as_u32(uint32_t def = 0) const {
        if (auto p = std::get_if<double>(&data)) return *p >= 0.0 ? static_cast<uint32_t>(*p) : def;
        return def;
    }
    bool as_bool(bool def = false) const {
        if (auto p = std::get_if<bool>(&data)) return *p;
        return def;
    }
    const JsonVal* get(const std::string& key) const {
        auto obj = as_obj();
        if (!obj) return nullptr;
        auto it = obj->find(key);
        return it == obj->end() ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_val(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') {
            std::string str;
            if (!parse_string(str)) return false;
            out.data = std::move(str);
            return true;
        }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            out.data = true;
            return true;
        }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            out.data = false;
            return true;
        }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            out.data = nullptr;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = pos_;
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                    s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            try {
                out.data = std::stod(s_.substr(start, pos_ - start));
                return true;
            } catch (...) {
                return false;
            }
        }
        return false;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char esc = s_[pos_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_arr(JsonVal& out) {
        ++pos_; // '['
        JsonArr arr;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            out.data = std::move(arr);
            return true;
        }
        while (pos_ < s_.size()) {
            JsonVal elem;
            if (!parse_val(elem)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == ']') {
                ++pos_;
                out.data = std::move(arr);
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_obj(JsonVal& out) {
        ++pos_; // '{'
        JsonObj obj;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            out.data = std::move(obj);
            return true;
        }
        while (pos_ < s_.size()) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            JsonVal val;
            if (!parse_val(val)) return false;
            obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (pos_ < s_.size() && s_[pos_] == '}') {
                ++pos_;
                out.data = std::move(obj);
                return true;
            }
            return false;
        }
        return false;
    }
};

void read_str_list(const JsonVal* arr_val, std::vector<std::string>& out) {
    if (!arr_val || !arr_val->is_arr()) return;
    std::vector<std::string> next;
    for (const auto& item : *arr_val->as_arr()) {
        if (item.is_str()) next.push_back(item.as_str());
    }
    if (!next.empty()) out = std::move(next);
}

DryRunProfile parse_profile(const JsonVal& obj, const DryRunProfile& base) {
    DryRunProfile p = base;
    read_str_list(obj.get("match"), p.match_tokens);
    if (auto v = obj.get("architecture")) p.architecture = v->as_str(p.architecture);
    if (auto v = obj.get("is_moe")) p.is_moe = v->as_bool(p.is_moe);
    if (auto v = obj.get("expert_count")) p.expert_count = v->as_u32(p.expert_count);
    if (auto v = obj.get("expert_used_count")) p.expert_used_count = v->as_u32(p.expert_used_count);
    if (auto v = obj.get("block_count")) p.block_count = v->as_u32(p.block_count);
    if (auto v = obj.get("embedding_length")) p.embedding_length = v->as_u32(p.embedding_length);
    if (auto v = obj.get("head_count")) p.head_count = v->as_u32(p.head_count);
    if (auto v = obj.get("head_count_kv")) p.head_count_kv = v->as_u32(p.head_count_kv);
    if (auto v = obj.get("file_size_mb")) p.file_size_mb = v->as_num(p.file_size_mb);
    if (auto v = obj.get("context_length")) p.context_length = v->as_u32(p.context_length);
    if (auto v = obj.get("has_embedded_mtp")) p.has_embedded_mtp = v->as_bool(p.has_embedded_mtp);
    return p;
}

} // namespace

AppConfig parse_app_config_json(const std::string& json_text, const std::string& source_path) {
    AppConfig cfg;
    cfg.source_path = source_path;
    JsonVal root;
    JsonParser parser(json_text);
    if (!parser.parse(root) || !root.is_obj()) {
        return cfg;
    }
    cfg.loaded_from_file = true;

    if (auto p = root.get("paths")) {
        if (auto v = p->get("models_dir")) cfg.models_dir = v->as_str(cfg.models_dir);
        if (auto v = p->get("models_cache_file")) cfg.models_cache_file = v->as_str(cfg.models_cache_file);
        if (auto v = p->get("reports_dir")) cfg.reports_dir = v->as_str(cfg.reports_dir);
        if (auto v = p->get("llama_server_bin")) cfg.llama_server_bin = v->as_str(cfg.llama_server_bin);
    }

    if (auto d = root.get("defaults")) {
        if (auto v = d->get("host")) cfg.default_host = v->as_str(cfg.default_host);
        if (auto v = d->get("port")) cfg.default_port = v->as_int(cfg.default_port);
        if (auto v = d->get("ctx_size")) cfg.default_ctx_size = v->as_int(cfg.default_ctx_size);
        if (auto v = d->get("max_probes")) cfg.default_max_probes = v->as_int(cfg.default_max_probes);
        if (auto v = d->get("timeout_sec")) cfg.default_timeout_sec = v->as_int(cfg.default_timeout_sec);
        if (auto v = d->get("live_run_timeout_sec")) cfg.default_live_run_timeout_sec = v->as_int(cfg.default_live_run_timeout_sec);
        if (auto v = d->get("goal")) cfg.default_goal = v->as_str(cfg.default_goal);
        if (auto v = d->get("format")) cfg.default_format = v->as_str(cfg.default_format);
        if (auto v = d->get("verbosity")) cfg.default_verbosity = v->as_int(cfg.default_verbosity);
        if (auto v = d->get("seed")) cfg.default_seed = v->as_int(cfg.default_seed);
        if (auto v = d->get("parallel_slots")) cfg.default_parallel_slots = v->as_int(cfg.default_parallel_slots);
    }

    if (auto ui = root.get("ui")) {
        read_str_list(ui->get("model_presets"), cfg.model_presets);
    }

    if (auto t = root.get("tuning")) {
        if (auto v = t->get("cuda_reserve_mb")) cfg.tuning.cuda_reserve_mb = v->as_num(cfg.tuning.cuda_reserve_mb);
        if (auto v = t->get("vram_safety_margin_mb")) cfg.tuning.vram_safety_margin_mb = v->as_num(cfg.tuning.vram_safety_margin_mb);
        if (auto v = t->get("moe_shared_overhead_ratio")) cfg.tuning.moe_shared_overhead_ratio = v->as_num(cfg.tuning.moe_shared_overhead_ratio);
        if (auto v = t->get("fit_target_primary_mb")) cfg.tuning.fit_target_primary_mb = v->as_int(cfg.tuning.fit_target_primary_mb);
        if (auto v = t->get("fit_target_tight_mb")) cfg.tuning.fit_target_tight_mb = v->as_int(cfg.tuning.fit_target_tight_mb);
        if (auto v = t->get("spec_draft_n_max")) cfg.tuning.spec_draft_n_max = v->as_int(cfg.tuning.spec_draft_n_max);
        if (auto v = t->get("spec_draft_p_min")) cfg.tuning.spec_draft_p_min = v->as_num(cfg.tuning.spec_draft_p_min);
        if (auto v = t->get("rocm_fallback_vram_mb")) cfg.tuning.rocm_fallback_vram_mb = v->as_num(cfg.tuning.rocm_fallback_vram_mb);
        if (auto v = t->get("rocm_fallback_free_mb")) cfg.tuning.rocm_fallback_free_mb = v->as_num(cfg.tuning.rocm_fallback_free_mb);
        if (auto v = t->get("dry_run_step_eta_sec")) cfg.tuning.dry_run_step_eta_sec = v->as_num(cfg.tuning.dry_run_step_eta_sec);
        if (auto v = t->get("live_step_eta_sec")) cfg.tuning.live_step_eta_sec = v->as_num(cfg.tuning.live_step_eta_sec);
        if (auto v = t->get("eval_max_tokens")) cfg.tuning.eval_max_tokens = v->as_int(cfg.tuning.eval_max_tokens);
        if (auto v = t->get("reasoning_budget_balanced")) cfg.tuning.reasoning_budget_balanced = v->as_int(cfg.tuning.reasoning_budget_balanced);
        if (auto v = t->get("reasoning_budget_quality")) cfg.tuning.reasoning_budget_quality = v->as_int(cfg.tuning.reasoning_budget_quality);
        if (auto v = t->get("reasoning_effort_balanced")) cfg.tuning.reasoning_effort_balanced = v->as_str(cfg.tuning.reasoning_effort_balanced);
        if (auto v = t->get("reasoning_effort_quality")) cfg.tuning.reasoning_effort_quality = v->as_str(cfg.tuning.reasoning_effort_quality);
        if (auto v = t->get("reasoning_eval_extra_tokens")) cfg.tuning.reasoning_eval_extra_tokens = v->as_int(cfg.tuning.reasoning_eval_extra_tokens);
    }

    if (auto s = root.get("scoring")) {
        if (auto v = s->get("quality_floor")) cfg.scoring.quality_floor = v->as_num(cfg.scoring.quality_floor);
        if (auto v = s->get("quality_scale")) cfg.scoring.quality_scale = v->as_num(cfg.scoring.quality_scale);
        if (auto b = s->get("balanced")) {
            if (auto v = b->get("tg")) cfg.scoring.balanced_tg = v->as_num(cfg.scoring.balanced_tg);
            if (auto v = b->get("pp")) cfg.scoring.balanced_pp = v->as_num(cfg.scoring.balanced_pp);
            if (auto v = b->get("ttft")) cfg.scoring.balanced_ttft = v->as_num(cfg.scoring.balanced_ttft);
        }
        if (auto tp = s->get("throughput")) {
            if (auto v = tp->get("tg")) cfg.scoring.throughput_tg = v->as_num(cfg.scoring.throughput_tg);
            if (auto v = tp->get("pp")) cfg.scoring.throughput_pp = v->as_num(cfg.scoring.throughput_pp);
            if (auto v = tp->get("ttft")) cfg.scoring.throughput_ttft = v->as_num(cfg.scoring.throughput_ttft);
        }
        if (auto lt = s->get("latency")) {
            if (auto v = lt->get("tg")) cfg.scoring.latency_tg = v->as_num(cfg.scoring.latency_tg);
            if (auto v = lt->get("pp")) cfg.scoring.latency_pp = v->as_num(cfg.scoring.latency_pp);
            if (auto v = lt->get("ttft")) cfg.scoring.latency_ttft = v->as_num(cfg.scoring.latency_ttft);
        }
        if (auto ql = s->get("quality")) {
            if (auto v = ql->get("q_mult")) cfg.scoring.quality_q_mult = v->as_num(cfg.scoring.quality_q_mult);
            if (auto v = ql->get("tg")) cfg.scoring.quality_tg = v->as_num(cfg.scoring.quality_tg);
            if (auto v = ql->get("pp")) cfg.scoring.quality_pp = v->as_num(cfg.scoring.quality_pp);
        }
    }

    if (auto ax = root.get("auxiliary_discovery")) {
        read_str_list(ax->get("subfolders"), cfg.aux_rules.subfolders);
        read_str_list(ax->get("mmproj_tokens"), cfg.aux_rules.mmproj_tokens);
        read_str_list(ax->get("lora_tokens"), cfg.aux_rules.lora_tokens);
        read_str_list(ax->get("draft_tokens"), cfg.aux_rules.draft_tokens);
        read_str_list(ax->get("draft_tensor_tokens"), cfg.aux_rules.draft_tensor_tokens);
        read_str_list(ax->get("mtp_tensor_tokens"), cfg.aux_rules.mtp_tensor_tokens);
        read_str_list(ax->get("mtp_kv_suffixes"), cfg.aux_rules.mtp_kv_suffixes);
        if (auto v = ax->get("draft_max_block_count")) {
            cfg.aux_rules.draft_max_block_count = v->as_int(cfg.aux_rules.draft_max_block_count);
        }
        if (auto v = ax->get("draft_auto_max_mb")) {
            cfg.aux_rules.draft_auto_max_mb = v->as_num(cfg.aux_rules.draft_auto_max_mb);
        }
        if (auto v = ax->get("min_parent_match_score")) {
            cfg.aux_rules.min_parent_match_score = v->as_int(cfg.aux_rules.min_parent_match_score);
        }
        read_str_list(ax->get("generic_tokens"), cfg.aux_rules.generic_tokens);
    }

    if (auto ov = root.get("model_catalog_overrides")) {
        if (auto files = ov->get("files"); files && files->is_obj()) {
            for (const auto& [key, val] : *files->as_obj()) {
                if (!val.is_obj()) continue;
                ModelFileOverride entry;
                if (auto r = val.get("role")) entry.role = r->as_str("");
                if (auto p = val.get("parent_model")) entry.parent_model = p->as_str("");
                if (!entry.role.empty() || !entry.parent_model.empty()) {
                    cfg.catalog_overrides[key] = std::move(entry);
                }
            }
        }
    }

    if (auto dp = root.get("default_profile")) {
        cfg.default_profile = parse_profile(*dp, cfg.default_profile);
    }

    if (auto profs = root.get("dry_run_profiles"); profs && profs->is_arr()) {
        for (const auto& item : *profs->as_arr()) {
            if (item.is_obj()) {
                cfg.dry_run_profiles.push_back(parse_profile(item, cfg.default_profile));
            }
        }
    }

    return cfg;
}

AppConfig load_app_config(const std::string& explicit_path,
                          const std::string& argv0,
                          Logger& logger) {
    std::vector<fs::path> candidates;
    if (!explicit_path.empty()) {
        candidates.emplace_back(explicit_path);
    }
    if (const char* env_cfg = std::getenv("LLAMA_OPT_CONFIG")) {
        if (*env_cfg) candidates.emplace_back(env_cfg);
    }
    candidates.emplace_back("llama-opt.config.json");
    candidates.emplace_back("../llama-opt.config.json");

    if (!argv0.empty()) {
        std::error_code ec;
        fs::path exe = fs::weakly_canonical(fs::path(argv0), ec);
        if (!ec && exe.has_parent_path()) {
            candidates.push_back(exe.parent_path() / "llama-opt.config.json");
            candidates.push_back(exe.parent_path().parent_path() / "llama-opt.config.json");
        }
    }

    std::error_code ec;
    for (const auto& p : candidates) {
        if (!fs::exists(p, ec) || !fs::is_regular_file(p, ec)) continue;
        std::ifstream in(p);
        if (!in) continue;
        std::ostringstream ss;
        ss << in.rdbuf();
        AppConfig cfg = parse_app_config_json(ss.str(), fs::weakly_canonical(p, ec).string());
        if (cfg.loaded_from_file) {
            logger.debug("Loaded configuration: " + cfg.source_path);
            return cfg;
        }
    }

    if (!explicit_path.empty()) {
        logger.warn("Could not load config file '" + explicit_path + "'; using built-in structural defaults");
    }
    return AppConfig{};
}

CheckpointData parse_checkpoint_json(const std::string& json_text,
                                     const std::string& report_dir) {
    CheckpointData cp;
    cp.report_dir = report_dir;

    JsonVal root;
    JsonParser parser(json_text);
    if (!parser.parse(root) || !root.is_obj()) {
        return cp;
    }

    if (auto v = root.get("status")) cp.status = v->as_str(cp.status);
    if (auto v = root.get("updated_at")) cp.updated_at = v->as_str("");
    if (auto v = root.get("elapsed_sec")) cp.elapsed_sec = v->as_num(0.0);
    if (auto v = root.get("total_steps")) cp.total_steps = v->as_int(0);

    if (auto opts = root.get("options"); opts && opts->is_obj()) {
        if (auto v = opts->get("model_path")) cp.model_path = v->as_str("");
        if (auto v = opts->get("models_dir")) cp.models_dir = v->as_str("");
        if (auto v = opts->get("llama_server_bin")) cp.llama_server_bin = v->as_str("");
        if (auto v = opts->get("host")) cp.host = v->as_str(cp.host);
        if (auto v = opts->get("port")) cp.port = v->as_int(cp.port);
        if (auto v = opts->get("ctx_size")) cp.ctx_size = v->as_int(cp.ctx_size);
        if (auto v = opts->get("max_probes")) cp.max_probes = v->as_int(cp.max_probes);
        if (auto v = opts->get("timeout_sec")) cp.timeout_sec = v->as_int(cp.timeout_sec);
        if (auto v = opts->get("forced_threads")) cp.forced_threads = v->as_int(cp.forced_threads);
        if (auto v = opts->get("dry_run")) cp.dry_run = v->as_bool(cp.dry_run);
        if (auto v = opts->get("enable_mmproj")) cp.enable_mmproj = v->as_bool(cp.enable_mmproj);
        if (auto v = opts->get("enable_draft")) cp.enable_draft = v->as_bool(cp.enable_draft);
        if (auto v = opts->get("enable_lora")) cp.enable_lora = v->as_bool(cp.enable_lora);
        if (auto v = opts->get("enable_mtp")) cp.enable_mtp = v->as_bool(cp.enable_mtp);
        if (auto v = opts->get("mmproj_override")) cp.mmproj_override = v->as_str("");
        if (auto v = opts->get("draft_override")) cp.draft_override = v->as_str("");
        if (auto v = opts->get("lora_override")) cp.lora_override = v->as_str("");
        if (auto v = opts->get("goal")) {
            const std::string g = v->as_str("balanced");
            if (g == "throughput") cp.goal = OptimizationGoal::Throughput;
            else if (g == "latency") cp.goal = OptimizationGoal::Latency;
            else if (g == "quality") cp.goal = OptimizationGoal::Quality;
            else cp.goal = OptimizationGoal::Balanced;
        }
        if (auto v = opts->get("format")) {
            const std::string f = v->as_str("both");
            if (f == "json") cp.format = ConfigFormat::Json;
            else if (f == "yaml") cp.format = ConfigFormat::Yaml;
            else cp.format = ConfigFormat::Both;
        }
    }

    if (auto arr = root.get("completed_probes"); arr && arr->is_arr()) {
        for (const auto& item : *arr->as_arr()) {
            if (!item.is_obj()) continue;
            ProbeResult pr;
            if (auto co = item.get("config"); co && co->is_obj()) {
                auto& c = pr.config;
                if (auto v = co->get("id")) c.id = v->as_str("");
                if (auto v = co->get("label")) c.label = v->as_str("");
                if (auto v = co->get("threads")) c.threads = v->as_int(c.threads);
                if (auto v = co->get("threads_batch")) c.threads_batch = v->as_int(c.threads_batch);
                if (auto v = co->get("n_gpu_layers")) c.n_gpu_layers = v->as_int(c.n_gpu_layers);
                if (auto v = co->get("fit")) c.fit = v->as_bool(c.fit);
                if (auto v = co->get("fit_target_mb")) c.fit_target_mb = v->as_int(c.fit_target_mb);
                if (auto v = co->get("n_cpu_moe")) c.n_cpu_moe = v->as_int(c.n_cpu_moe);
                if (auto v = co->get("override_tensor")) c.override_tensor = v->as_str("");
                if (auto v = co->get("ctx_size")) c.ctx_size = v->as_int(c.ctx_size);
                if (auto v = co->get("batch_size")) c.batch_size = v->as_int(c.batch_size);
                if (auto v = co->get("ubatch_size")) c.ubatch_size = v->as_int(c.ubatch_size);
                if (auto v = co->get("flash_attn")) c.flash_attn = v->as_bool(c.flash_attn);
                if (auto v = co->get("cache_type_k")) c.cache_type_k = v->as_str(c.cache_type_k);
                if (auto v = co->get("cache_type_v")) c.cache_type_v = v->as_str(c.cache_type_v);
                if (auto v = co->get("kv_offload")) c.kv_offload = v->as_bool(c.kv_offload);
                if (auto v = co->get("kv_unified")) c.kv_unified = v->as_str(c.kv_unified);
                if (auto v = co->get("load_mode")) c.load_mode = v->as_str(c.load_mode);
                if (auto v = co->get("repack")) c.repack = v->as_str(c.repack);
                if (auto v = co->get("cache_ram_mib")) c.cache_ram_mib = v->as_int(c.cache_ram_mib);
                if (auto v = co->get("mlock")) c.mlock = v->as_bool(c.mlock);
                if (auto v = co->get("mmap")) c.mmap = v->as_bool(c.mmap);
                if (auto v = co->get("parallel_slots")) c.parallel_slots = v->as_int(c.parallel_slots);
                if (auto v = co->get("mmproj_path")) c.mmproj_path = v->as_str("");
                if (auto v = co->get("mmproj_offload")) c.mmproj_offload = v->as_bool(c.mmproj_offload);
                if (auto v = co->get("draft_model_path")) c.draft_model_path = v->as_str("");
                if (auto v = co->get("spec_type")) c.spec_type = v->as_str("");
                if (auto v = co->get("spec_draft_n_max")) c.spec_draft_n_max = v->as_int(c.spec_draft_n_max);
                if (auto v = co->get("spec_draft_p_min")) c.spec_draft_p_min = v->as_num(c.spec_draft_p_min);
                if (auto v = co->get("lora_path")) c.lora_path = v->as_str("");
                if (auto v = co->get("temp")) c.temp = v->as_num(c.temp);
                if (auto v = co->get("top_p")) c.top_p = v->as_num(c.top_p);
                if (auto v = co->get("top_k")) c.top_k = v->as_int(c.top_k);
                if (auto v = co->get("min_p")) c.min_p = v->as_num(c.min_p);
                if (auto v = co->get("repeat_penalty")) c.repeat_penalty = v->as_num(c.repeat_penalty);
                if (auto v = co->get("repeat_last_n")) c.repeat_last_n = v->as_int(c.repeat_last_n);
                if (auto v = co->get("presence_penalty")) c.presence_penalty = v->as_num(c.presence_penalty);
                if (auto v = co->get("frequency_penalty")) c.frequency_penalty = v->as_num(c.frequency_penalty);
                if (auto v = co->get("jinja")) c.jinja = v->as_bool(c.jinja);
                if (auto v = co->get("reasoning")) c.reasoning = v->as_str(c.reasoning);
                if (auto v = co->get("reasoning_format")) c.reasoning_format = v->as_str(c.reasoning_format);
                if (auto v = co->get("reasoning_effort")) c.reasoning_effort = v->as_str("");
                if (auto v = co->get("reasoning_budget")) c.reasoning_budget = v->as_int(c.reasoning_budget);
                if (auto v = co->get("enable_thinking")) c.enable_thinking = v->as_bool(c.enable_thinking);
                if (auto v = co->get("seed")) c.seed = v->as_int(c.seed);
                if (auto v = co->get("rationale_hint")) c.rationale_hint = v->as_str("");
            }
            if (auto v = item.get("server_started")) pr.server_started = v->as_bool(false);
            if (auto v = item.get("startup_ms")) pr.startup_ms = v->as_num(0.0);
            if (auto v = item.get("avg_ttft_ms")) pr.avg_ttft_ms = v->as_num(0.0);
            if (auto v = item.get("avg_prompt_tok_s")) pr.avg_prompt_tok_s = v->as_num(0.0);
            if (auto v = item.get("avg_eval_tok_s")) pr.avg_eval_tok_s = v->as_num(0.0);
            if (auto v = item.get("peak_memory_mb")) pr.peak_memory_mb = v->as_num(0.0);
            if (auto v = item.get("tests_passed")) pr.tests_passed = v->as_int(0);
            if (auto v = item.get("tests_total")) pr.tests_total = v->as_int(0);
            if (auto v = item.get("earned_points")) pr.earned_points = v->as_num(0.0);
            if (auto v = item.get("max_points")) pr.max_points = v->as_num(135.0);
            if (auto v = item.get("quality_score")) pr.quality_score = v->as_num(0.0);
            if (auto v = item.get("efficiency_score")) pr.efficiency_score = v->as_num(0.0);
            if (auto v = item.get("duration_sec")) pr.duration_sec = v->as_num(0.0);
            if (auto v = item.get("failure_reason")) pr.failure_reason = v->as_str("");

            if (auto trs = item.get("test_results"); trs && trs->is_arr()) {
                for (const auto& tval : *trs->as_arr()) {
                    if (!tval.is_obj()) continue;
                    UnitTestResult tr;
                    if (auto v = tval.get("task_id")) tr.task_id = v->as_str("");
                    if (auto v = tval.get("language")) tr.language = v->as_str("");
                    if (auto v = tval.get("passed")) tr.passed = v->as_bool(false);
                    if (auto v = tval.get("syntax_ok")) tr.syntax_ok = v->as_bool(false);
                    if (auto v = tval.get("lint_ok")) tr.lint_ok = v->as_bool(false);
                    if (auto v = tval.get("workload_ok")) tr.workload_ok = v->as_bool(false);
                    if (auto v = tval.get("assertions_passed")) tr.assertions_passed = v->as_int(0);
                    if (auto v = tval.get("assertions_total")) tr.assertions_total = v->as_int(0);
                    if (auto v = tval.get("earned_points")) tr.earned_points = v->as_num(0.0);
                    if (auto v = tval.get("max_points")) tr.max_points = v->as_num(45.0);
                    if (auto v = tval.get("ttft_ms")) tr.ttft_ms = v->as_num(0.0);
                    if (auto v = tval.get("generation_ms")) tr.generation_ms = v->as_num(0.0);
                    if (auto v = tval.get("prompt_tok_s")) tr.prompt_tok_s = v->as_num(0.0);
                    if (auto v = tval.get("eval_tok_s")) tr.eval_tok_s = v->as_num(0.0);
                    if (auto v = tval.get("prompt_tokens")) tr.prompt_tokens = v->as_int(0);
                    if (auto v = tval.get("completion_tokens")) tr.completion_tokens = v->as_int(0);
                    if (auto v = tval.get("error_detail")) tr.error_detail = v->as_str("");
                    pr.test_results.push_back(std::move(tr));
                }
            }
            if (!pr.config.id.empty()) {
                cp.completed_probes.push_back(std::move(pr));
            }
        }
    }

    cp.valid = !cp.model_path.empty();
    return cp;
}

CheckpointData load_checkpoint_json(const std::string& report_dir_or_file,
                                    Logger& logger) {
    std::error_code ec;
    fs::path p(report_dir_or_file);
    fs::path cp_path = fs::is_directory(p, ec) ? (p / "llama-opt.checkpoint.json") : p;
    fs::path dir_path = fs::is_directory(p, ec) ? p : p.parent_path();

    if (!fs::exists(cp_path, ec) || !fs::is_regular_file(cp_path, ec)) {
        logger.error("Checkpoint file not found: " + cp_path.string());
        return CheckpointData{};
    }
    std::ifstream in(cp_path);
    if (!in) {
        logger.error("Failed to open checkpoint file: " + cp_path.string());
        return CheckpointData{};
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    CheckpointData cp = parse_checkpoint_json(ss.str(), dir_path.string());
    if (!cp.valid) {
        logger.error("Invalid or corrupt checkpoint JSON: " + cp_path.string());
    }
    return cp;
}

} // namespace llama_opt
