#include "gguf.hpp"
#include "http_client.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

enum class GgufType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains_any(const std::string& haystack_lower, const std::vector<std::string>& needles) {
    for (const auto& n : needles) {
        if (!n.empty() && haystack_lower.find(to_lower(n)) != std::string::npos) {
            return true;
        }
    }
    return false;
}

bool ends_with_any(const std::string& s, const std::vector<std::string>& suffixes) {
    for (const auto& suf : suffixes) {
        if (!suf.empty() && s.size() >= suf.size() &&
            s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
            return true;
        }
    }
    return false;
}

template <typename T>
bool read_pod(std::ifstream& in, T& out) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&out), sizeof(T)));
}

bool read_string(std::ifstream& in, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(in, len)) return false;
    if (len > 16ULL * 1024ULL * 1024ULL) return false;
    out.resize(static_cast<size_t>(len));
    if (len == 0) return true;
    return static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

size_t fixed_gguf_type_size(uint32_t type) {
    switch (static_cast<GgufType>(type)) {
        case GgufType::UINT8:
        case GgufType::INT8:
        case GgufType::BOOL:
            return 1;
        case GgufType::UINT16:
        case GgufType::INT16:
            return 2;
        case GgufType::UINT32:
        case GgufType::INT32:
        case GgufType::FLOAT32:
            return 4;
        case GgufType::UINT64:
        case GgufType::INT64:
        case GgufType::FLOAT64:
            return 8;
        default:
            return 0;
    }
}

bool skip_bytes(std::ifstream& in, uint64_t bytes) {
    if (bytes == 0) return true;
    if (bytes <= 4096ULL) {
        return static_cast<bool>(in.ignore(static_cast<std::streamsize>(bytes)));
    }
    return static_cast<bool>(in.seekg(static_cast<std::streamoff>(bytes), std::ios::cur));
}

bool skip_value(std::ifstream& in, uint32_t type) {
    if (const size_t fsz = fixed_gguf_type_size(type); fsz > 0) {
        return skip_bytes(in, static_cast<uint64_t>(fsz));
    }
    switch (static_cast<GgufType>(type)) {
        case GgufType::STRING: {
            uint64_t len = 0;
            if (!read_pod(in, len)) return false;
            if (len > 64ULL * 1024ULL * 1024ULL) return false;
            return skip_bytes(in, len);
        }
        case GgufType::ARRAY: {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(in, elem_type) || !read_pod(in, count)) return false;
            if (count > 10000000ULL) return false;
            if (const size_t fsz = fixed_gguf_type_size(elem_type); fsz > 0) {
                return skip_bytes(in, count * static_cast<uint64_t>(fsz));
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(in, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

std::string map_file_type(uint32_t ft) {
    switch (ft) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 7: return "Q8_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";
        case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";
        case 16: return "Q5_K_S";
        case 17: return "Q5_K_M";
        case 18: return "Q6_K";
        case 19: return "IQ2_XXS";
        case 30: return "BF16";
        default: return "Q4_K_M";
    }
}

void infer_from_config_profile(const std::string& path,
                               const AppConfig& app_cfg,
                               GgufMetadata& meta) {
    const std::string fname = fs::path(path).filename().string();
    meta.model_name = fname.empty() ? "dry-run-model.gguf" : fname;
    const std::string lower = to_lower(meta.model_name);

    const DryRunProfile* matched = &app_cfg.default_profile;
    for (const auto& prof : app_cfg.dry_run_profiles) {
        if (contains_any(lower, prof.match_tokens)) {
            matched = &prof;
            break;
        }
    }

    meta.architecture = matched->architecture;
    meta.is_moe = matched->is_moe;
    meta.expert_count = matched->expert_count;
    meta.expert_used_count = matched->expert_used_count;
    meta.block_count = matched->block_count;
    meta.embedding_length = matched->embedding_length;
    meta.head_count = matched->head_count;
    meta.head_count_kv = matched->head_count_kv;
    meta.file_size_bytes = static_cast<uint64_t>(std::max(1.0, matched->file_size_mb) * 1024.0 * 1024.0);
    meta.context_length = matched->context_length;
    meta.aux.has_embedded_mtp = matched->has_embedded_mtp;

    if (lower.find("q8_0") != std::string::npos) meta.quant_type = "Q8_0";
    else if (lower.find("q6_k") != std::string::npos) meta.quant_type = "Q6_K";
    else if (lower.find("q5_k_m") != std::string::npos) meta.quant_type = "Q5_K_M";
    else if (lower.find("q4_k_s") != std::string::npos) meta.quant_type = "Q4_K_S";
    else if (lower.find("q4_k_m") != std::string::npos) meta.quant_type = "Q4_K_M";
    else if (lower.find("q3_k") != std::string::npos) meta.quant_type = "Q3_K_M";
    else if (lower.find("iq4_xs") != std::string::npos) meta.quant_type = "IQ4_XS";
    else if (lower.find("bf16") != std::string::npos) meta.quant_type = "BF16";
    else if (lower.find("f16") != std::string::npos) meta.quant_type = "F16";

    if (contains_any(lower, app_cfg.aux_rules.mmproj_tokens)) {
        meta.aux.gguf_role = "mmproj";
    } else if (contains_any(lower, app_cfg.aux_rules.lora_tokens)) {
        meta.aux.gguf_role = "lora";
    }
}

double compute_kv_cache_mb_per_4k(const GgufMetadata& meta) {
    const uint32_t head_dim = (meta.head_count > 0) ? (meta.embedding_length / meta.head_count) : 128;
    const double bytes = 2.0 * meta.block_count * meta.head_count_kv * head_dim * 4096.0 * 2.0;
    return bytes / (1024.0 * 1024.0);
}

std::vector<std::string> tokenize_stem(const std::string& filename, const AppConfig& app_cfg) {
    const std::string low = to_lower(filename);
    std::vector<std::string> raw;
    std::string cur;
    for (size_t i = 0; i < low.size(); ++i) {
        const char c = low[i];
        const bool is_alnum = std::isalnum(static_cast<unsigned char>(c)) != 0;
        const bool is_ver_dot = (c == '.' && i > 0 && i + 1 < low.size() &&
                                 std::isdigit(static_cast<unsigned char>(low[i - 1])) &&
                                 std::isdigit(static_cast<unsigned char>(low[i + 1])));
        if (is_alnum || is_ver_dot) {
            cur.push_back(c);
        } else if (!cur.empty()) {
            raw.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) raw.push_back(cur);

    std::vector<std::string> tokens;
    for (const auto& tok : raw) {
        if (tok.size() < 2) continue;
        bool is_generic = false;
        for (const auto& g : app_cfg.aux_rules.generic_tokens) {
            if (tok == to_lower(g)) {
                is_generic = true;
                break;
            }
        }
        if (!is_generic) {
            tokens.push_back(tok);
        }
    }
    return tokens;
}

bool is_param_size_token(const std::string& tok) {
    if (tok.size() < 2 || tok.back() != 'b') return false;
    size_t start = (tok.front() == 'a' && tok.size() >= 3) ? 1 : 0;
    bool has_digit = false;
    for (size_t i = start; i + 1 < tok.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(tok[i]))) {
            has_digit = true;
        } else if (tok[i] != '.') {
            return false;
        }
    }
    return has_digit;
}

bool has_conflicting_size_tags(const std::vector<std::string>& base_tokens,
                               const std::vector<std::string>& cand_tokens) {
    std::vector<std::string> base_sizes;
    std::vector<std::string> cand_sizes;
    for (const auto& t : base_tokens) {
        if (is_param_size_token(t)) base_sizes.push_back(t);
    }
    for (const auto& t : cand_tokens) {
        if (is_param_size_token(t)) cand_sizes.push_back(t);
    }
    if (base_sizes.empty() || cand_sizes.empty()) return false;
    for (const auto& bs : base_sizes) {
        for (const auto& cs : cand_sizes) {
            if (bs == cs) return false;
        }
    }
    return true;
}

int stem_overlap_score(const std::vector<std::string>& base_tokens,
                       const std::vector<std::string>& cand_tokens,
                       bool check_size_conflict = true) {
    if (check_size_conflict && has_conflicting_size_tags(base_tokens, cand_tokens)) {
        return -100;
    }
    int score = 0;
    for (const auto& bt : base_tokens) {
        for (const auto& ct : cand_tokens) {
            if (bt == ct) {
                score += is_param_size_token(bt) ? 8 : 12;
            } else if (bt.size() >= 4 && ct.size() >= 4 &&
                       !is_param_size_token(bt) && !is_param_size_token(ct) &&
                       (bt.find(ct) != std::string::npos || ct.find(bt) != std::string::npos)) {
                score += 5;
            }
        }
    }
    return score;
}

const ModelFileOverride* find_catalog_override(const AppConfig& app_cfg,
                                               const std::string& full_path,
                                               const std::string& filename) {
    if (auto it = app_cfg.catalog_overrides.find(full_path); it != app_cfg.catalog_overrides.end()) {
        return &it->second;
    }
    if (auto it = app_cfg.catalog_overrides.find(filename); it != app_cfg.catalog_overrides.end()) {
        return &it->second;
    }
    return nullptr;
}

// Returns 1 if explicit match, 0 if explicitly bound elsewhere / unassigned ("none"), -1 if automatic
int match_parent_override(const std::string& parent_override,
                          const std::string& base_path,
                          const std::string& base_filename) {
    if (parent_override.empty() || parent_override == "auto") return -1;
    if (parent_override == "*") return 1;
    if (parent_override == "none" || parent_override == "__unassigned__") return 0;
    const std::string ov_fname = fs::path(parent_override).filename().string();
    if (parent_override == base_path || parent_override == base_filename || ov_fname == base_filename) {
        return 1;
    }
    return 0;
}

GgufMetadata parse_gguf_binary(const std::string& model_path,
                               const AppConfig& app_cfg,
                               Logger* logger) {
    GgufMetadata meta;
    std::error_code ec;
    if (!fs::exists(model_path, ec) || !fs::is_regular_file(model_path, ec)) {
        return meta;
    }

    meta.file_size_bytes = fs::file_size(model_path, ec);
    meta.model_name = fs::path(model_path).filename().string();

    std::vector<char> io_buf(131072);
    std::ifstream in;
    in.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
    in.open(model_path, std::ios::binary);
    if (!in) {
        if (logger) logger->error("Unable to open GGUF model file: " + model_path);
        return meta;
    }

    char magic[4] = {0};
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        if (logger) logger->error("Invalid GGUF magic header in: " + model_path);
        return meta;
    }

    if (!read_pod(in, meta.version) || !read_pod(in, meta.tensor_count) || !read_pod(in, meta.kv_count)) {
        if (logger) logger->error("Truncated GGUF header in: " + model_path);
        return meta;
    }

    if (logger && (meta.version < 2 || meta.version > 3)) {
        logger->warn("Unexpected GGUF version " + std::to_string(meta.version) + "; attempting best-effort KV parse");
    }

    meta.valid_file = true;
    std::string general_type;
    std::string adapter_type;
    bool has_clip_kv = false;
    bool kv_ok = true;

    const uint64_t kv_limit = std::min<uint64_t>(meta.kv_count, 4096ULL);
    for (uint64_t i = 0; i < kv_limit; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_string(in, key) || !read_pod(in, vtype)) {
            kv_ok = false;
            break;
        }

        const std::string key_low = to_lower(key);
        if (key_low.rfind("clip.", 0) == 0) {
            has_clip_kv = true;
        }

        if (key == "general.architecture" && vtype == static_cast<uint32_t>(GgufType::STRING)) {
            read_string(in, meta.architecture);
        } else if (key == "general.type" && vtype == static_cast<uint32_t>(GgufType::STRING)) {
            read_string(in, general_type);
        } else if (key == "adapter.type" && vtype == static_cast<uint32_t>(GgufType::STRING)) {
            read_string(in, adapter_type);
        } else if (key == "general.name" && vtype == static_cast<uint32_t>(GgufType::STRING)) {
            std::string gname;
            if (read_string(in, gname) && !gname.empty()) meta.model_name = gname;
        } else if (key == "general.file_type" && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            uint32_t ft = 0;
            if (read_pod(in, ft)) meta.quant_type = map_file_type(ft);
        } else if (key.ends_with(".block_count") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.block_count);
        } else if (key.ends_with(".context_length") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.context_length);
        } else if (key.ends_with(".embedding_length") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.embedding_length);
        } else if (key.ends_with(".attention.head_count") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.head_count);
        } else if (key.ends_with(".attention.head_count_kv") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.head_count_kv);
        } else if (key.ends_with(".expert_count") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.expert_count);
            if (meta.expert_count > 1) meta.is_moe = true;
        } else if (key.ends_with(".expert_used_count") && vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            read_pod(in, meta.expert_used_count);
        } else if (ends_with_any(key_low, app_cfg.aux_rules.mtp_kv_suffixes) &&
                   vtype == static_cast<uint32_t>(GgufType::UINT32)) {
            uint32_t n_nextn = 0;
            if (read_pod(in, n_nextn) && n_nextn > 0) {
                meta.aux.has_embedded_mtp = true;
                meta.aux.nextn_predict_layers = n_nextn;
            }
        } else {
            if (!skip_value(in, vtype)) {
                kv_ok = false;
                break;
            }
        }
    }

    // Scan tensor info headers (zero tensor weights read) to confirm embedded MTP heads, Draft/Speculator, LoRA, or Vision projector roles
    bool has_vision_tensor = false;
    bool has_lora_tensor = false;
    bool has_draft_tensor = false;
    if (kv_ok && meta.kv_count <= kv_limit) {
        const uint64_t tensor_limit = std::min<uint64_t>(meta.tensor_count, 8192ULL);
        for (uint64_t t = 0; t < tensor_limit; ++t) {
            std::string tname;
            uint32_t n_dims = 0;
            if (!read_string(in, tname) || !read_pod(in, n_dims)) break;
            if (n_dims > 8) break;
            if (!in.seekg(static_cast<std::streamoff>(n_dims * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t)),
                          std::ios::cur)) {
                break;
            }
            const std::string tlow = to_lower(tname);
            if (contains_any(tlow, app_cfg.aux_rules.mtp_tensor_tokens)) {
                meta.aux.has_embedded_mtp = true;
                if (meta.aux.nextn_predict_layers == 0) meta.aux.nextn_predict_layers = 1;
            }
            if (contains_any(tlow, app_cfg.aux_rules.draft_tensor_tokens)) {
                has_draft_tensor = true;
            }
            if (tlow.rfind("v.", 0) == 0 || tlow.rfind("vision.", 0) == 0 || tlow.rfind("mm.", 0) == 0) {
                has_vision_tensor = true;
            }
            if (tlow.find(".lora_a") != std::string::npos || tlow.find(".lora_b") != std::string::npos) {
                has_lora_tensor = true;
            }
        }
    }

    const std::string fname_str = fs::path(model_path).filename().string();
    const std::string fname_low = to_lower(fname_str);
    const std::string gname_low = to_lower(meta.model_name);
    const std::string arch_low = to_lower(meta.architecture);
    const std::string gtype_low = to_lower(general_type);
    const std::string atype_low = to_lower(adapter_type);

    if (arch_low == "clip" || has_clip_kv || has_vision_tensor ||
        contains_any(fname_low, app_cfg.aux_rules.mmproj_tokens)) {
        meta.aux.gguf_role = "mmproj";
    } else if (gtype_low == "adapter" || atype_low == "lora" || has_lora_tensor ||
               contains_any(fname_low, app_cfg.aux_rules.lora_tokens)) {
        meta.aux.gguf_role = "lora";
    } else if (arch_low == "eagle" || arch_low == "speculator" || arch_low == "medusa" ||
               has_draft_tensor ||
               contains_any(fname_low, app_cfg.aux_rules.draft_tokens) ||
               contains_any(gname_low, app_cfg.aux_rules.draft_tokens) ||
               (meta.block_count > 0 && static_cast<int>(meta.block_count) <= app_cfg.aux_rules.draft_max_block_count)) {
        meta.aux.gguf_role = "draft";
    } else {
        meta.aux.gguf_role = "model";
    }

    if (const auto* ov = find_catalog_override(app_cfg, model_path, fname_str); ov && !ov->role.empty()) {
        meta.aux.gguf_role = ov->role;
    }

    if (arch_low.find("moe") != std::string::npos || arch_low.find("deepseek") != std::string::npos) {
        meta.is_moe = true;
    }

    meta.estimated_kv_cache_mb_per_4k = compute_kv_cache_mb_per_4k(meta);
    return meta;
}

} // namespace

GgufMetadata inspect_gguf(const std::string& model_path,
                          bool dry_run,
                          const AppConfig& app_cfg,
                          Logger& logger) {
    std::error_code ec;
    if (!fs::exists(model_path, ec)) {
        if (dry_run) {
            GgufMetadata meta;
            meta.valid_file = true;
            meta.simulated = true;
            infer_from_config_profile(model_path, app_cfg, meta);
            meta.estimated_kv_cache_mb_per_4k = compute_kv_cache_mb_per_4k(meta);
            logger.warn("Model file not found on disk; using config dry-run GGUF profile for: " + meta.model_name);
            return meta;
        }
        logger.error("GGUF model file does not exist: " + model_path);
        return GgufMetadata{};
    }

    GgufMetadata meta = parse_gguf_binary(model_path, app_cfg, &logger);
    if (!meta.valid_file) return meta;

    logger.trace("Parsed GGUF v" + std::to_string(meta.version) +
                 " role=" + meta.aux.gguf_role +
                 " tensors=" + std::to_string(meta.tensor_count) +
                 " kv=" + std::to_string(meta.kv_count) +
                 " arch=" + meta.architecture +
                 " moe=" + (meta.is_moe ? "yes" : "no") +
                 " mtp=" + (meta.aux.has_embedded_mtp ? "yes" : "no") +
                 " layers=" + std::to_string(meta.block_count));
    return meta;
}

ModelAuxiliaries discover_model_auxiliaries(const std::string& model_path,
                                            const GgufMetadata& base_meta,
                                            bool dry_run,
                                            const AppConfig& app_cfg,
                                            Logger& logger) {
    ModelAuxiliaries aux = base_meta.aux;
    std::error_code ec;
    fs::path model_p(model_path);
    fs::path base_dir = model_p.has_parent_path() ? model_p.parent_path() : fs::path(".");
    if ((!fs::exists(base_dir, ec) || !fs::is_directory(base_dir, ec)) && !app_cfg.models_dir.empty()) {
        base_dir = fs::path(app_cfg.models_dir);
    }

    if (!fs::exists(base_dir, ec) || !fs::is_directory(base_dir, ec)) {
        return aux;
    }

    std::string canonical_base;
    if (fs::exists(model_p, ec)) {
        canonical_base = fs::weakly_canonical(model_p, ec).string();
    }

    const std::string base_fname = model_p.filename().string();
    const auto base_tokens = tokenize_stem(base_fname, app_cfg);
    const int min_match = std::max(1, app_cfg.aux_rules.min_parent_match_score);

    std::set<std::string> search_dirs;
    for (const auto& sub : app_cfg.aux_rules.subfolders) {
        fs::path d = (sub == ".") ? base_dir : (base_dir / sub);
        if (fs::exists(d, ec) && fs::is_directory(d, ec)) {
            search_dirs.insert(fs::weakly_canonical(d, ec).string());
        }
    }

    int best_mmproj_score = -1;
    std::string best_mmproj;
    int best_draft_score = -1;
    std::string best_draft;
    std::vector<std::pair<int, std::string>> lora_candidates;

    for (const auto& dir_str : search_dirs) {
        for (const auto& entry : fs::directory_iterator(dir_str, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            const std::string ext = to_lower(entry.path().extension().string());
            if (ext != ".gguf") continue;

            const std::string cand_canon = fs::weakly_canonical(entry.path(), ec).string();
            if (!canonical_base.empty() && cand_canon == canonical_base) continue;

            const std::string cand_name = entry.path().filename().string();
            const std::string cand_low = to_lower(cand_name);
            const std::string parent_low = to_lower(entry.path().parent_path().filename().string());

            GgufMetadata cand_meta = parse_gguf_binary(cand_canon, app_cfg, nullptr);
            if (!cand_meta.valid_file) {
                if (!dry_run) continue;
                cand_meta.file_size_bytes = entry.file_size(ec);
                if (contains_any(cand_low, app_cfg.aux_rules.mmproj_tokens)) cand_meta.aux.gguf_role = "mmproj";
                else if (contains_any(cand_low, app_cfg.aux_rules.lora_tokens)) cand_meta.aux.gguf_role = "lora";
                else if (contains_any(cand_low, app_cfg.aux_rules.draft_tokens)) cand_meta.aux.gguf_role = "draft";
                else cand_meta.aux.gguf_role = "model";
            }

            if (cand_meta.aux.gguf_role == "ignored") continue;

            const auto* ov = find_catalog_override(app_cfg, cand_canon, cand_name);
            const int parent_ov = ov ? match_parent_override(ov->parent_model, canonical_base, base_fname) : -1;
            if (parent_ov == 0) continue;

            const auto cand_tokens = tokenize_stem(cand_name, app_cfg);
            const int overlap = stem_overlap_score(base_tokens, cand_tokens, true);
            const int draft_overlap = stem_overlap_score(base_tokens, cand_tokens, false);

            std::string eff_role = cand_meta.aux.gguf_role;
            if (eff_role == "model") {
                if (parent_low == "mmproj" || parent_low == "vision") eff_role = "mmproj";
                else if (parent_low == "lora" || parent_low == "loras" || parent_low == "adapters") eff_role = "lora";
                else if (parent_low == "draft" || parent_low == "drafters") eff_role = "draft";
            }

            if (eff_role == "mmproj") {
                if (parent_ov != 1 && overlap < min_match) continue;
                int score = (parent_ov == 1 ? 1000 : 0) + overlap + 5;
                if (score > best_mmproj_score) {
                    best_mmproj_score = score;
                    best_mmproj = cand_canon;
                }
            } else if (eff_role == "lora") {
                if (parent_ov != 1 && overlap < min_match) continue;
                int score = (parent_ov == 1 ? 1000 : 0) + overlap + 5;
                lora_candidates.emplace_back(score, cand_canon);
            } else if (eff_role == "draft" || eff_role == "model") {
                const bool explicit_draft = (eff_role == "draft");
                const bool small_companion =
                    !ov && base_meta.file_size_bytes > 0 && cand_meta.file_size_bytes > 0 &&
                    cand_meta.file_size_bytes <= static_cast<uint64_t>(app_cfg.aux_rules.draft_auto_max_mb * 1024.0 * 1024.0) &&
                    cand_meta.file_size_bytes * 3ULL <= base_meta.file_size_bytes;
                const bool same_arch = !base_meta.architecture.empty() &&
                                       to_lower(cand_meta.architecture) == to_lower(base_meta.architecture);
                if (parent_ov == 1 || (explicit_draft && draft_overlap >= min_match) ||
                    (small_companion && same_arch && draft_overlap >= min_match)) {
                    int score = (parent_ov == 1 ? 1000 : 0) + draft_overlap + (explicit_draft ? 15 : 0) + (same_arch ? 8 : 0);
                    if (score > best_draft_score) {
                        best_draft_score = score;
                        best_draft = cand_canon;
                    }
                }
            }
        }
    }

    if (!best_mmproj.empty()) {
        aux.discovered_mmproj = best_mmproj;
    }
    if (!best_draft.empty()) {
        aux.discovered_draft = best_draft;
    }
    std::sort(lora_candidates.begin(), lora_candidates.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& lc : lora_candidates) {
        aux.discovered_loras.push_back(lc.second);
    }

    if (!aux.discovered_mmproj.empty() || !aux.discovered_draft.empty() ||
        !aux.discovered_loras.empty() || aux.has_embedded_mtp) {
        logger.debug("Auxiliary discovery for " + base_fname + ":" +
                     " mtp=" + (aux.has_embedded_mtp ? ("yes(" + std::to_string(aux.nextn_predict_layers) + ")") : "no") +
                     " mmproj=" + (aux.discovered_mmproj.empty() ? "none" : fs::path(aux.discovered_mmproj).filename().string()) +
                     " draft=" + (aux.discovered_draft.empty() ? "none" : fs::path(aux.discovered_draft).filename().string()) +
                     " loras=" + std::to_string(aux.discovered_loras.size()));
    }
    return aux;
}

std::string scan_models_directory_json(const std::string& dir_path,
                                       const AppConfig& app_cfg,
                                       Logger& /*logger*/) {
    std::error_code ec;
    if (dir_path.empty() || !fs::exists(dir_path, ec) || !fs::is_directory(dir_path, ec)) {
        return "{\"dir\":\"" + json_escape(dir_path) + "\",\"exists\":false,\"models\":[],\"all_files\":[],\"aux_files\":{\"mmproj\":[],\"draft\":[],\"lora\":[]}}";
    }

    struct ScannedEntry {
        std::string path;
        std::string filename;
        std::string parent_name_lower;
        bool in_root = false;
        GgufMetadata meta;
        std::vector<std::string> stem_tokens;
        std::string detected_role;
        std::string effective_role;
        std::string override_parent;
        std::string resolved_parent;
    };

    std::vector<ScannedEntry> all_entries;
    std::set<std::string> seen_paths;
    std::vector<fs::path> scan_dirs;
    scan_dirs.push_back(fs::path(dir_path));
    for (const auto& sub : app_cfg.aux_rules.subfolders) {
        if (sub == ".") continue;
        fs::path sub_p = fs::path(dir_path) / sub;
        if (fs::exists(sub_p, ec) && fs::is_directory(sub_p, ec)) {
            scan_dirs.push_back(sub_p);
        }
    }

    for (size_t di = 0; di < scan_dirs.size(); ++di) {
        const bool is_root = (di == 0);
        for (const auto& entry : fs::directory_iterator(scan_dirs[di], ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (to_lower(entry.path().extension().string()) != ".gguf") continue;
            const std::string fpath = fs::weakly_canonical(entry.path(), ec).string();
            if (!seen_paths.insert(fpath).second) continue;
            GgufMetadata m = parse_gguf_binary(fpath, app_cfg, nullptr);
            if (!m.valid_file) continue;
            ScannedEntry se;
            se.path = fpath;
            se.filename = entry.path().filename().string();
            se.parent_name_lower = to_lower(entry.path().parent_path().filename().string());
            se.in_root = is_root;
            se.meta = std::move(m);
            se.stem_tokens = tokenize_stem(se.filename, app_cfg);

            se.detected_role = se.meta.aux.gguf_role;
            if (const auto* ov = find_catalog_override(app_cfg, se.path, se.filename)) {
                // parse_gguf_binary already overwrote gguf_role if override existed; recover pure heuristic role if needed
                const std::string fname_low = to_lower(se.filename);
                const std::string arch_low = to_lower(se.meta.architecture);
                if (contains_any(fname_low, app_cfg.aux_rules.mmproj_tokens) || arch_low == "clip") se.detected_role = "mmproj";
                else if (contains_any(fname_low, app_cfg.aux_rules.lora_tokens)) se.detected_role = "lora";
                else if (contains_any(fname_low, app_cfg.aux_rules.draft_tokens) ||
                         (se.meta.block_count > 0 && static_cast<int>(se.meta.block_count) <= app_cfg.aux_rules.draft_max_block_count)) {
                    se.detected_role = "draft";
                } else {
                    se.detected_role = "model";
                }
                se.effective_role = ov->role.empty() ? se.detected_role : ov->role;
                se.override_parent = ov->parent_model;
            } else {
                if (se.detected_role == "model") {
                    if (se.parent_name_lower == "mmproj" || se.parent_name_lower == "vision") se.detected_role = "mmproj";
                    else if (se.parent_name_lower == "lora" || se.parent_name_lower == "loras" || se.parent_name_lower == "adapters") se.detected_role = "lora";
                    else if (se.parent_name_lower == "draft" || se.parent_name_lower == "drafters") se.detected_role = "draft";
                }
                se.effective_role = se.detected_role;
            }
            all_entries.push_back(std::move(se));
        }
    }

    const int min_match = std::max(1, app_cfg.aux_rules.min_parent_match_score);
    const uint64_t draft_auto_bytes = static_cast<uint64_t>(std::max(1.0, app_cfg.aux_rules.draft_auto_max_mb) * 1024.0 * 1024.0);

    // Second-pass heuristic: small (< draft_auto_max_mb) model companion to a >=3x larger same-arch model with strong stem match -> draft
    for (auto& cand : all_entries) {
        if (cand.detected_role != "model" || cand.meta.file_size_bytes == 0 || cand.meta.file_size_bytes > draft_auto_bytes) {
            continue;
        }
        for (const auto& bigger : all_entries) {
            if (bigger.path == cand.path || bigger.effective_role != "model") continue;
            if (bigger.meta.file_size_bytes < cand.meta.file_size_bytes * 3ULL) continue;
            const bool same_arch = !bigger.meta.architecture.empty() &&
                                   to_lower(bigger.meta.architecture) == to_lower(cand.meta.architecture);
            if (!same_arch) continue;
            if (stem_overlap_score(bigger.stem_tokens, cand.stem_tokens, false) >= min_match) {
                cand.detected_role = "draft";
                if (!find_catalog_override(app_cfg, cand.path, cand.filename)) {
                    cand.effective_role = "draft";
                }
                break;
            }
        }
    }

    std::sort(all_entries.begin(), all_entries.end(),
              [](const ScannedEntry& a, const ScannedEntry& b) { return a.filename < b.filename; });

    std::vector<std::string> mmprojs;
    std::vector<std::string> loras;
    std::vector<std::string> drafts;
    std::vector<ScannedEntry*> base_models;

    for (auto& item : all_entries) {
        if (item.effective_role == "ignored") continue;
        if (item.effective_role == "mmproj") {
            mmprojs.push_back(item.path);
        } else if (item.effective_role == "lora") {
            loras.push_back(item.path);
        } else if (item.effective_role == "draft") {
            drafts.push_back(item.path);
        } else if (item.effective_role == "model" && item.in_root) {
            base_models.push_back(&item);
        }
    }

    std::ostringstream out;
    out << std::fixed << std::setprecision(1);
    out << "{\"dir\":\"" << json_escape(fs::weakly_canonical(dir_path, ec).string()) << "\","
        << "\"exists\":true,"
        << "\"models\":[";

    for (size_t i = 0; i < base_models.size(); ++i) {
        auto& item = *base_models[i];
        ModelAuxiliaries aux = item.meta.aux;

        int best_mmproj_score = -1;
        int best_draft_score = -1;
        std::vector<std::pair<int, std::string>> lora_candidates;

        for (auto& cand : all_entries) {
            if (cand.path == item.path || cand.effective_role == "ignored" || cand.effective_role == "model") {
                continue;
            }
            const int parent_ov = match_parent_override(cand.override_parent, item.path, item.filename);
            if (parent_ov == 0) continue;

            const bool is_draft_cand = (cand.effective_role == "draft");
            const int overlap = stem_overlap_score(item.stem_tokens, cand.stem_tokens, !is_draft_cand);
            if (parent_ov != 1 && overlap < min_match) continue;

            if (cand.effective_role == "mmproj") {
                int score = (parent_ov == 1 ? 1000 : 0) + overlap + 5;
                if (score > best_mmproj_score) {
                    best_mmproj_score = score;
                    aux.discovered_mmproj = cand.path;
                }
                if (cand.resolved_parent.empty()) cand.resolved_parent = item.filename;
            } else if (cand.effective_role == "lora") {
                int score = (parent_ov == 1 ? 1000 : 0) + overlap + 5;
                lora_candidates.emplace_back(score, cand.path);
                if (cand.resolved_parent.empty()) cand.resolved_parent = item.filename;
            } else if (cand.effective_role == "draft") {
                const bool same_arch = !item.meta.architecture.empty() &&
                                       to_lower(cand.meta.architecture) == to_lower(item.meta.architecture);
                int score = (parent_ov == 1 ? 1000 : 0) + overlap + 15 + (same_arch ? 8 : 0);
                if (score > best_draft_score) {
                    best_draft_score = score;
                    aux.discovered_draft = cand.path;
                }
                if (cand.resolved_parent.empty()) cand.resolved_parent = item.filename;
            }
        }

        std::sort(lora_candidates.begin(), lora_candidates.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& lc : lora_candidates) {
            aux.discovered_loras.push_back(lc.second);
        }

        if (i > 0) out << ",";
        out << "{"
            << "\"path\":\"" << json_escape(item.path) << "\","
            << "\"filename\":\"" << json_escape(item.filename) << "\","
            << "\"name\":\"" << json_escape(item.meta.model_name) << "\","
            << "\"architecture\":\"" << json_escape(item.meta.architecture) << "\","
            << "\"quantization\":\"" << json_escape(item.meta.quant_type) << "\","
            << "\"layers\":" << item.meta.block_count << ","
            << "\"is_moe\":" << (item.meta.is_moe ? "true" : "false") << ","
            << "\"expert_count\":" << item.meta.expert_count << ","
            << "\"size_mb\":" << (static_cast<double>(item.meta.file_size_bytes) / (1024.0 * 1024.0)) << ","
            << "\"has_embedded_mtp\":" << (aux.has_embedded_mtp ? "true" : "false") << ","
            << "\"nextn_predict_layers\":" << aux.nextn_predict_layers << ","
            << "\"discovered_mmproj\":\"" << json_escape(aux.discovered_mmproj) << "\","
            << "\"discovered_draft\":\"" << json_escape(aux.discovered_draft) << "\","
            << "\"discovered_loras\":[";
        for (size_t j = 0; j < aux.discovered_loras.size(); ++j) {
            if (j > 0) out << ",";
            out << "\"" << json_escape(aux.discovered_loras[j]) << "\"";
        }
        out << "]}";
    }

    out << "],\"all_files\":[";
    for (size_t i = 0; i < all_entries.size(); ++i) {
        const auto& item = all_entries[i];
        const std::string effective_parent = !item.override_parent.empty()
                                               ? item.override_parent
                                               : item.resolved_parent;
        if (i > 0) out << ",";
        out << "{"
            << "\"path\":\"" << json_escape(item.path) << "\","
            << "\"filename\":\"" << json_escape(item.filename) << "\","
            << "\"name\":\"" << json_escape(item.meta.model_name) << "\","
            << "\"architecture\":\"" << json_escape(item.meta.architecture) << "\","
            << "\"quantization\":\"" << json_escape(item.meta.quant_type) << "\","
            << "\"layers\":" << item.meta.block_count << ","
            << "\"is_moe\":" << (item.meta.is_moe ? "true" : "false") << ","
            << "\"expert_count\":" << item.meta.expert_count << ","
            << "\"size_mb\":" << (static_cast<double>(item.meta.file_size_bytes) / (1024.0 * 1024.0)) << ","
            << "\"detected_role\":\"" << json_escape(item.detected_role) << "\","
            << "\"effective_role\":\"" << json_escape(item.effective_role) << "\","
            << "\"override_parent\":\"" << json_escape(item.override_parent) << "\","
            << "\"resolved_parent\":\"" << json_escape(effective_parent) << "\","
            << "\"has_embedded_mtp\":" << (item.meta.aux.has_embedded_mtp ? "true" : "false") << ","
            << "\"nextn_predict_layers\":" << item.meta.aux.nextn_predict_layers << ","
            << "\"in_root\":" << (item.in_root ? "true" : "false")
            << "}";
    }

    auto write_str_arr = [&](const std::vector<std::string>& arr) {
        out << "[";
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out << ",";
            out << "\"" << json_escape(arr[i]) << "\"";
        }
        out << "]";
    };

    out << "],\"aux_files\":{\"mmproj\":";
    write_str_arr(mmprojs);
    out << ",\"draft\":";
    write_str_arr(drafts);
    out << ",\"lora\":";
    write_str_arr(loras);
    out << "}}";
    return out.str();
}

} // namespace llama_opt
