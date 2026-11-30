#include "hardware.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <sys/resource.h>
#include <sys/utsname.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace llama_opt {

namespace {

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::string run_capture(const std::string& cmd) {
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

long parse_cache_kb(const std::string& raw) {
    std::string s = trim(raw);
    if (s.empty()) return 0;
    char unit = s.back();
    long mult = 1;
    if (unit == 'K' || unit == 'k') {
        s.pop_back();
        mult = 1;
    } else if (unit == 'M' || unit == 'm') {
        s.pop_back();
        mult = 1024;
    }
    try {
        return std::stol(s) * mult;
    } catch (...) {
        return 0;
    }
}

void detect_linux_cpu_and_cache(HardwareProfile& hw) {
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo) {
        std::string line;
        std::set<std::string> phys_core_keys;
        std::string current_phys_id = "0";
        std::string current_core_id;
        int processors = 0;

        while (std::getline(cpuinfo, line)) {
            const auto colon = line.find(':');
            if (colon == std::string::npos) {
                if (!current_core_id.empty()) {
                    phys_core_keys.insert(current_phys_id + ":" + current_core_id);
                    current_core_id.clear();
                }
                continue;
            }
            std::string key = trim(line.substr(0, colon));
            std::string val = trim(line.substr(colon + 1));

            if (key == "processor") {
                ++processors;
            } else if ((key == "model name" || key == "Hardware") && hw.cpu_model.empty()) {
                hw.cpu_model = val;
            } else if (key == "physical id") {
                current_phys_id = val;
            } else if (key == "core id") {
                current_core_id = val;
            } else if (key == "flags" || key == "Features") {
                std::istringstream iss(val);
                std::string flag;
                while (iss >> flag) {
                    if (flag == "avx2") hw.has_avx2 = true;
                    else if (flag == "avx512f") hw.has_avx512 = true;
                    else if (flag == "fma") hw.has_fma = true;
                    else if (flag == "f16c") hw.has_f16c = true;
                    else if (flag == "avx_vnni" || flag == "avx512_vnni") hw.has_vnni = true;
                    else if (flag == "amx_tile") hw.has_amx = true;
                    else if (flag == "asimd" || flag == "neon") hw.has_neon = true;
                }
            }
        }
        if (!current_core_id.empty()) {
            phys_core_keys.insert(current_phys_id + ":" + current_core_id);
        }
        if (processors > 0) hw.logical_threads = processors;
        if (!phys_core_keys.empty()) {
            hw.physical_cores = static_cast<int>(phys_core_keys.size());
        } else {
            hw.physical_cores = std::max(1, hw.logical_threads / 2);
        }
    }

    if (hw.logical_threads <= 0) {
        long n = ::sysconf(_SC_NPROCESSORS_ONLN);
        hw.logical_threads = n > 0 ? static_cast<int>(n) : 1;
        hw.physical_cores = std::max(1, hw.logical_threads);
    }

    // Cache hierarchy from sysfs
    for (int idx = 0; idx < 6; ++idx) {
        std::string base = "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx);
        std::ifstream lvl_f(base + "/level");
        std::ifstream type_f(base + "/type");
        std::ifstream size_f(base + "/size");
        if (!lvl_f || !type_f || !size_f) continue;

        int level = 0;
        std::string ctype, csize;
        lvl_f >> level;
        std::getline(type_f, ctype);
        std::getline(size_f, csize);
        ctype = trim(ctype);
        long kb = parse_cache_kb(csize);

        if (level == 1 && ctype == "Data") hw.l1d_kb = kb;
        else if (level == 2) hw.l2_kb = kb;
        else if (level == 3) hw.l3_kb = kb;
    }

    // NUMA nodes
    std::error_code ec;
    int numa = 0;
    if (fs::exists("/sys/devices/system/node", ec)) {
        for (const auto& entry : fs::directory_iterator("/sys/devices/system/node", ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("node", 0) == 0) ++numa;
        }
    }
    hw.numa_nodes = std::max(1, numa);

    // Memory from /proc/meminfo
    std::ifstream meminfo("/proc/meminfo");
    if (meminfo) {
        std::string line;
        long total_kb = 0;
        long avail_kb = 0;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                std::istringstream iss(line.substr(9));
                iss >> total_kb;
            } else if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                iss >> avail_kb;
            }
        }
        hw.ram_total_gb = static_cast<double>(total_kb) / (1024.0 * 1024.0);
        hw.ram_available_gb = static_cast<double>(avail_kb > 0 ? avail_kb : total_kb) / (1024.0 * 1024.0);
    }
}

void detect_gpus(HardwareProfile& hw, const AppConfig& cfg, Logger& logger) {
    // 1. NVIDIA CUDA via nvidia-smi
    if (::system("command -v nvidia-smi >/dev/null 2>&1") == 0) {
        std::string out = run_capture(
            "nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits 2>/dev/null");
        std::istringstream iss(out);
        std::string line;
        while (std::getline(iss, line)) {
            line = trim(line);
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string name, total_s, free_s, cc;
            std::getline(ss, name, ',');
            std::getline(ss, total_s, ',');
            std::getline(ss, free_s, ',');
            std::getline(ss, cc, ',');

            GpuInfo g;
            g.vendor = "NVIDIA";
            g.name = trim(name);
            g.backend = "cuda";
            g.compute_capability = trim(cc);
            try { g.vram_total_mb = std::stod(trim(total_s)); } catch (...) {}
            try { g.vram_free_mb = std::stod(trim(free_s)); } catch (...) {}
            hw.gpus.push_back(g);
        }
        if (!hw.gpus.empty()) {
            logger.debug("Detected " + std::to_string(hw.gpus.size()) + " NVIDIA CUDA GPU(s) via nvidia-smi");
            return;
        }
    }

    // 2. AMD ROCm via sysfs VRAM counters + rocm-smi
    if (::system("command -v rocm-smi >/dev/null 2>&1") == 0) {
        std::string out = run_capture("rocm-smi --showproductname --showmeminfo vram 2>/dev/null");
        if (!out.empty()) {
            GpuInfo g;
            g.vendor = "AMD";
            g.name = "AMD ROCm Accelerator";
            g.backend = "rocm";
            double total_mb = 0.0;
            double used_mb = 0.0;
            std::error_code ec;
            if (fs::exists("/sys/class/drm", ec)) {
                for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
                    fs::path total_p = entry.path() / "device" / "mem_info_vram_total";
                    fs::path used_p = entry.path() / "device" / "mem_info_vram_used";
                    if (fs::exists(total_p, ec)) {
                        std::ifstream tf(total_p);
                        uint64_t bytes = 0;
                        if (tf >> bytes && bytes > 0) {
                            total_mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
                            if (fs::exists(used_p, ec)) {
                                std::ifstream uf(used_p);
                                uint64_t ubytes = 0;
                                if (uf >> ubytes) {
                                    used_mb = static_cast<double>(ubytes) / (1024.0 * 1024.0);
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if (total_mb > 0.0) {
                g.vram_total_mb = total_mb;
                g.vram_free_mb = std::max(0.0, total_mb - used_mb);
            } else {
                g.vram_total_mb = cfg.tuning.rocm_fallback_vram_mb;
                g.vram_free_mb = cfg.tuning.rocm_fallback_free_mb;
            }
            hw.gpus.push_back(g);
            logger.debug("Detected AMD ROCm GPU via rocm-smi");
            return;
        }
    }

    // 3. Apple Silicon Metal check
#ifdef __APPLE__
    std::string brand = run_capture("sysctl -n machdep.cpu.brand_string 2>/dev/null");
    if (brand.find("Apple") != std::string::npos) {
        GpuInfo g;
        g.vendor = "Apple";
        g.name = trim(brand) + " Integrated GPU";
        g.backend = "metal";
        g.vram_total_mb = hw.ram_total_gb * 1024.0 * 0.75;
        g.vram_free_mb = hw.ram_available_gb * 1024.0 * 0.75;
        hw.gpus.push_back(g);
        return;
    }
#endif
}

} // namespace

HardwareProfile discover_hardware(const AppConfig& cfg, Logger& logger) {
    HardwareProfile hw;

    struct utsname uts{};
    if (::uname(&uts) == 0) {
        hw.os_name = uts.sysname;
        hw.arch = uts.machine;
    } else {
        hw.os_name = "Unknown";
        hw.arch = "x86_64";
    }

    detect_linux_cpu_and_cache(hw);
    if (hw.cpu_model.empty()) {
        hw.cpu_model = hw.arch + " Processor";
    }

    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
        if (rl.rlim_cur == RLIM_INFINITY) {
            hw.memlock_limit_mb = -1.0;
        } else {
            hw.memlock_limit_mb = static_cast<double>(rl.rlim_cur) / (1024.0 * 1024.0);
        }
    }

    detect_gpus(hw, cfg, logger);

    logger.trace("Hardware profile raw: OS=" + hw.os_name + " arch=" + hw.arch +
                 " cores=" + std::to_string(hw.physical_cores) + "/" + std::to_string(hw.logical_threads) +
                 " RAM=" + std::to_string(hw.ram_total_gb) + "GB");
    return hw;
}

std::string format_hardware_summary(const HardwareProfile& hw) {
    std::ostringstream oss;
    oss.precision(1);
    oss << std::fixed;
    oss << hw.os_name << " (" << hw.arch << ") | CPU: " << hw.cpu_model
        << " [" << hw.physical_cores << "C/" << hw.logical_threads << "T";
    if (hw.numa_nodes > 1) oss << ", " << hw.numa_nodes << " NUMA";
    oss << "] | SIMD: ";
    std::vector<std::string> simd;
    if (hw.has_avx512) simd.push_back("AVX-512");
    if (hw.has_avx2) simd.push_back("AVX2");
    if (hw.has_fma) simd.push_back("FMA");
    if (hw.has_f16c) simd.push_back("F16C");
    if (hw.has_vnni) simd.push_back("VNNI");
    if (hw.has_amx) simd.push_back("AMX");
    if (hw.has_neon) simd.push_back("NEON");
    if (simd.empty()) simd.push_back("Baseline");
    for (size_t i = 0; i < simd.size(); ++i) {
        if (i > 0) oss << "+";
        oss << simd[i];
    }
    oss << " | RAM: " << hw.ram_available_gb << "/" << hw.ram_total_gb << " GB";
    if (hw.gpus.empty()) {
        oss << " | GPU: None (CPU inference)";
    } else {
        oss << " | GPU: " << hw.gpus[0].name << " (" << hw.gpus[0].backend
            << ", " << static_cast<long>(hw.gpus[0].vram_total_mb) << " MB VRAM)";
    }
    return oss.str();
}

} // namespace llama_opt
