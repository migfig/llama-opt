#pragma once

#include "types.hpp"
#include <chrono>
#include <fstream>
#include <mutex>
#include <string>

namespace llama_opt {

enum class LogTag {
    Info,
    Step,
    Ok,
    Warn,
    Error,
    Debug,
    Trace
};

class Logger {
public:
    Logger(Verbosity verbosity, bool use_color, bool show_progress);
    ~Logger();

    bool set_log_file(const std::string& path, bool append = false);
    void close_log_file();
    std::string log_file_path() const;

    void log(LogTag tag, Verbosity min_level, const std::string& message);
    void info(const std::string& message) { log(LogTag::Info, Verbosity::Normal, message); }
    void step(const std::string& message) { log(LogTag::Step, Verbosity::Normal, message); }
    void ok(const std::string& message) { log(LogTag::Ok, Verbosity::Normal, message); }
    void warn(const std::string& message) { log(LogTag::Warn, Verbosity::Normal, message); }
    void error(const std::string& message) { log(LogTag::Error, Verbosity::Quiet, message); }
    void debug(const std::string& message) { log(LogTag::Debug, Verbosity::Detailed, message); }
    void trace(const std::string& message) { log(LogTag::Trace, Verbosity::Trace, message); }

    void render_progress(int current_step,
                         int total_steps,
                         double step_eta_sec,
                         double total_eta_sec,
                         const std::string& label);

    void render_progress_fractional(double completed_steps_frac,
                                    int display_step,
                                    int total_steps,
                                    double step_eta_sec,
                                    double total_eta_sec,
                                    const std::string& label);

    void clear_progress_line();

    static std::string current_timestamp();
    static std::string format_duration(double seconds);

private:
    struct ProgressState {
        bool active = false;
        double ratio = 0.0;
        int display_step = 0;
        int total_steps = 0;
        double step_eta_sec = 0.0;
        double total_eta_sec = 0.0;
        std::string label;
    };

    Verbosity verbosity_;
    bool use_color_;
    bool show_progress_;
    bool is_tty_;
    bool progress_active_ = false;
    ProgressState last_progress_;
    std::ofstream log_file_;
    std::string log_file_path_;
    mutable std::mutex mu_;

    static std::string strip_ansi(const std::string& text);
    std::string build_progress_line(const ProgressState& st) const;
    std::string color_code(LogTag tag) const;
    std::string tag_label(LogTag tag) const;
};

} // namespace llama_opt
