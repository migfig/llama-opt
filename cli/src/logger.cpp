#include "logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <unistd.h>

namespace llama_opt {

Logger::Logger(Verbosity verbosity, bool use_color, bool show_progress)
    : verbosity_(verbosity),
      use_color_(use_color),
      show_progress_(show_progress),
      is_tty_(::isatty(STDOUT_FILENO) == 1) {}

Logger::~Logger() {
    close_log_file();
}

bool Logger::set_log_file(const std::string& path, bool append) {
    std::lock_guard<std::mutex> lock(mu_);
    if (log_file_.is_open()) {
        log_file_.flush();
        log_file_.close();
    }
    log_file_path_.clear();
    if (path.empty()) return false;
    std::ios::openmode mode = std::ios::out | (append ? std::ios::app : std::ios::trunc);
    log_file_.open(path, mode);
    if (!log_file_.is_open()) {
        return false;
    }
    log_file_path_ = path;
    return true;
}

void Logger::close_log_file() {
    std::lock_guard<std::mutex> lock(mu_);
    if (log_file_.is_open()) {
        log_file_.flush();
        log_file_.close();
    }
    log_file_path_.clear();
}

std::string Logger::log_file_path() const {
    std::lock_guard<std::mutex> lock(mu_);
    return log_file_path_;
}

std::string Logger::strip_ansi(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\033' && i + 1 < text.size() && text[i + 1] == '[') {
            i += 2;
            while (i < text.size() && text[i] != 'm' &&
                   !((text[i] >= 'A' && text[i] <= 'Z') || (text[i] >= 'a' && text[i] <= 'z'))) {
                ++i;
            }
            continue;
        }
        out.push_back(text[i]);
    }
    return out;
}

std::string Logger::current_timestamp() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t t = system_clock::to_time_t(now);
    std::tm tm_buf{};
    localtime_r(&t, &tm_buf);

    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << ms.count();
    return oss.str();
}

std::string Logger::format_duration(double seconds) {
    if (seconds < 0.0 || std::isnan(seconds) || std::isinf(seconds)) {
        return "--:--";
    }
    const long total = static_cast<long>(std::llround(seconds));
    const long hrs = total / 3600;
    const long mins = (total % 3600) / 60;
    const long secs = total % 60;

    std::ostringstream oss;
    if (hrs > 0) {
        oss << std::setw(2) << std::setfill('0') << hrs << ':'
            << std::setw(2) << std::setfill('0') << mins << ':'
            << std::setw(2) << std::setfill('0') << secs;
    } else {
        oss << std::setw(2) << std::setfill('0') << mins << ':'
            << std::setw(2) << std::setfill('0') << secs;
    }
    return oss.str();
}

std::string Logger::color_code(LogTag tag) const {
    if (!use_color_) return "";
    switch (tag) {
        case LogTag::Info:  return "\033[36m"; // cyan
        case LogTag::Step:  return "\033[34;1m"; // bold blue
        case LogTag::Ok:    return "\033[32;1m"; // bold green
        case LogTag::Warn:  return "\033[33;1m"; // bold yellow
        case LogTag::Error: return "\033[31;1m"; // bold red
        case LogTag::Debug: return "\033[35m";   // magenta
        case LogTag::Trace: return "\033[90m";   // bright black / gray
    }
    return "";
}

std::string Logger::tag_label(LogTag tag) const {
    switch (tag) {
        case LogTag::Info:  return "INFO ";
        case LogTag::Step:  return "STEP ";
        case LogTag::Ok:    return "OK   ";
        case LogTag::Warn:  return "WARN ";
        case LogTag::Error: return "ERR  ";
        case LogTag::Debug: return "DEBUG";
        case LogTag::Trace: return "TRACE";
    }
    return "INFO ";
}

std::string Logger::build_progress_line(const ProgressState& st) const {
    const double ratio = std::max(0.0, std::min(1.0, st.ratio));
    const int pct = static_cast<int>(std::llround(ratio * 100.0));
    constexpr int bar_width = 24;
    const int filled = static_cast<int>(std::llround(ratio * bar_width));

    std::string bar;
    for (int i = 0; i < bar_width; ++i) {
        bar += (i < filled) ? "#" : "-";
    }

    const std::string cyan = use_color_ ? "\033[36;1m" : "";
    const std::string green = use_color_ ? "\033[32m" : "";
    const std::string dim = use_color_ ? "\033[90m" : "";
    const std::string rst = use_color_ ? "\033[0m" : "";

    std::ostringstream oss;
    oss << dim << "[" << current_timestamp() << "]" << rst << " "
        << cyan << "PROGRESS" << rst << " [" << green << bar << rst << "] "
        << std::setw(3) << pct << "% "
        << "| Step " << st.display_step << "/" << st.total_steps
        << " | Step ETA " << format_duration(st.step_eta_sec)
        << " | Full ETA " << format_duration(st.total_eta_sec)
        << " | " << st.label;
    return oss.str();
}

void Logger::clear_progress_line() {
    std::lock_guard<std::mutex> lock(mu_);
    last_progress_.active = false;
    if (progress_active_ && is_tty_) {
        std::cout << "\r\033[2K" << std::flush;
        progress_active_ = false;
    }
}

void Logger::log(LogTag tag, Verbosity min_level, const std::string& message) {
    std::lock_guard<std::mutex> lock(mu_);
    const std::string ts = current_timestamp();
    const std::string label = tag_label(tag);

    if (log_file_.is_open()) {
        std::string clean = strip_ansi(message);
        while (!clean.empty() && (clean.back() == '\n' || clean.back() == '\r')) {
            clean.pop_back();
        }
        log_file_ << "[" << ts << "] [" << label << "] " << clean << "\n";
        log_file_.flush();
    }

    if (static_cast<int>(verbosity_) < static_cast<int>(min_level)) {
        return;
    }

    if (progress_active_ && is_tty_) {
        std::cout << "\r\033[2K";
    }

    const std::string dim = use_color_ ? "\033[90m" : "";
    const std::string rst = use_color_ ? "\033[0m" : "";
    const std::string col = color_code(tag);

    std::ostream& out = (tag == LogTag::Error) ? std::cerr : std::cout;
    out << dim << "[" << ts << "]" << rst << " "
        << col << "[" << label << "]" << rst << " "
        << message << "\n";

    // Keep global progress bar pinned at the bottom of interactive TTY terminals
    if (last_progress_.active && is_tty_ && show_progress_ && verbosity_ != Verbosity::Quiet) {
        std::cout << build_progress_line(last_progress_) << std::flush;
        progress_active_ = true;
    } else {
        out << std::flush;
        progress_active_ = false;
    }
}

void Logger::render_progress(int current_step,
                             int total_steps,
                             double step_eta_sec,
                             double total_eta_sec,
                             const std::string& label) {
    render_progress_fractional(
        static_cast<double>(current_step),
        current_step,
        total_steps,
        step_eta_sec,
        total_eta_sec,
        label);
}

void Logger::render_progress_fractional(double completed_steps_frac,
                                        int display_step,
                                        int total_steps,
                                        double step_eta_sec,
                                        double total_eta_sec,
                                        const std::string& label) {
    if (!show_progress_ || verbosity_ == Verbosity::Quiet || total_steps <= 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);

    last_progress_.active = true;
    last_progress_.ratio = std::max(0.0, std::min(1.0, completed_steps_frac / static_cast<double>(total_steps)));
    last_progress_.display_step = display_step;
    last_progress_.total_steps = total_steps;
    last_progress_.step_eta_sec = step_eta_sec;
    last_progress_.total_eta_sec = total_eta_sec;
    last_progress_.label = label;

    const std::string line = build_progress_line(last_progress_);

    if (is_tty_) {
        std::cout << "\r\033[2K" << line << std::flush;
        progress_active_ = true;
    } else {
        std::cout << line << "\n" << std::flush;
    }
}

} // namespace llama_opt
