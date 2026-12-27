#include "dmrg_log.h"

#include <filesystem>
#include <iostream>
#include <map>
#include <system_error>
#include <utility>

namespace {

const char* suffix_of(dmrg_log_tag t) {
    switch (t) {
    case dmrg_log_tag::canonical: return "_can";
    case dmrg_log_tag::scf:       return "_scf";
    case dmrg_log_tag::cdas:      return "_cdas";
    case dmrg_log_tag::dsrg:      return "_dsrg";
    default:                      return "";
    }
}

std::string  g_job = "nopt";
dmrg_log_tag g_tag = dmrg_log_tag::primary;
std::map<std::pair<dmrg_log_tag, std::string>, int> g_count;   // next file number per tag and label

} // namespace

void dmrg_log_set_job(const char* name) {
    const std::string n = (name != nullptr && *name != '\0') ? name : "nopt";
    if (n == g_job)
        return;
    g_job = n;
    g_count.clear();
}

void dmrg_log_set_tag(dmrg_log_tag tag) { g_tag = tag; }

dmrg_log_guard::dmrg_log_guard(bool fresh, const std::string& label, std::string& last) {
    std::string path;
    if (fresh) {
        last.clear(); // a failed open leaves no append target
        std::error_code ec;
        std::filesystem::create_directory("dmrg", ec);
        path = "dmrg/" + g_job + "_dmrg" + suffix_of(g_tag) + (label.empty() ? "" : label + "_") +
               std::to_string(g_count[{g_tag, label}]++) + ".log";
        file_.open(path, std::ios::out | std::ios::trunc);
    } else if (!last.empty()) {
        path = last;
        file_.open(path, std::ios::out | std::ios::app);
    }
    if (!file_.is_open())
        return;
    if (fresh)
        last = path;
    old_out_ = std::cout.rdbuf(file_.rdbuf());
    old_err_ = std::cerr.rdbuf(file_.rdbuf());
}

dmrg_log_guard::~dmrg_log_guard() {
    if (old_out_ != nullptr)
        std::cout.rdbuf(old_out_);
    if (old_err_ != nullptr)
        std::cerr.rdbuf(old_err_);
}
