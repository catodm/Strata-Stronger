// flint_serve.hpp - `strata-flint --serve`: Strata's engine line protocol over the Flint GPU lane.
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-flint --serve --model ...`
// with text pipes and talks to it in lines; the tokenizer, the chat template, tool-call parsing
// and the HTTP APIs stay in Python (ids in, ids out).
//
//   stdout, at start:   INFO engine=strata-flint-serve-0 arch=flint backend=<cuda|hip|sycl|vulkan|metal|host emulation> kv=<fp32|fp16> model=... layers=N vocab=N
//                       READY <max_context> stop
//   stdin, per request: GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N ignore_eos=0|1] id,id,...
//   stdout, per request: [RESUME n]                        (the reused prefix, before the first PP)
//                        PP <done> <total> <ms> <tok/s>   (prompt read; done counts the reused prefix too)
//                        T <id>                           (one line per generated token)
//                        DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|stopped> 0 0 <reused>
//   stdin, any time:    STOP (end the running request at the next token boundary: DONE ... stopped)
//                       QUIT (or EOF: exit)
//   errors:             ERR <text> (the engine stays up)
//
// Like the other Strata engine line protocols the engine is started once and keeps its KV cache.
// A request whose ids share a prefix with what is resident continues from there: the cache is
// rewound to the longest common prefix (one token short of the prompt when the whole prompt is
// resident, because the last token's logits are needed for sampling), the rest is read again and
// RESUME n says how many tokens were not. Anything else rewinds to 0, which is what reset() did.
// Unknown GEN keys are ignored.

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"
#include "flint_gpu_engine.hpp"
#include "flint_model.hpp"

namespace flint {

namespace serve_detail {

inline bool parse_u64(const std::string& s, uint64_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

inline bool parse_f64(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline uint32_t sample_token(const std::vector<float>& logits, double temperature, double top_p, int top_k, double min_p,
                             std::mt19937_64& rng) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) best = i;
    }
    if (!(temperature > 0.0)) return best;

    const uint32_t n = static_cast<uint32_t>(logits.size());
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    const uint32_t k = static_cast<uint32_t>(std::max(1, std::min<int>(top_k > 0 ? top_k : static_cast<int>(n), static_cast<int>(n))));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });

    const float top = logits[order[0]];
    std::vector<double> w(k);
    double sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        const double z = static_cast<double>(logits[order[i]] - top) / temperature;
        w[i] = std::exp(z);
        sum += w[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return order[0];

    // min_p drops candidates below min_p * p(top); top_p keeps the smallest prefix whose probability reaches top_p.
    double kept = 0.0;
    const double floor_w = min_p > 0.0 ? min_p * (w[0] / sum) : 0.0;
    double cumulative = 0.0;
    uint32_t last = 0;
    for (uint32_t i = 0; i < k; ++i) {
        const double p = w[i] / sum;
        if (i > 0 && p < floor_w) break;
        kept += w[i];
        cumulative += p;
        last = i;
        if (cumulative >= top_p) break;
    }
    if (!(kept > 0.0)) return order[0];
    std::uniform_real_distribution<double> dist(0.0, kept);
    double draw = dist(rng);
    for (uint32_t i = 0; i <= last; ++i) {
        draw -= w[i];
        if (draw <= 0.0) return order[i];
    }
    return order[last];
}

// The number of prompt tokens a new request can continue from: the longest common prefix of the
// resident sequence and the new ids, one token short of the prompt when the whole prompt is
// already resident (the logits of its last token are needed to sample, so that one is read again).
inline uint32_t resume_start(const std::vector<uint32_t>& resident, const std::vector<uint32_t>& ids) {
    if (resident.empty() || ids.empty()) return 0;
    size_t common = 0;
    const size_t m = std::min(resident.size(), ids.size());
    while (common < m && resident[common] == ids[common]) ++common;
    return static_cast<uint32_t>(std::min(common, ids.size() - 1));
}

}  // namespace serve_detail

// Runs the line protocol until EOF / QUIT. Returns the process exit code (0 on a clean exit).
inline int flint_serve(const std::string& path, const GpuOptions& options) {
    Model model = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(model, notes);
    for (const std::string& p : g.problems()) std::fprintf(stderr, "geometry problem: %s\n", p.c_str());
    const Weights weights(model, g);

    GpuOptions opt = options;
    if (opt.max_positions == 0 || opt.max_positions > g.context) opt.max_positions = g.context;
    GpuEngine gpu(model, weights, opt);
    const uint32_t max_ctx = opt.max_positions;

    uint32_t eos = UINT32_MAX;
    if (model.has_meta("tokenizer.ggml.eos_token_id")) {
        eos = static_cast<uint32_t>(model.meta_u64("tokenizer.ggml.eos_token_id", 0));
    }

    std::printf("INFO engine=strata-flint-serve-0 arch=flint backend=%s kv=%s model=%s layers=%u vocab=%u\n", gpu.backend(),
                gpu.kv_fp16() ? "fp16" : "fp32", path.c_str(), g.layers, g.vocab);
    std::printf("READY %u stop\n", max_ctx);
    std::fflush(stdout);

    struct Cmd {
        uint64_t seq = 0;
        std::string line;
    };
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Cmd> cmds;
    bool eof = false;
    std::atomic<uint64_t> gen_seq{0};
    std::atomic<uint64_t> stop_seq{0};
    std::atomic<bool> quit_requested{false};

    std::thread reader([&]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n' || ln.back() == ' ')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                stop_seq.store(gen_seq.load(std::memory_order_acquire), std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lock(mu);
                    cmds.push_back({0, ln});
                }
                cv.notify_all();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) seq = gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            {
                std::lock_guard<std::mutex> lock(mu);
                cmds.push_back({seq, std::move(ln)});
            }
            cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lock(mu);
            eof = true;
        }
        cv.notify_all();
    });

    int exit_code = 0;
    std::vector<uint32_t> seq;   // the tokens resident in the KV cache, in order
    for (;;) {
        Cmd cmd;
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&]() { return !cmds.empty() || eof; });
            if (cmds.empty()) break;
            cmd = std::move(cmds.front());
            cmds.pop_front();
        }
        const std::string& line = cmd.line;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) {
            std::printf("ERR unsupported command\n");
            std::fflush(stdout);
            continue;
        }
        const uint64_t my_seq = cmd.seq;
        auto stopped = [&]() {
            return quit_requested.load(std::memory_order_acquire) || stop_seq.load(std::memory_order_acquire) >= my_seq;
        };

        // GEN <max_new> [key=value ...] id,id,...
        const std::string rest = line.substr(4);
        size_t pos = 0;
        while (pos < rest.size() && rest[pos] == ' ') ++pos;
        size_t end = rest.find(' ', pos);
        const std::string max_new_str = rest.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        uint64_t max_new_u = 0;
        if (!serve_detail::parse_u64(max_new_str, max_new_u)) {
            std::printf("ERR invalid_max_new\n");
            std::fflush(stdout);
            continue;
        }
        if (max_new_u > 1'000'000) max_new_u = 1'000'000;
        int max_new = static_cast<int>(max_new_u);

        double temperature = 0.0, top_p = 1.0, min_p = 0.0;
        int top_k = 0;
        uint64_t seed = 0;
        bool ignore_eos = false, prefill_only = false;
        std::string csv;
        pos = end == std::string::npos ? rest.size() : end + 1;
        while (pos < rest.size()) {
            while (pos < rest.size() && rest[pos] == ' ') ++pos;
            if (pos >= rest.size()) break;
            end = rest.find(' ', pos);
            const std::string tok = rest.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            pos = end == std::string::npos ? rest.size() : end + 1;
            const size_t eq = tok.find('=');
            if (eq == std::string::npos) {
                csv = tok;
                continue;
            }
            const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
            double d = 0.0;
            uint64_t u = 0;
            if (k == "temperature" || k == "temp") {
                if (serve_detail::parse_f64(v, d)) temperature = d;
            } else if (k == "top_p") {
                if (serve_detail::parse_f64(v, d)) top_p = d;
            } else if (k == "min_p") {
                if (serve_detail::parse_f64(v, d)) min_p = d;
            } else if (k == "top_k") {
                if (serve_detail::parse_u64(v, u)) top_k = static_cast<int>(std::min<uint64_t>(u, 1000000));
            } else if (k == "seed") {
                if (serve_detail::parse_u64(v, u)) seed = u;
            } else if (k == "ignore_eos") {
                ignore_eos = v != "0" && v != "false";
            } else if (k == "prefill") {
                prefill_only = v != "0";
            }
            // Unknown keys are ignored (older engines do the same).
        }
        if (prefill_only) max_new = 0;
        if (temperature < 0.0) temperature = 0.0;
        if (top_p <= 0.0 || top_p > 1.0) top_p = 1.0;
        if (min_p < 0.0) min_p = 0.0;
        if (min_p > 1.0) min_p = 1.0;

        std::vector<uint32_t> ids;
        bool bad_id = false;
        size_t p = 0;
        while (p < csv.size()) {
            const size_t comma = csv.find(',', p);
            const std::string item = csv.substr(p, comma == std::string::npos ? std::string::npos : comma - p);
            p = comma == std::string::npos ? csv.size() : comma + 1;
            if (item.empty()) continue;
            uint64_t v = 0;
            if (!serve_detail::parse_u64(item, v) || v >= g.vocab) {
                bad_id = true;
                break;
            }
            ids.push_back(static_cast<uint32_t>(v));
        }
        if (bad_id || ids.empty()) {
            std::printf("ERR invalid_token\n");
            std::fflush(stdout);
            continue;
        }
        if (ids.size() + static_cast<size_t>(std::max(0, max_new)) > max_ctx) {
            std::printf("ERR prompt_exceeds_ctx\n");
            std::fflush(stdout);
            continue;
        }

        const auto t_start = std::chrono::steady_clock::now();
        auto elapsed_ms = [&](std::chrono::steady_clock::time_point a) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        };

        // Prefix reuse: continue from the longest common prefix of the resident sequence and this
        // prompt. One token short of the prompt when the whole prompt is resident, so the logits
        // of its last token are produced again; RESUME n tells the server what was not read.
        const uint32_t start = serve_detail::resume_start(seq, ids);
        if (start < gpu.position()) gpu.rewind(start);
        if (start > 0) {
            std::printf("RESUME %u\n", start);
            std::fflush(stdout);
        }
        seq.assign(ids.begin(), ids.begin() + start);   // the resident prefix of this request

        bool failed = false, cancelled = false;
        try {
            const size_t total = ids.size();
            for (size_t i = start; i < total; ++i) {
                if (stopped()) {
                    cancelled = true;
                    break;
                }
                gpu.forward(ids[i]);
                seq.push_back(ids[i]);
                if ((i + 1) % 8 == 0 || i + 1 == total) {
                    const double ms = elapsed_ms(t_start);
                    const double read = static_cast<double>(i + 1 - start);
                    const double tps = ms > 0.0 ? read * 1000.0 / ms : 0.0;
                    std::printf("PP %zu %zu %.2f %.2f\n", i + 1, total, ms, tps);
                    std::fflush(stdout);
                }
            }
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            failed = true;
        }
        const double prompt_ms = elapsed_ms(t_start);
        if (failed) continue;
        if (cancelled) {
            std::printf("DONE 0 %zu %.2f 0.00 stopped 0 0 %u\n", ids.size(), prompt_ms, start);
            std::fflush(stdout);
            continue;
        }

        std::mt19937_64 rng(seed ? seed : (static_cast<uint64_t>(std::random_device{}()) << 32) ^ 0x9e3779b97f4a7c15ULL);
        const auto decode_start = std::chrono::steady_clock::now();
        uint32_t made = 0;
        uint32_t next = 0;
        const char* finish = "length";
        try {
            for (int i = 0; i < max_new; ++i) {
                if (stopped()) {
                    finish = "stopped";
                    break;
                }
                next = serve_detail::sample_token(gpu.logits(), temperature, top_p, top_k, min_p, rng);
                std::printf("T %u\n", next);
                std::fflush(stdout);
                ++made;
                if (!ignore_eos && eos != UINT32_MAX && next == eos) {
                    finish = "stop";
                    break;
                }
                if (i + 1 < max_new) {
                    gpu.forward(next);
                    seq.push_back(next);
                }
            }
        } catch (const std::exception& e) {
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
            std::printf("DONE %u %zu %.2f %.2f stopped 0 0 %u\n", made, ids.size(), prompt_ms, elapsed_ms(decode_start), start);
            std::fflush(stdout);
            continue;
        }
        const double decode_ms = elapsed_ms(decode_start);
        std::printf("DONE %u %zu %.2f %.2f %s 0 0 %u\n", made, ids.size(), prompt_ms, decode_ms, finish, start);
        std::fflush(stdout);
    }

    quit_requested.store(true, std::memory_order_release);
    if (reader.joinable()) reader.join();
    return exit_code;
}

}  // namespace flint
