// flint_main.cpp - strata-flint command line.
//
//   strata-flint --info FILE                     header, metadata, geometry, tensor roles
//   strata-flint --ref FILE --tokens 1,2,3       CPU reference forward pass, prints top logits
//   strata-flint --ref FILE --tokens 1,2,3 --gen 8   ... and greedy continuation
//   strata-flint --serve --model FILE --ctx N     line protocol on stdin/stdout for serve/server.py
//
// --info is the tool that closes the open questions about the flint GGUF layout: it prints every
// metadata key, every tensor name, which role each tensor was matched to, and what could not be
// matched. Nothing is written and no tensor payload is read.
//
// --kv picks the KV cache storage: auto (the default) keeps float32 while the whole cache fits
// the device, else switches to IEEE half, else keeps half on the device and pages the rest to
// RAM; fp16 always stores IEEE half. --kv-mem N (MiB) caps the device-side KV pool early, which
// is how the paged path can be exercised on a card with room to spare.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "flint_arch.hpp"
#include "flint_gguf.hpp"
#include "flint_gpu_engine.hpp"
#include "flint_model.hpp"
#include "flint_ref.hpp"
#include "flint_serve.hpp"

namespace {

using namespace flint;

#ifndef FLINT_VERSION
#define FLINT_VERSION "0.1.92"
#endif

void usage() {
    std::fprintf(stderr,
                 "strata-flint - Recursive Flint / Flint v1.1 engine (CPU reference, CUDA, HIP, SYCL, Vulkan or Metal)\n"
                 "\n"
                 "  strata-flint --info FILE\n"
                 "  strata-flint --ref FILE --tokens 1,2,3 [--gen N] [--top K] [--positions N]\n"
                 "  strata-flint --gpu FILE --tokens 1,2,3 [--gen N] [--top K] [--positions N]\n"
                 "  strata-flint --parity FILE --tokens 1,2,3 [--tol 2e-3]\n"
                 "  strata-flint --serve --model FILE [--ctx N] [--parallel 1] [--kv auto|fp16] [--kv-mem N]\n"
                 "              [--rope half|interleaved] [--softcap X] [--verbose]\n"
                 "\n"
                 "  --info       print the header, metadata, geometry and tensor-role coverage\n"
                 "  --ref        run the CPU reference forward pass over the given token ids\n"
                 "  --gpu        run the GPU lane (the backend selected at build time; host emulation otherwise)\n"
                 "  --parity     run the reference and the GPU lane on the same tokens and compare\n"
                 "  --tol        largest allowed absolute logit difference for --parity (default 2e-3)\n"
                 "  --tokens     comma-separated token ids, fed in order from position 0\n"
                 "  --gen N      after the given tokens, generate N more tokens greedily\n"
                 "  --top K      print the K highest logits of the last position (default 5)\n"
                 "  --positions  position limit of the reference lane (default: the model's context)\n"
                 "  --rope       RoPE pairing: half (default) or interleaved\n"
                 "  --softcap    logits soft cap, 0 = none (default)\n"
                 "  --kv         KV cache storage for the GPU lane: auto (default) or fp16\n"
                 "  --kv-mem N   cap the device-side KV pool at N MiB (default: take what the device has left)\n"
                 "  --serve      serve mode: Strata engine line protocol on stdin/stdout (for serve/server.py)\n"
                 "  --model      model file for --serve (same as the positional FILE)\n"
                 "  --ctx N      context length used by --serve (default: the model's context)\n"
                 "  --version    print the engine version and exit\n");
}

std::string trim_number(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

void print_meta(const Model& m) {
    std::printf("metadata (%zu keys)\n", m.meta().size());
    for (const auto& kv : m.meta()) {
        const MetaValue& v = kv.second;
        if (v.kind == MetaValue::Kind::String) {
            std::printf("  %-52s %-7s \"%s\"\n", kv.first.c_str(), v.kind_name(), v.s.c_str());
        } else if (v.kind == MetaValue::Kind::Array) {
            std::printf("  %-52s array<%s>[%zu]", kv.first.c_str(), meta_kind_name(v.array_of), v.items.size());
            // Print short arrays in full; long ones only by length.
            if (v.items.size() <= 16) {
                std::printf(" =");
                for (const MetaValue& e : v.items) {
                    if (e.kind == MetaValue::Kind::String) std::printf(" \"%s\"", e.s.c_str());
                    else std::printf(" %s", trim_number(e.as_double()).c_str());
                }
            }
            std::printf("\n");
        } else {
            std::printf("  %-52s %-7s %s\n", kv.first.c_str(), v.kind_name(), trim_number(v.as_double()).c_str());
        }
    }
}

int cmd_info(const std::string& path) {
    Model m = Model::open(path);
    std::printf("file        %s\n", path.c_str());
    std::printf("shards      %zu\n", m.files().size());
    for (const auto& f : m.files()) {
        std::printf("  %s  version %u, %.2f GiB, %zu tensors, data at %llu, alignment %llu\n", f->path().c_str(), f->version(),
                    static_cast<double>(f->file_size()) / (1024.0 * 1024.0 * 1024.0), f->tensors().size(),
                    static_cast<unsigned long long>(f->data_start()), static_cast<unsigned long long>(f->alignment()));
    }
    std::printf("architecture %s\n", m.architecture().empty() ? "(absent)" : m.architecture().c_str());
    std::printf("name         %s\n", m.name().empty() ? "(absent)" : m.name().c_str());
    std::printf("tensors      %zu\n\n", m.tensors().size());

    print_meta(m);
    std::printf("\n");

    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    std::printf("geometry\n");
    std::printf("  layers %u, hidden %u, dense FFN %u, expert FFN %u, shared expert FFN %u\n", g.layers, g.hidden, g.dense_ffn,
                g.expert_ffn, g.shared_expert_ffn);
    std::printf("  heads %u x %u, KV heads %u, GQA group %u\n", g.heads, g.head_dim, g.kv_heads, g.kv_group());
    std::printf("  experts %u, per token %u, leading dense layers %u\n", g.experts, g.experts_per_tok, g.dense_layers);
    std::printf("  shared experts %u (width %u), router gating func %u, weight norm %s, weight scale %g\n", g.shared_expert_count,
                g.shared_expert_ffn, g.gating_func, g.expert_weights_norm ? "on" : "off", g.expert_weights_scale);
    std::printf("  vocab %u, context %u, sliding window %u, RoPE base %g, RMS eps %g\n", g.vocab, g.context, g.sliding_window,
                g.rope_theta, g.rms_eps);
    std::printf("  sinks %s, shared expert %s, logits soft cap %g\n", g.has_sinks ? "yes" : "unknown", g.has_shared_expert ? "yes" : "unknown",
                g.logit_softcap);

    std::printf("  layer schedule (F = full attention / NoPE, s = sliding / RoPE)\n   ");
    for (uint32_t l = 0; l < g.layers; ++l) {
        std::printf("%c", g.is_full[l] ? 'F' : 's');
        if ((l + 1) % 49 == 0) std::printf("\n   ");
    }
    std::printf("\n");

    std::printf("  sources\n");
    for (const std::string& n : notes) std::printf("    %s\n", n.c_str());
    for (const std::string& p : g.problems()) std::printf("    PROBLEM: %s\n", p.c_str());
    std::printf("\n");

    std::map<std::string, size_t> by_type;
    for (const Tensor& t : m.tensors()) ++by_type[t.type_name()];
    std::printf("tensor types\n");
    for (const auto& kv : by_type) std::printf("  %-10s %zu\n", kv.first.c_str(), kv.second);
    std::printf("\n");

    const Weights w(m, g);
    const Coverage c = w.coverage();
    std::printf("role coverage: %zu roles resolved", c.resolved);
    if (!c.missing.empty()) std::printf(", %zu missing", c.missing.size());
    if (!c.mismatched.empty()) std::printf(", %zu with an unexpected shape", c.mismatched.size());
    std::printf("\n");
    for (const std::string& s : c.missing) std::printf("  missing    %s\n", s.c_str());
    for (const std::string& s : c.mismatched) std::printf("  shape      %s\n", s.c_str());

    const std::vector<std::string> rest = w.unclaimed();
    std::printf("unclaimed tensor names: %zu\n", rest.size());
    for (const std::string& s : rest) std::printf("  %s\n", s.c_str());

    std::printf("\nall tensor names\n");
    for (const Tensor& t : m.tensors()) {
        std::printf("  %-44s %-8s [", t.name.c_str(), t.type_name());
        for (size_t k = 0; k < t.ne.size(); ++k) std::printf("%s%llu", k ? "," : "", static_cast<unsigned long long>(t.ne[k]));
        std::printf("]\n");
    }
    return (c.missing.empty() && c.mismatched.empty()) ? 0 : 2;
}

std::vector<uint32_t> parse_tokens(const std::string& s) {
    std::vector<uint32_t> out;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        const std::string item = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) out.push_back(static_cast<uint32_t>(std::strtoul(item.c_str(), nullptr, 10)));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

void print_top(const std::vector<float>& logits, uint32_t top, uint32_t position) {
    std::vector<uint32_t> order(logits.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    const uint32_t k = std::min<uint32_t>(top, static_cast<uint32_t>(order.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
    std::printf("position %u, top %u logits\n", position, k);
    for (uint32_t i = 0; i < k; ++i) std::printf("  %8u  %.6f\n", order[i], logits[order[i]]);
}

int cmd_gpu(const std::string& path, const std::vector<uint32_t>& tokens, uint32_t gen, uint32_t top, const GpuOptions& opt) {
    if (tokens.empty()) {
        std::fprintf(stderr, "--gpu needs --tokens\n");
        return 1;
    }
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    for (const std::string& p : g.problems()) std::fprintf(stderr, "geometry problem: %s\n", p.c_str());
    const Weights w(m, g);
    GpuEngine gpu(m, w, opt);
    std::printf("backend %s, %.1f MiB of device memory\n", gpu.backend(), static_cast<double>(gpu.device_bytes()) / (1024.0 * 1024.0));

    const std::vector<float>* logits = nullptr;
    for (uint32_t t : tokens) logits = &gpu.forward(t);
    print_top(*logits, top, gpu.position() - 1);

    if (gen > 0) {
        std::printf("greedy continuation:");
        for (uint32_t i = 0; i < gen; ++i) {
            const uint32_t next = gpu.greedy();
            std::printf(" %u", next);
            gpu.forward(next);
        }
        std::printf("\n");
    }
    return 0;
}

int cmd_parity(const std::string& path, const std::vector<uint32_t>& tokens, uint32_t top, float tol, const GpuOptions& gopt) {
    if (tokens.empty()) {
        std::fprintf(stderr, "--parity needs --tokens\n");
        return 1;
    }
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    const Weights w(m, g);

    RefOptions ropt;
    ropt.rope_interleaved = gopt.rope_interleaved;
    ropt.max_positions = gopt.max_positions;
    ropt.logit_softcap = gopt.logit_softcap;
    Reference ref(m, w, ropt);
    GpuEngine gpu(m, w, gopt);

    std::vector<float> a, b;
    for (uint32_t t : tokens) {
        a = ref.forward(t);
        b = gpu.forward(t);
        double worst = 0.0;
        for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
        std::printf("position %u token %u: max |reference - gpu| = %.3g, argmax %s\n", ref.position() - 1, t, worst,
                    ref.greedy() == gpu.greedy() ? "agrees" : "DIFFERS");
        if (worst > tol || ref.greedy() != gpu.greedy()) {
            std::fprintf(stderr, "parity failed at position %u (tolerance %g)\n", ref.position() - 1, tol);
            return 1;
        }
    }
    std::printf("parity holds for %zu tokens on the %s backend\n", tokens.size(), gpu.backend());
    print_top(a, top, ref.position() - 1);
    return 0;
}

int cmd_ref(const std::string& path, const std::vector<uint32_t>& tokens, uint32_t gen, uint32_t top, const RefOptions& opt) {
    if (tokens.empty()) {
        std::fprintf(stderr, "--ref needs --tokens\n");
        return 1;
    }
    Model m = Model::open(path);
    std::vector<std::string> notes;
    const Geometry g = geometry_from(m, notes);
    for (const std::string& p : g.problems()) std::fprintf(stderr, "geometry problem: %s\n", p.c_str());
    const Weights w(m, g);
    Reference ref(m, w, opt);

    uint32_t last = 0;
    const std::vector<float>* logits = nullptr;
    for (uint32_t t : tokens) {
        logits = &ref.forward(t);
        last = t;
    }
    (void)last;

    std::vector<uint32_t> order(logits->size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    const uint32_t k = std::min<uint32_t>(top, static_cast<uint32_t>(order.size()));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return (*logits)[a] != (*logits)[b] ? (*logits)[a] > (*logits)[b] : a < b; });
    std::printf("position %u, top %u logits\n", ref.position() - 1, k);
    for (uint32_t i = 0; i < k; ++i) std::printf("  %8u  %.6f\n", order[i], (*logits)[order[i]]);

    if (gen > 0) {
        std::printf("greedy continuation:");
        for (uint32_t i = 0; i < gen; ++i) {
            const uint32_t next = ref.greedy();
            std::printf(" %u", next);
            ref.forward(next);
        }
        std::printf("\n");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    bool info = false, ref = false, gpu = false, parity = false, serve = false, verbose = false;
    uint32_t serve_ctx = 0;
    std::vector<uint32_t> tokens;
    uint32_t gen = 0, top = 5;
    float tol = 2e-3f;
    RefOptions opt;
    GpuOptions gopt;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", name);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--info") {
            info = true;
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--model") {
            path = value("--model");
        } else if (a == "--ctx") {
            serve_ctx = static_cast<uint32_t>(std::strtoul(value("--ctx").c_str(), nullptr, 10));
        } else if (a == "--parallel") {
            if (std::strtoul(value("--parallel").c_str(), nullptr, 10) > 1) {
                std::fprintf(stderr, "strata-flint: --parallel > 1 is not supported yet (one request at a time)\n");
                return 1;
            }
        } else if (a == "--kv") {
            const std::string v = value("--kv");
            if (v == "auto") {
                gopt.kv = KvFormat::Auto;
            } else if (v == "fp16") {
                gopt.kv = KvFormat::Fp16;
            } else {
                std::fprintf(stderr, "strata-flint: --kv %s is not supported (only auto and fp16)\n", v.c_str());
                return 1;
            }
        } else if (a == "--kv-mem") {
            const std::string v = value("--kv-mem");
            char* end = nullptr;
            const double mib = std::strtod(v.c_str(), &end);
            if (end == v.c_str() || *end != '\0' || !(mib >= 0.0 && mib <= 1e9)) {
                std::fprintf(stderr, "--kv-mem takes a size in MiB (>= 0)\n");
                return 1;
            }
            gopt.kv_device_bytes = static_cast<size_t>(mib * (1024.0 * 1024.0));
        } else if (a == "--gpus") {
            if (std::strtoul(value("--gpus").c_str(), nullptr, 10) > 1) {
                std::fprintf(stderr, "strata-flint: --gpus > 1 is not supported yet\n");
                return 1;
            }
        } else if (a == "--ref") {
            ref = true;
        } else if (a == "--gpu") {
            gpu = true;
        } else if (a == "--parity") {
            parity = true;
        } else if (a == "--tol") {
            tol = std::strtof(value("--tol").c_str(), nullptr);
        } else if (a == "--tokens") {
            tokens = parse_tokens(value("--tokens"));
        } else if (a == "--gen") {
            gen = static_cast<uint32_t>(std::strtoul(value("--gen").c_str(), nullptr, 10));
        } else if (a == "--top") {
            top = static_cast<uint32_t>(std::strtoul(value("--top").c_str(), nullptr, 10));
        } else if (a == "--positions") {
            opt.max_positions = static_cast<uint32_t>(std::strtoul(value("--positions").c_str(), nullptr, 10));
            gopt.max_positions = opt.max_positions;
        } else if (a == "--rope") {
            const std::string v = value("--rope");
            if (v == "interleaved") {
                opt.rope_interleaved = true;
            } else if (v == "half") {
                opt.rope_interleaved = false;
            } else {
                std::fprintf(stderr, "--rope takes half or interleaved\n");
                return 1;
            }
            gopt.rope_interleaved = opt.rope_interleaved;
        } else if (a == "--softcap") {
            opt.logit_softcap = std::strtof(value("--softcap").c_str(), nullptr);
            gopt.logit_softcap = opt.logit_softcap;
        } else if (a == "--verbose") {
            verbose = true;
        } else if (a == "--version") {
            std::printf("strata-flint %s arch flint\n", FLINT_VERSION);
            return 0;
        } else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else if (!a.empty() && a[0] != '-' && path.empty()) {
            path = a;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            usage();
            return 1;
        }
    }
    opt.verbose = verbose;
    gopt.verbose = verbose;

    const int modes = (info ? 1 : 0) + (ref ? 1 : 0) + (gpu ? 1 : 0) + (parity ? 1 : 0) + (serve ? 1 : 0);
    if (path.empty() || modes != 1) {
        usage();
        return 1;
    }

    try {
        if (info) return cmd_info(path);
        if (ref) return cmd_ref(path, tokens, gen, top, opt);
        if (gpu) return cmd_gpu(path, tokens, gen, top, gopt);
        if (serve) {
            GpuOptions sopt = gopt;
            sopt.max_positions = serve_ctx;   // 0 = the model's own context, as before
            return flint_serve(path, sopt);
        }
        return cmd_parity(path, tokens, top, tol, gopt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-flint: %s\n", e.what());
        return 1;
    }
}
