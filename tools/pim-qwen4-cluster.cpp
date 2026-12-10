// pim-qwen4-cluster: Qwen4 on several nodes (docs/PLAN.md step 9.4), or on one for reference.
//
//   pim-qwen4-cluster <model.pim> --ngram <prefix> --peers host:port,host:port,.. --rank K [--placement plans/placement.json]
//       [--prompt text] [--tokens N] [--threads T] [--topk 64] [--spin] [--algo direct|rsag]
//       [--dump out.bin] [--compare ref.bin]
//   pim-qwen4-cluster <model.pim> --ngram <prefix> --single [--dump out.bin] ...
//
// One process per node, the same command line apart from --rank (rank K listens on peers[K]). Node K of N reads the
// n-gram files <prefix>-node<j>.ngram for j in [4K/N, 4(K+1)/N). Rank 0 tokenizes the prompt, feeds it a token at a
// time, then decodes N tokens greedily; the other ranks serve it and print their own profile. With --dump rank 0
// writes the tokens and every position's full logits (the head's logits all gathered: topk is 0 then); --compare
// reads such a file made by --single and feeds its tokens, then reports the logits' difference, KL and argmax
// agreement against it.
#include "model_file.hpp"
#include "net.hpp"
#include "qwen4_engine.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace pi;
using Clock = std::chrono::steady_clock;

static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    for (size_t i; (i = s.find(sep, start)) != std::string::npos; start = i + 1) out.push_back(s.substr(start, i - start));
    out.push_back(s.substr(start));
    return out;
}

// A field of /proc/self/status in MB (VmRSS, VmSwap), 0 where there is none.
static size_t statusMb(const char *field) {
    std::FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    const size_t n = std::strlen(field);
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, field, n) == 0) kb = std::strtoul(line + n, nullptr, 10);
    std::fclose(f);
    return kb >> 10;
}
static size_t residentMb() { return statusMb("VmRSS:"); }

static double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * double(v.size())))];
}

static void printProfile(const Qwen4Engine &engine, const char *who) {
    const Qwen4Engine::Profile &p = engine.profile();
    if (!p.tokens) return;
    double sum = 0;
    for (int k = 0; k < Qwen4Engine::kParts; k++) sum += p.seconds[k];
    std::printf("[%s] %zu tokens, %.2f ms/token in the engine\n", who, p.tokens, 1e3 * sum / double(p.tokens));
    for (int k = 0; k < Qwen4Engine::kParts; k++)
        std::printf("[%s]   %-28s %7.2f ms/token  %4.1f%%\n", who, Qwen4Engine::partName(k), 1e3 * p.seconds[k] / double(p.tokens),
            100 * p.seconds[k] / sum);
    if (engine.mesh()) {
        const Mesh &m = *engine.mesh();
        for (int k = 0; k < Mesh::kKinds; k++) {
            const Mesh::Stats &s = m.stats(Mesh::Kind(k));
            if (!s.calls) continue;
            std::printf("[%s]   %-10s %7.1f calls/token, %8.1f us mean, p50 %7.1f, p99 %7.1f, max %8.1f; %.2f ms/token\n", who,
                Mesh::kindName(k), double(s.calls) / double(p.tokens), 1e6 * s.seconds / double(s.calls), percentile(s.micros, 0.5),
                percentile(s.micros, 0.99), percentile(s.micros, 1.0), 1e3 * s.seconds / double(p.tokens));
            std::string slow;
            for (size_t i = 0; i < s.micros.size() && slow.size() < 200; i++)
                if (s.micros[i] > 10000) slow += " " + std::to_string(i / (s.calls / p.tokens)) + ":" + std::to_string(int(s.micros[i] / 1000)) + "ms";
            if (!slow.empty()) std::printf("[%s]   %s calls over 10 ms (token:duration):%s\n", who, Mesh::kindName(k), slow.c_str());
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: pim-qwen4-cluster <model.pim> --ngram <prefix> (--single | --peers a:p,b:p,.. --rank K) [options]\n");
        return 2;
    }
    try {
        std::string prefix, peers, placementPath = "plans/placement.json", dump, compare;
        std::string prompt = "The quick brown fox jumps over the lazy dog. In 1969, humans first walked on the Moon, and";
        int threads = 4, tokens = 32, rank = 0, topK = 64;
        bool single = false, spin = false;
        Mesh::Algo algo = Mesh::Algo::ScatterGather;
        for (int i = 2; i < argc; i++) {
            const std::string a = argv[i];
            const bool v = i + 1 < argc;
            if (a == "--ngram" && v) prefix = argv[++i];
            else if (a == "--peers" && v) peers = argv[++i];
            else if (a == "--rank" && v) rank = std::atoi(argv[++i]);
            else if (a == "--placement" && v) placementPath = argv[++i];
            else if (a == "--prompt" && v) prompt = argv[++i];
            else if (a == "--tokens" && v) tokens = std::atoi(argv[++i]);
            else if (a == "--threads" && v) threads = std::atoi(argv[++i]);
            else if (a == "--topk" && v) topK = std::atoi(argv[++i]);
            else if (a == "--dump" && v) dump = argv[++i];
            else if (a == "--compare" && v) compare = argv[++i];
            else if (a == "--algo" && v) algo = std::string(argv[++i]) == "direct" ? Mesh::Algo::Direct : Mesh::Algo::ScatterGather;
            else if (a == "--single") single = true;
            else if (a == "--spin") spin = true;
            else throw std::runtime_error("bad argument " + a);
        }
        if (!single && peers.empty()) throw std::runtime_error("give --peers and --rank, or --single");
        if (!dump.empty() || !compare.empty()) topK = 0; // whole logits to rank 0

        const ModelFile model(argv[1]);
        const std::vector<std::string> endpoints = single ? std::vector<std::string>{"127.0.0.1:0"} : split(peers, ',');
        const int N = single ? 1 : int(endpoints.size());
        Engine::Options options;
        options.threads = threads;
        options.maxContext = 512;

        const auto t0 = Clock::now();
        std::unique_ptr<Mesh> mesh;
        if (N > 1) {
            Mesh::Options mo;
            mo.spin = spin;
            mo.algo = algo;
            mesh = std::make_unique<Mesh>(endpoints, rank, mo);
        }
        std::unique_ptr<Qwen4Engine> engine;
        if (N > 1) {
            Qwen4Cluster cluster;
            cluster.mesh = mesh.get();
            cluster.placement = ExpertPlacement::load(placementPath);
            cluster.topK = topK;
            engine = std::make_unique<Qwen4Engine>(model, options, std::move(cluster));
        } else {
            engine = std::make_unique<Qwen4Engine>(model, options, true);
        }
        std::vector<std::string> files;
        if (!prefix.empty())
            for (int k = rank * 4 / N; k < (rank + 1) * 4 / N; k++) files.push_back(prefix + "-node" + std::to_string(k) + ".ngram");
        if (!files.empty()) engine->useNGramFiles(files);
        std::printf("[rank %d/%d] loaded in %.1f s, RSS %zu MB\n", rank, N, std::chrono::duration<double>(Clock::now() - t0).count(), residentMb());
        std::fflush(stdout);

        if (N > 1 && rank > 0) {
            engine->follow();
            printProfile(*engine, ("rank " + std::to_string(rank)).c_str());
            std::printf("[rank %d] at the end: RSS %zu MB, swapped out %zu MB\n", rank, residentMb(), statusMb("VmSwap:"));
            return 0;
        }

        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        std::vector<int32_t> ids = tok.encode(prompt), fed;
        std::vector<float> refLogits;
        std::FILE *ref = nullptr;
        if (!compare.empty()) {
            ref = std::fopen(compare.c_str(), "rb");
            if (!ref) throw std::runtime_error("cannot read " + compare);
            int32_t n;
            if (std::fread(&n, 4, 1, ref) != 1) throw std::runtime_error("short " + compare);
            fed.resize(size_t(n));
            if (std::fread(fed.data(), 4, size_t(n), ref) != size_t(n)) throw std::runtime_error("short " + compare);
        }
        std::FILE *out = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
        const size_t V = size_t(engine->vocabSize());

        if (ref || out) {
            // Feed a token sequence a position at a time, comparing or recording the logits after each.
            std::vector<int32_t> seq = ref ? fed : ids;
            const size_t total = ref ? seq.size() : ids.size() + size_t(tokens);
            if (out) {
                const int32_t n = int32_t(total);
                std::fwrite(&n, 4, 1, out);
                std::fseek(out, long(4 + 4 * total), SEEK_SET); // the tokens are written at the end, once known
            }
            double maxDiff = 0, sumKl = 0, maxKl = 0;
            size_t agree = 0, count = 0;
            std::vector<float> got(V), want(V);
            for (size_t p = 0; p < total; p++) {
                if (p >= seq.size()) seq.push_back(int32_t(std::max_element(got.begin(), got.end()) - got.begin()));
                const std::span<const float> l = engine->decode(seq[p]);
                std::copy(l.begin(), l.end(), got.begin());
                if (out) std::fwrite(got.data(), 4, V, out);
                if (ref) {
                    if (std::fread(want.data(), 4, V, ref) != V) throw std::runtime_error("short " + compare);
                    // KL(reference || this) over the softmaxes, in double
                    double mw = *std::max_element(want.begin(), want.end()), mg = *std::max_element(got.begin(), got.end());
                    double zw = 0, zg = 0;
                    for (size_t i = 0; i < V; i++) zw += std::exp(double(want[i]) - mw), zg += std::exp(double(got[i]) - mg);
                    double kl = 0;
                    for (size_t i = 0; i < V; i++) {
                        const double pw = std::exp(double(want[i]) - mw) / zw;
                        if (pw > 0) kl += pw * ((double(want[i]) - mw - std::log(zw)) - (double(got[i]) - mg - std::log(zg)));
                        maxDiff = std::max(maxDiff, std::fabs(double(want[i]) - double(got[i])));
                    }
                    if (std::getenv("PIM_VERBOSE")) {
                        double md = 0;
                        for (size_t i = 0; i < V; i++) md = std::max(md, std::fabs(double(want[i]) - double(got[i])));
                        std::printf("  position %zu: max diff %.3g, KL %.3g\n", p, md, kl);
                    }
                    sumKl += kl, maxKl = std::max(maxKl, kl);
                    agree += std::max_element(want.begin(), want.end()) - want.begin() == std::max_element(got.begin(), got.end()) - got.begin();
                    count++;
                }
            }
            if (out) {
                std::fseek(out, 4, SEEK_SET);
                std::fwrite(seq.data(), 4, total, out);
                std::fclose(out);
                std::printf("wrote %zu positions to %s\n", total, dump.c_str());
            }
            if (ref) {
                std::printf("compare against %s: %zu positions, max |logit difference| %.3g, mean KL %.3g, max KL %.3g, greedy token agrees at %zu of %zu\n",
                    compare.c_str(), count, maxDiff, sumKl / double(count), maxKl, agree, count);
                std::fclose(ref);
            }
            engine->shutdown();
            return 0;
        }

        // Timing: the prompt a token at a time, then `tokens` greedy decodes.
        auto t1 = Clock::now();
        std::span<const float> logits = engine->prefill(ids);
        const double prefillSeconds = std::chrono::duration<double>(Clock::now() - t1).count();
        engine->startProfile();
        t1 = Clock::now();
        std::vector<int32_t> generated;
        uint64_t hash = 1469598103934665603ull;
        for (int i = 0; i < tokens; i++) {
            const int32_t next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            hash = (hash ^ uint64_t(next)) * 1099511628211ull;
            if (generated.size() < 12) generated.push_back(next);
            logits = engine->decode(next);
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - t1).count();
        std::printf("prompt %zu tokens in %.2f s\n", ids.size(), prefillSeconds);
        std::printf("generated: %s ... (hash %016llx)\n", tok.decode(generated).c_str(), (unsigned long long)hash);
        std::printf("decode %d tokens, %d node%s, %d threads: %.2f tok/s, %.1f ms/token\n", tokens, N, N == 1 ? "" : "s", threads,
            tokens / seconds, 1e3 * seconds / tokens);
        printProfile(*engine, "rank 0");
        std::printf("[rank 0] at the end: RSS %zu MB, swapped out %zu MB\n", residentMb(), statusMb("VmSwap:"));
        engine->shutdown();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
