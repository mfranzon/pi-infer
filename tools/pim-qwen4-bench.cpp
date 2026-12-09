// pim-qwen4-bench --shapes [--threads N]: matvec bandwidth by the engine's product shapes.
// pim-qwen4-bench <model.pim> --ngram <prefix> [--threads N] [--tokens N] [--prompt "text"]
//
// Decodes N tokens greedily with Qwen4Engine (src/qwen4_engine.hpp) after a short prompt, timing each part of
// the token (embedding and residuals, PLE, stream mixers, DeltaNet, attention, router and shared expert, the
// experts, the head), and prints tokens per second and, for the model file's bytes, the floor the memory
// bandwidth sets (--gbps, default 12) for one token: every byte but the embedding's table is read once per
// token, the experts only for the 8 chosen of 256.
#include "kernels.hpp"
#include "model_file.hpp"
#include "quant.hpp"
#include "thread_pool.hpp"
#include "qwen4_engine.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace pi;

// This process's resident set and the bytes it has had read from storage (Linux; zeros elsewhere).
static size_t statusMb(const char *field) {
    std::FILE *f = std::fopen("/proc/self/status", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (std::fgets(line, sizeof line, f))
        if (std::strncmp(line, field, std::strlen(field)) == 0) kb = std::strtoul(line + std::strlen(field), nullptr, 10);
    std::fclose(f);
    return kb >> 10;
}
static size_t residentMb() { return statusMb("VmRSS:"); }
static size_t storageReadMb() {
    std::FILE *f = std::fopen("/proc/self/io", "r");
    if (!f) return 0;
    char key[64];
    unsigned long long v = 0, got = 0;
    while (std::fscanf(f, "%63s %llu", key, &v) == 2)
        if (std::string(key) == "read_bytes:") got = v;
    std::fclose(f);
    return size_t(got >> 20);
}

// Matvec bandwidth by shape: random matrices of the engine's shapes in anonymous memory, a pool of copies much
// larger than the caches so that every product streams from DRAM, one product per parallel step as decode does,
// and then `fuse` products of different copies in one step.
static void shapes(int threads) {
    struct Shape {
        const char *name;
        DType t;
        size_t rows, cols;
    };
    const Shape list[] = {{"mixer up 8192x256 q4", DType::Q4, 8192, 256}, {"mixer down 256x8192 q4", DType::Q4, 256, 8192},
        {"deltanet qkv 8192x2048 q4", DType::Q4, 8192, 2048}, {"deltanet out 2048x4096 q4", DType::Q4, 2048, 4096},
        {"expert gate_up 1024x2048 q3k", DType::Q3K, 1024, 2048}, {"expert down 2048x512 q3k", DType::Q3K, 2048, 512},
        {"expert gate_up 1024x2048 q2k", DType::Q2K, 1024, 2048}, {"head 248320x2048 q4 (part)", DType::Q4, 31040, 2048}};
    ThreadPool pool(threads);
    std::printf("%-32s %8s %9s %9s\n", "product", "MB", "GB/s", "us");
    for (const Shape &sh : list) {
        const size_t bytes = quantizedBytes(sh.t, sh.rows, sh.cols), copies = std::max<size_t>(2, (384u << 20) / bytes);
        std::vector<float> w(sh.rows * sh.cols);
        for (size_t i = 0; i < w.size(); i++) w[i] = float((i * 2654435761u >> 8) % 1000) / 5000.0f - 0.1f;
        std::vector<uint8_t> one(bytes), pool_(bytes * copies);
        quantizeMatrix(w.data(), sh.rows, sh.cols, sh.t, one.data());
        for (size_t c = 0; c < copies; c++) std::copy(one.begin(), one.end(), pool_.begin() + c * bytes);
        std::vector<float> x(sh.cols, 0.5f), y(sh.rows);
        QuantizedActivations q;
        quantizeActivations(x, q);
        const auto run = [&](size_t fuse) {
            const int rounds = 3;
            double best = 1e9;
            for (int r = 0; r < rounds; r++) {
                const auto t0 = std::chrono::steady_clock::now();
                size_t done = 0;
                for (size_t c = 0; c + fuse <= copies; c += fuse, done += fuse) {
                    std::vector<Matrix> m;
                    std::vector<Product> prod;
                    m.reserve(fuse);
                    for (size_t f = 0; f < fuse; f++) m.push_back({pool_.data() + (c + f) * bytes, sh.t, sh.rows, sh.cols});
                    for (size_t f = 0; f < fuse; f++) prod.push_back({&m[f], y.data()});
                    matvec(pool, prod, q);
                }
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / double(done));
            }
            return best;
        };
        for (size_t fuse : {size_t(1), size_t(8)}) {
            const double t = run(fuse);
            std::printf("%-32s %8.2f %9.2f %9.0f   %s\n", sh.name, double(bytes) / 1e6, double(bytes) / t / 1e9, t * 1e6,
                fuse == 1 ? "one product a step" : "8 products in a step");
        }
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++)
        if (std::string(argv[i]) == "--shapes") {
            int threads = 4;
            for (int j = 1; j + 1 < argc; j++)
                if (std::string(argv[j]) == "--threads") threads = std::atoi(argv[j + 1]);
            shapes(threads);
            return 0;
        }
    if (argc < 2) {
        std::fprintf(stderr, "usage: pim-qwen4-bench <model.pim> --ngram <prefix> [--threads N] [--tokens N] [--prompt text] [--gbps G]\n");
        return 2;
    }
    try {
        std::string prefix, prompt = "The quick brown fox jumps over the lazy dog. In 1969, humans first walked on the Moon, and";
        int threads = 4, tokens = 32;
        double gbps = 12;
        bool resident = true;
        int report = 0;
        for (int i = 2; i < argc; i++) {
            const std::string a = argv[i];
            if (a == "--ngram" && i + 1 < argc) prefix = argv[++i];
            else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
            else if (a == "--tokens" && i + 1 < argc) tokens = std::atoi(argv[++i]);
            else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
            else if (a == "--mapped") resident = false;
            else if (a == "--report" && i + 1 < argc) report = std::atoi(argv[++i]);
            else if (a == "--gbps" && i + 1 < argc) gbps = std::atof(argv[++i]);
            else throw std::runtime_error("bad argument " + a);
        }
        const ModelFile model(argv[1]);
        const Tokenizer tok = Tokenizer::fromJsonText(model.file("tokenizer.json"));
        Engine::Options options;
        options.threads = threads;
        options.maxContext = std::max(512, tokens + 256);
        const auto loadStart = std::chrono::steady_clock::now();
        const size_t ioBefore = storageReadMb();
        Qwen4Engine engine(model, options, resident);
        std::printf("load: %.2f s, %s, %zu MB read into memory (%s, mlock %s), %zu MB read from storage, RSS %zu MB\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - loadStart).count(),
            resident ? "weights resident" : "weights mapped", engine.residentBytes() >> 20,
            engine.resident() && engine.resident()->direct() ? "O_DIRECT" : "buffered",
            engine.resident() && engine.resident()->locked() ? "on" : "off", storageReadMb() - ioBefore, residentMb());
        if (!prefix.empty()) {
            std::vector<std::string> files;
            for (int n = 0; n < 4; n++) files.push_back(prefix + "-node" + std::to_string(n) + ".ngram");
            engine.useNGramFiles(files);
        }
        const std::vector<int32_t> ids = tok.encode(prompt);
        const auto clock = [] { return std::chrono::steady_clock::now(); };
        auto t0 = clock();
        std::span<const float> logits = engine.prefill(ids);
        const double prefillSeconds = std::chrono::duration<double>(clock() - t0).count();
        engine.profiling = true;
        engine.resetProfile();
        t0 = clock();
        auto lap = t0;
        const size_t decodeIo = storageReadMb();
        uint64_t hash = 1469598103934665603ull;
        std::vector<int32_t> generated;
        for (int i = 0; i < tokens; i++) {
            const int32_t next = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            hash = (hash ^ uint64_t(next)) * 1099511628211ull;
            if (generated.size() < 12) generated.push_back(next);
            logits = engine.decode(next);
            if (report > 0 && (i + 1) % report == 0) {
                const auto now = clock();
                std::printf("  token %d: %.2f tok/s over the last %d, RSS %zu MB, %zu MB read from storage since decode began\n",
                    i + 1, report / std::chrono::duration<double>(now - lap).count(), report, residentMb(),
                    storageReadMb() - decodeIo);
                lap = now;
            }
        }
        const double seconds = std::chrono::duration<double>(clock() - t0).count();
        std::printf("prompt %zu tokens in %.2f s (%.2f tok/s, a token at a time)\n", ids.size(), prefillSeconds,
            double(ids.size()) / prefillSeconds);
        std::printf("generated: %s ... (hash %016llx)\n", tok.decode(generated).c_str(), (unsigned long long)hash);
        std::printf("decode read %zu MB from storage\n", storageReadMb() - decodeIo);
        std::printf("decode %d tokens, %d threads: %.2f tok/s, %.1f ms/token\n", tokens, threads, tokens / seconds,
            1e3 * seconds / tokens);
        const Qwen4Engine::Profile &p = engine.profile();
        double sum = 0;
        for (int k = 0; k < Qwen4Engine::kParts; k++) sum += p.seconds[k];
        for (int k = 0; k < Qwen4Engine::kParts; k++)
            std::printf("  %-26s %7.2f ms/token  %4.1f%%\n", Qwen4Engine::partName(k), 1e3 * p.seconds[k] / double(p.tokens),
                100 * p.seconds[k] / sum);

        // the floor: bytes read for one token, by the part that reads them
        const Qwen4Config &c = engine.config();
        double mb[Qwen4Engine::kParts] = {};
        size_t total = 0;
        const auto has = [](const std::string &n, const char *k) { return n.find(k) != std::string::npos; };
        for (const TensorInfo &t : model.tensors()) {
            total += t.nbytes;
            const double m = double(t.nbytes) / 1e6;
            if (has(t.name, "embed_tokens")) continue; // one row a token
            if (has(t.name, "lm_head")) mb[Qwen4Engine::kHead] += m;
            else if (has(t.name, ".mlp.experts.")) mb[Qwen4Engine::kExperts] += m * c.expertsPerToken / c.numExperts;
            else if (has(t.name, "mlp.gate.") || has(t.name, "shared_expert")) mb[Qwen4Engine::kRouter] += m;
            else if (has(t.name, "self_attn.")) mb[Qwen4Engine::kAttention] += m;
            else if (has(t.name, "linear_attn.")) mb[Qwen4Engine::kDeltaProducts] += m;
            else if (has(t.name, "hyper_connection")) mb[Qwen4Engine::kMixProducts] += m;
            else if (has(t.name, "ple") || has(t.name, "key_proj") || has(t.name, "value_proj")) mb[Qwen4Engine::kPle] += m;
        }
        // the DeltaNet recurrent state is read and written once a token: not in the file, but traffic
        size_t deltaLayers = 0;
        for (bool full : c.fullAttention) deltaLayers += !full;
        mb[Qwen4Engine::kDelta] = 2.0 * double(deltaLayers) * c.linearValueHeads * c.linearKeyDim * c.linearValueDim * 4 / 1e6;
        double floorMb = 0;
        std::printf("\n  %-26s %9s %9s %9s %8s\n", "part", "MB/token", "floor ms", "ms", "of floor");
        for (int k = 0; k < Qwen4Engine::kParts; k++) {
            floorMb += mb[k];
            const double ms = 1e3 * p.seconds[k] / double(p.tokens), fl = 1e3 * mb[k] / 1e3 / gbps;
            if (mb[k] > 0) std::printf("  %-26s %9.1f %9.2f %9.2f %7.0f%%\n", Qwen4Engine::partName(k), mb[k], fl, ms, 100 * fl / ms);
        }
        std::printf("model file %.2f GB; read per token %.1f MB of weights (+ the DeltaNet state's traffic %.1f MB) -> floor %.1f ms "
                    "(%.1f ms with the state) at %.0f GB/s\n",
            double(total) / 1e9, floorMb - mb[Qwen4Engine::kDelta], mb[Qwen4Engine::kDelta],
            1e3 * (floorMb - mb[Qwen4Engine::kDelta]) / (gbps * 1e3), 1e3 * floorMb / (gbps * 1e3), gbps);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
