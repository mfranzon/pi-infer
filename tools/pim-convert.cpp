// pim-convert <hf-model-folder> <out.pim> [--dtype bf16|f16|f32|q8|q4] [--head <dtype>] [--q4-scale maxabs|bestfit]
//                                         [--experts <dtype>] [--experts-down <dtype>]
// pim-convert <hf-model-folder> <out-prefix> --ngram [--dtype f32|bf16|q8|q4] [--nodes N] [--node K]
//
// Copies a Hugging Face model (safetensors and its text files) into one .pim file. Matrices take
// --dtype (default bf16, lossless for bf16 checkpoints); the token embedding (the tied head) takes --head,
// default the same; vectors and other small tensors are always f32. q8 and q4 are the packed block
// formats of src/quant.hpp; --q4-scale picks how q4 scales are chosen (default bestfit, maxabs is q4_0).
// config.json and tokenizer.json are required; the tokenizer is loaded once to reject one this engine
// would tokenize differently from HF. A model without chat_template.jinja whose tokenizer_config.json holds
// the template as a string (Qwen3) gets it embedded as chat_template.jinja.
//
// --experts sets the dtype of Qwen4's fused routed-expert tensors ([experts, rows, cols], stored as that many
// packed matrices one after the other), apart from --dtype: q2, q2k, q3k, q4, q8 (src/quant.hpp) or a plain
// dtype. --experts-down sets the down projections' (default: the same). Everything else follows --dtype, so
// `--dtype bf16 --experts q2k` is the checkpoint with only its experts at 2.4 bits.
//
// --layers keeps only those layers of a Qwen4 checkpoint, renumbered from 0 (a truncated real model for one
// machine: the embedding, final mixer and head stay, the n-gram table, the MTP head and the vision encoder
// go; config.json's layer count, layer types and PLE layer follow). An expert plan indexes the checkpoint's
// layers, as the plan was made.
//
// --ngram writes Qwen4's PLE n-gram table instead, as one file per node (src/ngram_file.hpp):
// <out-prefix>-node<k>.ngram holds node k's heads (of N, default 4), in --dtype (default bf16). --node K writes
// only node K's file.

#include "json.hpp"
#include "model_file.hpp"
#include "ngram_file.hpp"
#include "quant.hpp"
#include "qwen4.hpp"
#include "safetensors.hpp"
#include "strings.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>

using namespace pi;

static constexpr uint64_t kSmallTensor = 65536;

// Embedded verbatim, in this order. The first two are required.
static constexpr const char *kEmbeddedFiles[] = {"config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "generation_config.json", "chat_template.jinja"};

static constexpr const char *kEmbedding = "model.embed_tokens.weight";

struct Types {
    DType matrix = DType::BF16, head = DType::BF16;
    std::optional<DType> experts, expertsDown;
};

static const std::string kLayerPrefix = "model.language_model.layers.";

// The tensor's name in a model truncated to `layers`, or nothing to leave it out.
static std::optional<std::string> truncatedName(const std::string &name, const std::vector<int> &layers) {
    if (name.find("ngram_embedding") != std::string::npos) return std::nullopt;
    if (name.rfind(kLayerPrefix, 0) != 0) {
        if (name.rfind("model.language_model.", 0) == 0 || name == "lm_head.weight") return name;
        return std::nullopt; // the vision encoder, the MTP head
    }
    const int old = std::stoi(name.substr(kLayerPrefix.size()));
    const size_t rest = name.find('.', kLayerPrefix.size());
    for (size_t i = 0; i < layers.size(); i++)
        if (layers[i] == old) return kLayerPrefix + std::to_string(i) + name.substr(rest);
    return std::nullopt;
}

// config.json of the truncated model.
static std::string truncatedConfig(const std::string &text, const std::vector<int> &layers) {
    const json::Value root = json::parse(text);
    json::Value::Object rootObject;
    for (const auto &[key, value] : root.asObject()) {
        if (key != "text_config") {
            rootObject.push_back({key, value});
            continue;
        }
        json::Value::Object cfg;
        for (const auto &[k, v] : value.asObject()) {
            if (k == "mtp") continue;
            if (k == "num_hidden_layers") cfg.push_back({k, json::Value::integer(int64_t(layers.size()))});
            else if (k == "mtp_num_hidden_layers") cfg.push_back({k, json::Value::integer(0)});
            else if (k == "layer_types") {
                json::Value::Array types;
                for (int l : layers) types.push_back(v[size_t(l)]);
                cfg.push_back({k, json::Value::array(std::move(types))});
            } else if (k == "ple_layer_ids") {
                json::Value::Array ids;
                for (const json::Value &id : v.asArray())
                    for (size_t i = 0; i < layers.size(); i++)
                        if (layers[i] == id.asInt() - 1) ids.push_back(json::Value::integer(int64_t(i) + 1));
                if (ids.size() != v.size()) throw std::runtime_error("--layers must keep the PLE layer");
                cfg.push_back({k, json::Value::array(std::move(ids))});
            } else cfg.push_back({k, v});
        }
        rootObject.push_back({key, json::Value::object(std::move(cfg))});
    }
    return json::serialize(json::Value::object(std::move(rootObject)));
}

static bool endsWith(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static DType targetDType(const SourceTensor &t, const Types &types) {
    const DType matrixType = types.matrix, headType = types.head;
    if (t.dtype == DType::I64) return DType::I64;
    const bool gateUp = endsWith(t.name, ".experts.gate_up_proj"), down = endsWith(t.name, ".experts.down_proj");
    if ((gateUp || down) && t.shape.size() == 3) {
        const DType type = down ? types.expertsDown.value_or(types.experts.value_or(matrixType)) : types.experts.value_or(matrixType);
        if (isQuantized(type) && !canQuantize(type, t.shape[1], t.shape[2])) throw std::runtime_error("cannot quantize " + t.name);
        return type;
    }
    if (t.shape.size() < 2 || t.numel() < kSmallTensor) return DType::F32;
    const DType type = t.name == kEmbedding ? headType : matrixType;
    if (isQuantized(type) && (t.shape.size() != 2 || !canQuantize(type, t.shape[0], t.shape[1])))
        throw std::runtime_error("cannot quantize " + t.name);
    return type;
}

static void fillTensor(const SourceTensor &t, DType dtype, Q4Scale q4Scale, uint8_t *dst) {
    if (!isQuantized(dtype)) {
        convertDType(t.data, t.dtype, dst, dtype, t.numel());
        return;
    }
    std::vector<float> f32(t.numel());
    convertDType(t.data, t.dtype, f32.data(), DType::F32, t.numel());
    const size_t rows = t.shape[t.shape.size() - 2], cols = t.shape.back(), matrices = t.numel() / (rows * cols);
    for (size_t i = 0; i < matrices; i++)
        quantizeMatrix(f32.data() + i * rows * cols, rows, cols, dtype, dst + i * quantizedBytes(dtype, rows, cols), q4Scale);
}

static void writeNGramFiles(const std::string &folder, const std::string &prefix, DType dtype, int nodes, int only) {
    const ModelFile model(folder);
    const Qwen4Config config = Qwen4Config::fromJson(model.config());
    if (config.pleLayer < 0) throw std::runtime_error("this model has no n-gram table");
    const NGramTable table = loadNGramTable(model, config);
    if (table.shards.empty()) throw std::runtime_error("the n-gram table is not in " + folder);
    for (int node = 0; node < nodes; node++) {
        if (only >= 0 && node != only) continue;
        const NGramFileInfo info = ngramNodeRange(table.hash, uint32_t(table.cols), dtype, node, nodes);
        const std::string path = prefix + "-node" + std::to_string(node) + ".ngram";
        std::printf("%s: heads %u..%u, %llu rows of %u as %s, %.2f GB\n", path.c_str(), info.firstHead,
            info.firstHead + info.headCount - 1, (unsigned long long)info.rowCount, info.cols, dtypeName(dtype),
            double(info.fileBytes()) / 1e9);
        writeNGramFile(path, info, [&](uint64_t row, float *out) { table.readRow(row, out); },
            [](uint64_t done, uint64_t total) {
                std::printf("\r%.1f%%", 100.0 * double(done) / double(total));
                std::fflush(stdout);
            });
        std::printf("\n");
    }
}

int main(int argc, char **argv) {
    std::string folder, outPath;
    DType matrixType = DType::BF16;
    std::optional<DType> headType, expertsType, expertsDownType;
    std::string expertsPlan;
    std::vector<int> keepLayers;
    Q4Scale q4Scale = Q4Scale::BestFit;
    bool ngram = false;
    int nodes = 4, node = -1;
    try {
        for (int i = 1; i < argc; i++) {
            const std::string arg = argv[i];
            if (arg == "--dtype" && i + 1 < argc) matrixType = parseDType(argv[++i]);
            else if (arg == "--head" && i + 1 < argc) headType = parseDType(argv[++i]);
            else if (arg == "--experts" && i + 1 < argc) expertsType = parseDType(argv[++i]);
            else if (arg == "--experts-plan" && i + 1 < argc) expertsPlan = argv[++i];
            else if (arg == "--layers" && i + 1 < argc) {
                const std::string list = argv[++i];
                for (size_t at = 0; at < list.size();) {
                    const size_t comma = std::min(list.find(',', at), list.size());
                    keepLayers.push_back(std::stoi(list.substr(at, comma - at)));
                    at = comma + 1;
                }
            }
            else if (arg == "--experts-down" && i + 1 < argc) expertsDownType = parseDType(argv[++i]);
            else if (arg == "--q4-scale" && i + 1 < argc) {
                const std::string v = argv[++i];
                if (v != "maxabs" && v != "bestfit") throw std::runtime_error("--q4-scale: maxabs or bestfit");
                q4Scale = v == "maxabs" ? Q4Scale::MaxAbs : Q4Scale::BestFit;
            }
            else if (arg == "--ngram") ngram = true;
            else if (arg == "--nodes" && i + 1 < argc) nodes = std::stoi(argv[++i]);
            else if (arg == "--node" && i + 1 < argc) node = std::stoi(argv[++i]);
            else if (folder.empty()) folder = arg;
            else if (outPath.empty()) outPath = arg;
            else throw std::runtime_error("unexpected argument: " + arg);
        }
        if (folder.empty() || outPath.empty()) {
            std::fprintf(stderr, "usage: pim-convert <hf-model-folder> <out.pim> [--dtype bf16|f16|f32|q8|q4] [--head <dtype>]\n"
                                 "                   [--q4-scale maxabs|bestfit] [--experts <dtype>] [--experts-down <dtype>] [--experts-plan <file>] [--layers 0,1,..]\n"
                                 "       pim-convert <hf-model-folder> <out-prefix> --ngram [--dtype f32|bf16|q8|q4] [--nodes N] [--node K]\n");
            return 2;
        }
        if (ngram) {
            if (node >= nodes) throw std::runtime_error("--node must be below --nodes");
            writeNGramFiles(folder, outPath, matrixType, nodes, node);
            return 0;
        }

        std::vector<EmbeddedFile> files;
        for (const char *name : kEmbeddedFiles) {
            const std::filesystem::path p = std::filesystem::path(folder) / name;
            const std::filesystem::path compat = std::filesystem::path(folder) / "tokenizer-compat" / name; // Qwen4's checkpoint
            const std::filesystem::path &from = std::filesystem::exists(p) ? p : compat;
            if (files.size() < 2 || std::filesystem::exists(from)) files.push_back({name, readTextFile(from.string())});
        }
        const bool hasTemplate = std::any_of(files.begin(), files.end(),
            [](const EmbeddedFile &f) { return f.name == "chat_template.jinja"; });
        const auto tokenizerConfig = std::find_if(files.begin(), files.end(),
            [](const EmbeddedFile &f) { return f.name == "tokenizer_config.json"; });
        if (!hasTemplate && tokenizerConfig != files.end()) {
            const json::Value parsed = json::parse(tokenizerConfig->content);
            const json::Value *chatTemplate = parsed.find("chat_template");
            if (chatTemplate && chatTemplate->isString()) files.push_back({"chat_template.jinja", chatTemplate->asString()});
        }
        const json::Value sourceConfig = json::parse(files[0].content);
        if (!keepLayers.empty()) files[0].content = truncatedConfig(files[0].content, keepLayers);
        const json::Value config = json::parse(files[0].content);
        const Tokenizer tokenizer = Tokenizer::fromJsonText(files[1].content);
        const SafeTensorsModel source(folder);

        std::vector<const SourceTensor *> order;
        for (const SourceTensor &t : source.tensors()) order.push_back(&t);
        std::sort(order.begin(), order.end(),
            [](const SourceTensor *a, const SourceTensor *b) { return naturalLess(a->name, b->name); });

        const Types types{matrixType, headType.value_or(matrixType), expertsType, expertsDownType};
        std::vector<TensorPlan> plans;
        uint64_t totalBytes = 0;
        std::optional<ExpertPlan> plan;
        if (!expertsPlan.empty()) {
            const json::Value *text = sourceConfig.find("text_config");
            const json::Value &c = text ? *text : sourceConfig; // the plan indexes the checkpoint's layers
            plan = ExpertPlan::load(expertsPlan, configInt(c, "num_hidden_layers", "qwen4"), configInt(c, "num_experts", "qwen4"));
        }
        for (const SourceTensor *t : order) {
            std::string outName = t->name;
            if (!keepLayers.empty()) {
                const std::optional<std::string> mapped = truncatedName(t->name, keepLayers);
                if (!mapped) continue;
                outName = *mapped;
            }
            const bool gateUpTensor = endsWith(t->name, ".experts.gate_up_proj"), downTensor = endsWith(t->name, ".experts.down_proj");
            if (plan && (gateUpTensor || downTensor) && t->shape.size() == 3) {
                const size_t at = t->name.find(".layers.") + 8;
                const int layer = std::stoi(t->name.substr(at));
                const size_t rows = t->shape[1], cols = t->shape[2];
                for (size_t e = 0; e < t->shape[0]; e++) {
                    const auto types = plan->at(layer, int(e));
                    const DType dtype = downTensor ? types.second : types.first;
                    if (isQuantized(dtype) && !canQuantize(dtype, rows, cols)) throw std::runtime_error("cannot quantize " + t->name);
                    const std::string name = outName.substr(0, outName.rfind(".experts.")) + ".experts." + std::to_string(e) + "." +
                        (downTensor ? "down_proj" : "gate_up_proj");
                    plans.push_back(TensorPlan{name, dtype, {rows, cols}, [t, e, rows, cols, dtype, q4Scale](uint8_t *dst) {
                        const size_t n = rows * cols, srcBytes = n * dtypeSize(t->dtype);
                        if (!isQuantized(dtype)) {
                            convertDType(t->data + e * srcBytes, t->dtype, dst, dtype, n);
                            return;
                        }
                        std::vector<float> f32(n);
                        convertDType(t->data + e * srcBytes, t->dtype, f32.data(), DType::F32, n);
                        quantizeMatrix(f32.data(), rows, cols, dtype, dst, q4Scale);
                    }});
                    totalBytes += tensorBytes(dtype, {rows, cols});
                }
                continue;
            }
            const DType dtype = targetDType(*t, types);
            plans.push_back(TensorPlan{outName, dtype, t->shape, [t, dtype, q4Scale](uint8_t *dst) {
                fillTensor(*t, dtype, q4Scale, dst);
            }});
            totalBytes += tensorBytes(dtype, t->shape);
        }

        const json::Value *modelType = config.find("model_type");
        std::printf("%s: %zu tensors, %.2f GB as %s; %zu files, tokenizer with %zu tokens\n",
            modelType ? modelType->asString().c_str() : "model", plans.size(), double(totalBytes) / 1e9,
            dtypeName(matrixType), files.size(), tokenizer.vocabSize());
        writeModelFile(outPath, files, plans, [](size_t done, size_t total) {
            std::printf("\r%zu/%zu", done, total);
            std::fflush(stdout);
        });
        std::printf("\nwrote %s\n", outPath.c_str());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "\nerror: %s\n", e.what());
        return 1;
    }
}
