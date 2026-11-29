#include "lfm3.hpp"
#include "test.hpp"

using namespace pi;

static const char *kConfig = R"({
  "model_type": "lfm3", "vocab_size": 128000, "hidden_size": 2048, "intermediate_size": 7680,
  "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128,
  "conv_L_cache": 7, "conv_bias": false, "norm_eps": 1e-05, "sliding_window": 256,
  "use_sandwich_norm": true, "tie_word_embeddings": true,
  "layer_types": ["conv", "conv", "full_attention", "sliding_attention"],
  "rope_parameters": {
    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
    "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}}
})";

static std::string withChange(const std::string &from, const std::string &to) {
    std::string s = kConfig;
    const size_t at = s.find(from);
    if (at == std::string::npos) throw std::runtime_error("test: no " + from);
    return s.replace(at, from.size(), to);
}

TEST(lfm3_config) {
    const Lfm3Config c = Lfm3Config::fromJson(json::parse(kConfig));
    CHECK(c.numLayers == 4 && c.headDim == 128 && c.convKernel == 7 && c.slidingWindow == 256);
    CHECK(c.layerTypes[0] == Lfm3LayerType::Conv);
    CHECK(c.layerTypes[2] == Lfm3LayerType::FullAttention);
    CHECK(c.layerTypes[3] == Lfm3LayerType::SlidingAttention);
    CHECK(c.fullRope.theta == 1e6f && c.fullRope.rotatedPairs == 32); // int(0.5 * 128) // 2
    CHECK(c.slidingRope.theta == 1e4f && c.slidingRope.rotatedPairs == 64);
}

TEST(lfm3_config_rejects_unsupported) {
    const auto parse = [](const std::string &s) { return Lfm3Config::fromJson(json::parse(s)); };
    CHECK_THROWS(parse(withChange("\"conv_bias\": false", "\"conv_bias\": true")));
    CHECK_THROWS(parse(withChange("\"use_sandwich_norm\": true", "\"use_sandwich_norm\": false")));
    CHECK_THROWS(parse(withChange("\"rope_theta\": 10000, \"rope_type\": \"default\"", "\"rope_theta\": 10000, \"rope_type\": \"yarn\"")));
    CHECK_THROWS(parse(withChange("\"sliding_attention\"]", "\"mamba\"]")));
    CHECK_THROWS(parse(withChange("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 5")));
    CHECK_THROWS(parse(withChange("\"model_type\": \"lfm3\"", "\"model_type\": \"lfm2\"")));
}
