#include "expert_plan.hpp"
#include "quant.hpp"
#include "mapped_file.hpp"

#include <sstream>
#include <stdexcept>

namespace pi {

ExpertPlan ExpertPlan::uniform(int layers, int experts, DType gateUp, DType down) {
    ExpertPlan p;
    p.layers = layers, p.experts = experts;
    p.types.assign(size_t(layers) * size_t(experts), {gateUp, down});
    return p;
}

ExpertPlan ExpertPlan::parse(const std::string &text, int layers, int experts) {
    ExpertPlan plan;
    std::istringstream in(text);
    std::string line;
    bool haveDefault = false;
    while (std::getline(in, line)) {
        if (const size_t hash = line.find('#'); hash != std::string::npos) line.resize(hash);
        std::istringstream words(line);
        std::string first;
        if (!(words >> first)) continue;
        if (first == "default") {
            std::string gu, down;
            if (!(words >> gu >> down)) throw std::runtime_error("expert plan: default needs two dtypes");
            plan = uniform(layers, experts, parseDType(gu), parseDType(down));
            haveDefault = true;
            continue;
        }
        if (!haveDefault) throw std::runtime_error("expert plan: the default line comes first");
        std::string expert, gu, down;
        if (!(words >> expert >> gu >> down)) throw std::runtime_error("expert plan: bad line: " + line);
        const int l = std::stoi(first), e = std::stoi(expert);
        if (l < 0 || l >= layers || e < 0 || e >= experts) throw std::runtime_error("expert plan: out of range: " + line);
        plan.types[size_t(l) * size_t(experts) + size_t(e)] = {parseDType(gu), parseDType(down)};
    }
    if (!haveDefault) throw std::runtime_error("expert plan: no default line");
    return plan;
}

ExpertPlan ExpertPlan::load(const std::string &path, int layers, int experts) {
    return parse(readTextFile(path), layers, experts);
}

uint64_t expertBytes(DType gateUp, DType down, size_t d, size_t ff) {
    return tensorBytes(gateUp, {2 * ff, d}) + tensorBytes(down, {d, ff});
}

} // namespace pi
