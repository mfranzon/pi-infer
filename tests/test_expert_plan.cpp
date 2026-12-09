#include "expert_plan.hpp"
#include "test.hpp"

using namespace pi;

TEST(expert_plan_parse) {
    const ExpertPlan p = ExpertPlan::parse("# a plan\ndefault q2k q2k\n3 17 q3k q3k  # hot\n0 0 q3k q2k\n", 4, 32);
    CHECK(p.at(3, 17) == (std::pair{DType::Q3K, DType::Q3K}));
    CHECK(p.at(0, 0) == (std::pair{DType::Q3K, DType::Q2K}));
    CHECK(p.at(3, 16) == (std::pair{DType::Q2K, DType::Q2K}));
    CHECK_THROWS(ExpertPlan::parse("3 17 q3k q3k\n", 4, 32));          // no default first
    CHECK_THROWS(ExpertPlan::parse("default q2k q2k\n4 0 q3k q3k\n", 4, 32)); // layer out of range
    CHECK_THROWS(ExpertPlan::parse("default q2k\n", 4, 32));
    CHECK_THROWS(ExpertPlan::parse("default q2k q9\n", 4, 32));
    // Qwen4-35B-A3B: an expert at q2k is 0.934 MB, at q3k 1.254 MB
    CHECK(expertBytes(DType::Q2K, DType::Q2K, 2048, 512) == 3145728 * 304 / 1024 / 1);
    CHECK(expertBytes(DType::Q3K, DType::Q3K, 2048, 512) == 3145728 * 408 / 1024);
}
