#include "test.hpp"

#include <cstdio>
#include <cstring>
#include <exception>

namespace pitest {
std::vector<Case> &registry() {
    static std::vector<Case> cases;
    return cases;
}
} // namespace pitest

// tests [name-filter]
int main(int argc, char **argv) {
    const char *filter = argc > 1 ? argv[1] : nullptr;
    int passed = 0, failed = 0;
    for (const pitest::Case &c : pitest::registry()) {
        if (filter && !std::strstr(c.name, filter)) continue;
        try {
            c.fn();
            passed++;
        } catch (const pitest::Failure &f) {
            std::printf("FAIL %s\n  %s\n", c.name, f.message.c_str());
            failed++;
        } catch (const std::exception &e) {
            std::printf("FAIL %s\n  exception: %s\n", c.name, e.what());
            failed++;
        }
    }
    std::printf("%d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
