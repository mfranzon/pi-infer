#pragma once

#include <string>
#include <vector>

// A minimal test runner: TEST(name) { CHECK(...); }, run by tests/main.cpp.
namespace pitest {

struct Case {
    const char *name;
    void (*fn)();
};

std::vector<Case> &registry();

struct Registrar {
    Registrar(const char *name, void (*fn)()) { registry().push_back({name, fn}); }
};

struct Failure {
    std::string message;
};

} // namespace pitest

#define TEST(name)                                                    \
    static void test_##name();                                        \
    static const pitest::Registrar registrar_##name(#name, test_##name); \
    static void test_##name()

#define CHECK(cond)                                                                                     \
    do {                                                                                                \
        if (!(cond))                                                                                    \
            throw pitest::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " #cond}; \
    } while (0)

#define CHECK_THROWS(expr)            \
    do {                              \
        bool thrown_ = false;         \
        try {                         \
            (void)(expr);             \
        } catch (const std::exception &) { \
            thrown_ = true;           \
        }                             \
        CHECK(thrown_ && #expr);      \
    } while (0)
