CXX ?= c++

ifeq ($(shell uname -s),Darwin)
  ARCH_FLAGS := -mcpu=apple-m1
else
  ARCH_FLAGS := -mcpu=cortex-a76
endif

CXXFLAGS := -std=c++20 -O3 -g -Wall -Wextra -Werror $(ARCH_FLAGS) -Isrc -MMD -MP
LDFLAGS := -pthread

LIB_OBJ := $(patsubst src/%.cpp,build/obj/src/%.o,$(wildcard src/*.cpp))
TEST_OBJ := $(patsubst tests/%.cpp,build/obj/tests/%.o,$(wildcard tests/*.cpp))
TOOLS := $(patsubst tools/%.cpp,build/%,$(wildcard tools/*.cpp))

all: $(TOOLS) build/tests

test: build/tests
	./build/tests

build/obj/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%: build/obj/tools/%.o $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/tests: $(TEST_OBJ) $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf build

.PHONY: all test clean
.SECONDARY:

-include $(shell find build -name '*.d' 2>/dev/null)
