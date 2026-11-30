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

# Checks the tokenizer against Hugging Face output (tests/data, from tools/gen-tokenizer-fixtures.py).
# TOKENIZER: a .pim or a tokenizer.json; TOKENIZER_FIXTURES: its fixtures (tests/data/qwen3-tokenizer.json for Qwen3).
TOKENIZER ?= models/lfm3-1.7b-bf16.pim
TOKENIZER_FIXTURES ?= tests/data/lfm3-tokenizer.json
check-tokenizer: build/pim-tokenize
	./build/pim-tokenize $(TOKENIZER) --check $(TOKENIZER_FIXTURES)

build/obj/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/%: build/obj/tools/%.o $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/tests: $(TEST_OBJ) $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf build

# Checks the f32 reference forward pass against HF transformers (tests/data, from tools/gen-reference.py).
# MODEL=models/qwen3-4b-bf16.pim REFERENCE=tests/data/qwen3-reference.json for Qwen3.
MODEL ?= models/lfm3-1.7b-bf16.pim
REFERENCE ?= tests/data/lfm3-reference.json
check-reference: build/pim-reference
	./build/pim-reference $(MODEL) --check $(REFERENCE)

.PHONY: all test check-tokenizer check-reference clean
.SECONDARY:

-include $(shell find build -name '*.d' 2>/dev/null)
