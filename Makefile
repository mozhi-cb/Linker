CC ?= cc
CXX ?= c++
GO ?= go
CFLAGS ?= -O2 -Wall -Wextra -Wpedantic -Werror -std=c11
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic -Werror -std=c++17
BUILD_DIR ?= build
C_INCLUDE := -Inative/c/include
CPP_INCLUDE := -Inative/c/include -Inative/cpp/include
MZX_INCLUDE := -Inative/c/include -Isdk/include
TRIPLE ?= $(shell uname -s | tr '[:upper:]' '[:lower:]')-$(shell uname -m | sed 's/^amd64$$/x86_64/')
MZX_ARTIFACT ?= $(shell python3 -c 'import re,sys;t=open("mozhi.toml").read();m=re.search(r"(?ms)^\[release\.platforms\]\s*$(.*?)(?=^\[|\Z)",t);d=dict(re.findall(r"^\s*([\w.+-]+)\s*=\s*\"([^\"]+)\"",m.group(1) if m else "",re.M));print(d.get("$(TRIPLE)","linker.mzx"))')
MZX_TOOL := $(BUILD_DIR)/mzxpkg
MZX_LIB := $(BUILD_DIR)/linker.so
MZX_CONTAINER := $(BUILD_DIR)/$(MZX_ARTIFACT)
MZX_SOURCES := native/c/src/linker.c native/mzx/linker_module.c sdk/mzx_value_helpers.c

.PHONY: all test test-python test-c test-cpp test-rust test-mzx package verify package-test clean

all: $(MZX_LIB)

test: test-python test-c test-cpp test-rust test-mzx

test-python:
	PYTHONPATH=python python3 -m unittest discover -s python/tests -v

test-c:
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(C_INCLUDE) native/c/src/linker.c native/c/tests/matmul_test.c -o $(BUILD_DIR)/c-test
	$(BUILD_DIR)/c-test

test-cpp:
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(C_INCLUDE) -c native/c/src/linker.c -o $(BUILD_DIR)/linker-c.o
	$(CXX) $(CXXFLAGS) $(CPP_INCLUDE) native/cpp/src/linker.cpp native/cpp/tests/matmul_test.cpp $(BUILD_DIR)/linker-c.o -o $(BUILD_DIR)/cpp-test
	$(BUILD_DIR)/cpp-test

test-rust:
	@if command -v cargo >/dev/null 2>&1; then \
		cargo test --manifest-path native/rust/Cargo.toml; \
	else \
		echo "Skipping Rust tests: cargo is not installed"; \
	fi

$(MZX_LIB): $(MZX_SOURCES) native/c/include/linker.h sdk/include/mzx_abi.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -fPIC $(MZX_INCLUDE) -shared $(MZX_SOURCES) -lm -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

test-mzx: $(MZX_LIB)
	$(CC) $(CFLAGS) -I sdk/include tests/mzx_load_test.c sdk/mzx_value_helpers.c -ldl -lm -o $(BUILD_DIR)/mzx-load-test
	$(BUILD_DIR)/mzx-load-test $(MZX_LIB)

$(MZX_TOOL): tools/mzxpkg/main.go tools/mzxpkg/go.mod
	mkdir -p $(BUILD_DIR)
	cd tools/mzxpkg && $(GO) build -trimpath -o ../../$@ .

$(MZX_CONTAINER): $(MZX_LIB) module/metadata.json mozhi.toml $(MZX_TOOL)
	$(MZX_TOOL) build --lib $(MZX_LIB) --meta module/metadata.json --platform $(TRIPLE) --abi 1 --out $@

package: $(MZX_CONTAINER)

verify: $(MZX_CONTAINER)
	$(MZX_TOOL) verify $(MZX_CONTAINER)
	$(MZX_TOOL) inspect $(MZX_CONTAINER)

package-test: verify
	bash tests/package_test.sh $(MZX_CONTAINER)

clean:
	rm -rf $(BUILD_DIR) native/rust/target python/linker/__pycache__ python/tests/__pycache__
