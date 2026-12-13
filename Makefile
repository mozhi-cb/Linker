CC ?= cc
CXX ?= c++
CFLAGS ?= -O2 -Wall -Wextra -Werror -std=c11
CXXFLAGS ?= -O2 -Wall -Wextra -Werror -std=c++17
BUILD_DIR := build
C_INCLUDE := -Inative/c/include
CPP_INCLUDE := -Inative/c/include -Inative/cpp/include

.PHONY: test test-python test-c test-cpp test-rust clean

test: test-python test-c test-cpp test-rust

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

clean:
	rm -rf $(BUILD_DIR) native/rust/target python/linker/__pycache__ python/tests/__pycache__
