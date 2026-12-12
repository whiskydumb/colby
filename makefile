SHELL := pwsh

.DEFAULT_GOAL := help

CMAKE ?= cmake
CTEST ?= ctest

.PHONY: help fmt fmt-check check tidy test ci debug dbg release dist clean setup
.PHONY: assets hot launcher shot hear link profile

help:
	@$(CMAKE) -E echo available targets:
	@$(CMAKE) -E echo fmt: format the c++ tree with clang-format
	@$(CMAKE) -E echo fmt-check: check c++ formatting without writing
	@$(CMAKE) -E echo check: configure and build the debug skeleton
	@$(CMAKE) -E echo tidy: run clang-tidy when it is installed
	@$(CMAKE) -E echo test: build and run the ctest suite
	@$(CMAKE) -E echo ci: formatting, lint, build and tests
	@$(CMAKE) -E echo debug: configure and build build/ as debug
	@$(CMAKE) -E echo release: configure and build build-release/ as release
	@$(CMAKE) -E echo shot: render one frame when the port brings it
	@$(CMAKE) -E echo link: run the network oracle when the port brings it
	@$(CMAKE) -E echo clean: remove cmake build directories
	@$(CMAKE) -E echo setup: print the required c++ toolchain pieces

fmt:
	$(CMAKE) -DCOLBY_ROOT=. -DCOLBY_FORMAT_WRITE=ON -P cmake/Format.cmake

fmt-check:
	$(CMAKE) -DCOLBY_ROOT=. -DCOLBY_FORMAT_WRITE=OFF -P cmake/Format.cmake

check: debug

tidy: debug
	$(CMAKE) -DCOLBY_ROOT=. -P cmake/Tidy.cmake

test: debug
	$(CTEST) --test-dir build --output-on-failure

ci: fmt-check check tidy test

debug:
	$(CMAKE) -S . -B build -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	$(CMAKE) --build build --parallel --config Debug

dbg: debug

release:
	$(CMAKE) -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
	$(CMAKE) --build build-release --parallel --config Release

dist: release

assets:
	@$(CMAKE) -E echo the c++ asset compiler arrives with the port

hot: debug
	@$(CMAKE) -E echo the c++ engine runtime arrives with the port

launcher: debug
	@$(CMAKE) -E echo the c++ launcher arrives with the port

shot: debug
	@$(CMAKE) -E echo the c++ renderer arrives with the port and no screenshot is written yet

hear: debug
	@$(CMAKE) -E echo the c++ audio runtime arrives with the port and no recording is written yet

link: debug
	@$(CMAKE) -E echo the c++ network runtime arrives with the port and no digest is printed yet

profile: debug
	@$(CMAKE) -E echo the c++ profiler arrives with the port

clean:
	$(CMAKE) -E rm -rf build build-release build-clang-cl

setup:
	@$(CMAKE) -E echo required tools: cmake, ninja, clang-cl, clang-format and clang-tidy
	@$(CMAKE) -E echo use cmake -B build for the default compiler or cmake --preset windows-clang-cl for clang-cl
