#include "core/log.hpp"
#include "runtime/runtime.hpp"

#include <cstdio>
#include <cstring>
#include <exception>
#include <format>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char* argv[]) {
	try {
		if (const auto installed = colby::core::init(); !installed) {
			std::cerr << std::format("installing the process log: {}\n", installed.error().to_string());
			return 1;
		}

		std::vector<std::string> arguments;
		arguments.reserve(argc > 0 ? static_cast<std::size_t>(argc - 1) : 0);
		for (int index = 1; index < argc; ++index) {
			arguments.emplace_back(argv[index]);
		}

		if (const auto result = colby::runtime::run(arguments); !result) {
			COLBY_ERROR(std::format("colby stopped: {}", result.error().to_string()));
			return 1;
		}

		return 0;
	} catch (const std::exception& error) {
		constexpr const char* prefix = "colby stopped unexpectedly: ";
		std::fwrite(prefix, 1, std::strlen(prefix), stderr);
		std::fwrite(error.what(), 1, std::strlen(error.what()), stderr);
		std::fwrite("\n", 1, 1, stderr);
	} catch (...) {
		constexpr const char* message = "colby stopped unexpectedly\n";
		std::fwrite(message, 1, std::strlen(message), stderr);
	}

	return 1;
}
