#define DOCTEST_CONFIG_IMPLEMENT
#include "core/core.hpp"

#include <doctest/doctest.h>

// NOLINTNEXTLINE(misc-const-correctness) canonical c++ main signature
int main(int argc, char** argv) {
	try {
		const auto installed = colby::core::init();
		if (!installed) {
			return 1;
		}

		doctest::Context context;
		context.applyCommandLine(argc, argv);
		return context.run();
	} catch (...) {
		return 1;
	}
}
