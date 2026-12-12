#include "core/path.hpp"

#include <doctest/doctest.h>

#include <filesystem>

namespace colby::core {

	TEST_CASE("a_step_that_goes_nowhere_is_dropped_and_a_step_up_takes_a_name") {
		CHECK(lexical(std::filesystem::path("assets/./meshes")) == std::filesystem::path("assets/meshes"));
		CHECK(lexical(std::filesystem::path("assets/ui/../meshes")) == std::filesystem::path("assets/meshes"));
		CHECK(lexical(std::filesystem::path("projects/other/../yard")) == std::filesystem::path("projects/yard"));
	}

	TEST_CASE("a_step_up_over_nothing_stays_a_step_up") {
		CHECK(lexical(std::filesystem::path("../project/assets")) == std::filesystem::path("../project/assets"));
		CHECK(lexical(std::filesystem::path("../../one/../two")) == std::filesystem::path("../../two"));
	}

} // namespace colby::core
