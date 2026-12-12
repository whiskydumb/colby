#include "core/log.hpp"

#include <doctest/doctest.h>

#include <source_location>
#include <string>
#include <vector>

namespace colby::core {

	TEST_CASE("a_line_is_kept_with_its_fields_after_its_message") {
		const std::uint64_t before = logged();

		COLBY_INFO("the ring turned", field("count", 3));

		std::vector<Line> lines;
		copy_lines(lines);
		REQUIRE_FALSE(lines.empty());
		const Line& last = lines.back();

		CHECK_EQ(logged(), before + 1);
		CHECK(last.level == Level::info);
		CHECK_EQ(last.message, "the ring turned count=3");
		CHECK(last.target.starts_with("colby_core"));
	}

	TEST_CASE("the_oldest_lines_fall_off_the_end") {
		for (std::size_t index = 0; index < KEPT_LINES + 10; ++index) {
			detail::write_event(Level::trace, "test", std::source_location::current(), std::to_string(index),
								std::span<const Field>{});
		}

		std::vector<Line> lines;
		copy_lines(lines);

		REQUIRE_EQ(lines.size(), KEPT_LINES);
		CHECK_EQ(lines.back().message, std::to_string(KEPT_LINES + 9));
	}

} // namespace colby::core
