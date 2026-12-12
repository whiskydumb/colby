#include "core/utils.hpp"

#include <doctest/doctest.h>

#include <stdexcept>

namespace colby::core {

	TEST_CASE("a_guard_runs_at_the_end_of_its_scope") {
		bool ran = false;
		const bool seen_inside = [&] {
			COLBY_DEFER(ran = true);
			return ran;
		}();

		CHECK_FALSE(seen_inside);
		CHECK(ran);
	}

	TEST_CASE("a_guard_runs_while_unwinding") {
		bool ran = false;
		bool caught = false;

		try {
			COLBY_DEFER(ran = true);
			throw std::runtime_error("on the way through");
		} catch (const std::runtime_error&) {
			caught = true;
		}

		CHECK(caught);
		CHECK(ran);
	}

	TEST_CASE("a_replaced_value_comes_back") {
		int held = 1;
		{
			int& value = held;
			COLBY_SCOPE_RESTORE(value, 2);
		}

		CHECK_EQ(held, 1);
	}

	TEST_CASE("exchange_hands_back_what_was_there") {
		int held = 1;
		const int previous = colby::core::exchange(held, 2);

		CHECK_EQ(previous, 1);
		CHECK_EQ(held, 2);
	}

} // namespace colby::core
