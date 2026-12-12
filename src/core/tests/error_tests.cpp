#include "core/error.hpp"

#include <doctest/doctest.h>

#include <stdexcept>
#include <string>

namespace colby::core {

	TEST_CASE("a_bare_message_becomes_the_catch_all_variant") {
		const Error error = COLBY_ERR("no window");

		CHECK(error.kind() == ErrorKind::Err);
		CHECK_EQ(error.message(), "no window");
		CHECK_EQ(error.to_string(), "no window");
	}

	TEST_CASE("inline_captures_are_formatted") {
		const std::string name = "colby_game";
		const Error error = COLBY_ERR("{} has no api symbol", name);

		CHECK_EQ(error.to_string(), "colby_game has no api symbol");
	}

	TEST_CASE("a_variant_can_be_scoped_and_formatted_at_once") {
		const std::uint32_t version = 7;
		const Error error = COLBY_ERR_IN(Module, "abi version {}", version);

		CHECK_EQ(error.to_string(), "module: abi version 7");
	}

	TEST_CASE("a_level_logs_and_still_carries_the_message") {
		const int id = 3;
		const Error error = COLBY_ERR_IN_LOG(Graphics, warn, "adapter {} vanished", id);

		CHECK_EQ(error.to_string(), "graphics: adapter 3 vanished");
	}

	TEST_CASE("the_result_form_wraps_the_value_form") {
		const Result<> result = COLBY_ERR_IN_RESULT(Module, "gone");

		REQUIRE_FALSE(result.has_value());
		CHECK_EQ(result.error().to_string(), "module: gone");
	}

	TEST_CASE("a_panic_payload_survives_as_text") {
		Error error = Error::err("never replaced");

		try {
			throw std::runtime_error("gameplay exploded");
		} catch (const std::exception& payload) {
			error = Error::from_panic(payload);
		}

		CHECK_EQ(error.to_string(), "PANIC! gameplay exploded");
	}

} // namespace colby::core
