#include "core/abi/cvar.hpp"

#include <ostream>

#include <doctest/doctest.h>

namespace colby::core::abi::cvar {

	namespace {
		// NOLINTNEXTLINE(misc-const-correctness) command ABI takes a mutable world even when a test command does not
		void nothing(World* world, const Args* args) {
			static_cast<void>(world);
			static_cast<void>(args);
		}
		// NOLINTNEXTLINE(misc-const-correctness) command ABI takes a mutable world even when a test command does not
		void also_nothing(World* world, const Args* args) {
			static_cast<void>(world);
			static_cast<void>(args);
		}
	} // namespace

	TEST_CASE("a_value_parses_only_its_own_kind") {
		Value boolean = Value::boolean(false);
		CHECK(boolean.set_text("yes"));
		CHECK(boolean == Value::boolean(true));
		CHECK(!boolean.set_text("TRUE"));
		CHECK(boolean == Value::boolean(true));

		Value integer = Value::integer(0);
		CHECK(integer.set_text("+42"));
		CHECK(integer == Value::integer(42));
		CHECK(!integer.set_text(" 1"));
		CHECK(!integer.set_text("1 "));
		CHECK(!integer.set_text("1.0"));

		Value number = Value::number(0.0F);
		CHECK(number.set_text(".5"));
		CHECK(number == Value::number(0.5F));
		CHECK(number.set_text("1."));
		CHECK(number.set_text("1e+2"));
		CHECK(!number.set_text(" 1"));
		CHECK(!number.set_text("1 "));
		CHECK(!number.set_text("0x1p2"));
		CHECK(!number.set_text("NaN"));
		CHECK(!number.set_text("inf"));

		Value text = Value::text("before");
		CHECK(text.set_text("anything at all"));
		CHECK(text == Value::text("anything at all"));
	}

	TEST_CASE("a_float_writes_as_rust_display_writes") {
		CHECK(Value::number(1.0F).text() == "1");
		CHECK(Value::number(2.5F).text() == "2.5");
		CHECK(Value::number(0.000001F).text() == "0.000001");
		CHECK(Value::number(9999999.0F).text() == "9999999");
		CHECK(Value::number(1.0e20F).text() == "100000000000000000000");
		CHECK(Value::number(-0.0F).text() == "-0");
		CHECK(Value::number(1.0e-5F).text() == "0.00001");
	}

	TEST_CASE("quoting_round_trips_a_word_through_the_console_grammar") {
		CHECK(Value::text("plain").quoted() == "plain");
		CHECK(Value::text("two  words").quoted() == "\"two  words\"");
		CHECK(Value::text("").quoted() == "\"\"");
		CHECK(Value::text("a\"b").quoted() == "\"ab\"");
		CHECK(Value::text("semi;colon").quoted() == "\"semi;colon\"");
	}

	TEST_CASE("registering_again_adopts_without_undoing_what_somebody_set") {
		Cvars cvars;
		cvars.var("test.speed", Value::number(1.0F), "old");
		CHECK(cvars.set("test.speed", "2.5"));

		cvars.var("test.speed", Value::number(3.0F), "new");
		CHECK(cvars.floating("test.speed") == 2.5F);
		CHECK(cvars.get("test.speed")->is_touched());
		CHECK(cvars.get("test.speed")->help() == "new");

		CHECK(cvars.reset("test.speed"));
		CHECK(cvars.floating("test.speed") == 3.0F);
		CHECK(!cvars.get("test.speed")->is_touched());

		cvars.var("test.speed", Value::number(4.0F), "new");
		CHECK(cvars.floating("test.speed") == 4.0F);
	}

	TEST_CASE("a_kind_change_takes_the_new_default_even_when_touched") {
		Cvars cvars;
		cvars.var("test.value", Value::number(1.0F), "");
		CHECK(cvars.set("test.value", "2"));
		cvars.var("test.value", Value::text("words"), "");

		CHECK(cvars.text("test.value") == std::string_view("words"));
		CHECK(!cvars.get("test.value")->is_touched());
	}

	TEST_CASE("a_command_is_replaced_so_a_reload_never_keeps_the_old_address") {
		Cvars cvars;
		cvars.command("go", nothing, "old");
		cvars.command("go", also_nothing, "new");

		CHECK(cvars.call_of("go") == also_nothing);
		CHECK(cvars.len() == 1);
	}

	TEST_CASE("forgetting_a_module_drops_its_commands_and_sweeps_unclaimed_variables") {
		Cvars cvars;
		cvars.command("engine.stop", nothing, "");
		cvars.attribute(Owner::Module);
		cvars.command("game.go", nothing, "");
		cvars.var("game.speed", Value::number(1.0F), "");

		cvars.forget_module();
		CHECK(!cvars.get("game.go"));
		REQUIRE(cvars.get("game.speed") != nullptr);
		CHECK(cvars.get("game.speed")->is_stale());

		cvars.sweep();
		CHECK(!cvars.get("game.speed"));
		REQUIRE(cvars.get("engine.stop") != nullptr);
	}

	TEST_CASE("a_program_may_take_back_its_own_command_and_nobody_elses") {
		Cvars cvars;
		cvars.command("engine.stop", nothing, "");
		cvars.attribute(Owner::Script);
		cvars.command("script.go", nothing, "");

		CHECK(!cvars.forget_script("engine.stop"));
		CHECK(cvars.forget_script("script.go"));
		CHECK(!cvars.get("script.go"));
		REQUIRE(cvars.get("engine.stop") != nullptr);
	}

	TEST_CASE("saved_state_and_reset_are_per_entry") {
		Cvars cvars;
		cvars.saved("persisted", Value::integer(1), "");
		cvars.var("temporary", Value::integer(2), "");
		CHECK(cvars.get("persisted")->is_archived());
		CHECK(!cvars.get("temporary")->is_archived());
		CHECK(cvars.unarchive("persisted"));
		CHECK(!cvars.get("persisted")->is_archived());
		CHECK(!cvars.reset("missing"));
	}

	TEST_CASE("arguments_parse_like_console_values_and_join_their_rest") {
		const Args args("name", {"1.5", "-2", "tail"});
		CHECK(args.name() == "name");
		CHECK(args.len() == 3);
		CHECK(args.floating(0) == 1.5F);
		CHECK(args.integer(1) == -2);
		CHECK(!args.integer(2));
		CHECK(args.rest() == "1.5 -2 tail");
	}

} // namespace colby::core::abi::cvar
