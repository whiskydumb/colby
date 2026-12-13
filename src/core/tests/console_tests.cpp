#include "core/abi/console.hpp"

#include "core/abi/world.hpp"

#include <doctest/doctest.h>

#include <cmath>

namespace colby::core::abi {

	namespace {

		std::vector<std::string> words(std::string_view input) {
			const auto split = console::statements(input);
			return split.empty() ? std::vector<std::string>() : split.front();
		}

		void note(World* world, const cvar::Args* args) {
			world->quit = args->word(0) != std::optional<std::string_view>("no");
			world->owed_steps = static_cast<std::uint32_t>(args->len());
		}

		World test_world() {
			World world;
			world.cvars.command("note", note, "");
			world.cvars.var("test.speed", cvar::Value::number(1.0F), "");
			return world;
		}

	} // namespace

	TEST_CASE("a_line_splits_into_words") {
		CHECK(words("sim.speed 0.25") == std::vector<std::string>{"sim.speed", "0.25"});
		CHECK(words("  sim.speed   0.25  ") == std::vector<std::string>{"sim.speed", "0.25"});
	}

	TEST_CASE("a_semicolon_and_a_newline_both_start_another_statement") {
		const auto both = console::statements("sim.pause 1; sim.step 4\ngame.reset");
		REQUIRE(both.size() == 3);
		CHECK(both[1] == std::vector<std::string>{"sim.step", "4"});
	}

	TEST_CASE("quotes_hold_a_word_together") {
		CHECK(words("echo \"two  words\"") == std::vector<std::string>{"echo", "two  words"});
		CHECK(words("echo \"one; two\"") == std::vector<std::string>{"echo", "one; two"});
		CHECK(words("echo \"\"") == std::vector<std::string>{"echo", ""});
	}

	TEST_CASE("a_comment_runs_to_the_end_of_its_line") {
		const auto lines = console::statements("sim.pause 1 // why not\ngame.reset");
		REQUIRE(lines.size() == 2);
		CHECK(lines[0] == std::vector<std::string>{"sim.pause", "1"});
		CHECK(lines[1] == std::vector<std::string>{"game.reset"});
		CHECK(console::statements("// nothing here").empty());
		CHECK(words("echo \"// not a comment\"") == std::vector<std::string>{"echo", "// not a comment"});
	}

	TEST_CASE("a_byte_order_mark_is_not_part_of_the_first_word") {
		CHECK(words("\xEF\xBB\xBFhelp sim") == std::vector<std::string>{"help", "sim"});
	}

	TEST_CASE("a_variable_on_its_own_line_is_set_by_the_next_word") {
		World world = test_world();
		console::run(world, "test.speed 2.5");
		CHECK(world.cvars.floating("test.speed") == 2.5F);

		console::run(world, "test.speed hello");
		CHECK(world.cvars.floating("test.speed") == 2.5F);
	}

	TEST_CASE("a_command_is_called_with_the_words_that_followed_it") {
		World world = test_world();
		console::run(world, "note one two three");
		CHECK(world.quit);
		CHECK(world.owed_steps == 3);

		console::run(world, "note no");
		CHECK(!world.quit);
	}

	TEST_CASE("several_statements_run_in_the_order_they_were_written") {
		World world = test_world();
		console::run(world, "test.speed 3; note; test.speed 4");
		CHECK(world.quit);
		CHECK(world.cvars.floating("test.speed") == 4.0F);
	}

	TEST_CASE("a_written_value_reads_back_as_the_same_value") {
		World world = test_world();
		world.cvars.var("test.text", cvar::Value::text(""), "");
		CHECK(world.cvars.set("test.text", "two  words"));
		const std::string written = "test.text " + world.cvars.get("test.text")->value()->quoted();
		CHECK(world.cvars.set("test.text", "something else"));
		console::run(world, written);
		CHECK(world.cvars.text("test.text") == std::string_view("two  words"));
	}

	TEST_CASE("a_deferred_line_carries_who_asked_and_where_they_pointed") {
		World world;
		world.cvars.command("wait", console::defer, "");
		world.peer = net::PeerId::NONE;
		world.aim = net::Aim(Vec3(1.0F, 2.0F, 3.0F), Vec3(0.0F, 0.0F, 2.0F));

		console::run(world, "wait one \"two words\"");

		REQUIRE(world.asked.size() == 1);
		CHECK(world.asked[0].name == "wait");
		CHECK(world.asked[0].words == std::vector<std::string>{"one", "two words"});
		CHECK(world.asked[0].peer == net::PeerId::NONE);
		CHECK(world.asked[0].aim == world.aim);
	}

	TEST_CASE("the_waiting_queue_is_bounded") {
		World world;
		world.cvars.command("wait", console::defer, "");
		for (std::size_t index = 0; index < console::MAX_WAITING; ++index) {
			console::run(world, "wait");
		}
		CHECK(world.asked.size() == console::MAX_WAITING);
		console::run(world, "wait");
		CHECK(world.asked.size() == console::MAX_WAITING);
	}

	TEST_CASE("camera_interpolation_uses_the_previous_step_until_settled") {
		World world;
		world.set_interpolation(0.5F);
		world.camera.position = Vec3(0.0F, 0.0F, 2.0F);
		world.advance();
		world.camera.position = Vec3(0.0F, 0.0F, 4.0F);
		CHECK(std::abs(world.render_camera().position.z - 3.0F) < 1.0e-6F);

		world.snap_camera();
		world.settle();
		CHECK(std::abs(world.render_camera().position.z - 4.0F) < 1.0e-6F);
	}

} // namespace colby::core::abi
