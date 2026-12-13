#include "core/abi/input.hpp"

#include "core/abi/cvar.hpp"

#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <string>

namespace colby::core::abi {

	TEST_CASE("a_key_answers_to_the_name_it_is_written_down_under") {
		CHECK(key_named("w") == Key::W);
		CHECK(key_named("W") == Key::W);
		CHECK(key_named("space") == Key::Space);
		CHECK(key_named("f12") == Key::F12);
		CHECK(key_named("5") == Key::Digit5);
		CHECK(key_named("bracketleft") == Key::BracketLeft);
		CHECK(!key_named("any"));
		CHECK(!key_named(""));
	}

	TEST_CASE("every_key_has_a_name_and_answers_to_it") {
		for (std::size_t index = 0; index < KEY_COUNT; ++index) {
			const auto key = static_cast<Key>(index);
			const std::string_view name = key_name(key);
			CHECK(!name.empty());
			CHECK(key_named(name) == key);
		}
		CHECK(key_index(Key::Backquote) + 1 == KEY_COUNT);
	}

	TEST_CASE("a_button_is_named_mouse_rather_than_left") {
		CHECK(button_name(Button::Left) == "mouse1");
		CHECK(button_named("mouse1") == Button::Left);
		CHECK(button_named("MOUSE5") == Button::Forward);
		CHECK(!button_named("left"));
		CHECK(Bound::named("left") == Bound(Key::Left));
		CHECK(Bound::named("mouse1") == Bound(Button::Left));
	}

	TEST_CASE("a_binding_that_names_nothing_is_bound_to_nothing") {
		CHECK(!Bound::named(""));
		CHECK(!Bound::named("   "));
		CHECK(!Bound::named("banana"));
		CHECK(Bound::named(" space ") == Bound(Key::Space));
	}

	TEST_CASE("a_key_press_is_an_edge_and_a_level") {
		Input input;
		input.set_key(Key::W, true);
		CHECK(input.pressed(Key::W));
		CHECK(input.held(Key::W));

		input.end_step();
		CHECK(!input.pressed(Key::W));
		CHECK(input.held(Key::W));

		input.set_key(Key::W, true);
		CHECK(!input.pressed(Key::W));
	}

	TEST_CASE("keys_in_the_second_word_work_too") {
		Input input;
		input.set_key(Key::Backquote, true);
		CHECK(input.held(Key::Backquote));
		CHECK(!input.held(Key::A));
	}

	TEST_CASE("opposed_keys_cancel") {
		Input input;
		input.set_key(Key::D, true);
		CHECK(std::abs(input.axis(Key::A, Key::D) - 1.0F) < 1.0e-6F);
		input.set_key(Key::A, true);
		CHECK(std::abs(input.axis(Key::A, Key::D)) < 1.0e-6F);
	}

	TEST_CASE("losing_focus_releases_what_was_held") {
		Input input;
		input.set_key(Key::Shift, true);
		input.set_button(Button::Left, true);
		input.end_step();
		input.set_focus(false);

		CHECK(!input.held(Key::Shift));
		CHECK(input.released(Key::Shift));
		CHECK(!input.button_held(Button::Left));
		CHECK(input.button_released(Button::Left));
		CHECK(!input.focused);
	}

	TEST_CASE("a_frame_that_runs_no_step_keeps_the_edges_for_the_step_that_follows") {
		Input input;
		input.set_key(Key::Space, true);
		input.set_key(Key::Space, false);

		CHECK(input.pressed(Key::Space));
		CHECK(input.released(Key::Space));
		CHECK(!input.held(Key::Space));
	}

	TEST_CASE("a_catch_up_frame_hands_the_edges_to_one_step_only") {
		Input input;
		input.set_button(Button::Left, true);
		input.add_wheel(3.0F);

		const Input first = input;
		input.end_step();
		const Input second = input;

		CHECK(first.button_pressed(Button::Left));
		CHECK(!second.button_pressed(Button::Left));
		CHECK(second.button_held(Button::Left));
		CHECK(std::abs(second.wheel) < 1.0e-6F);
	}

	TEST_CASE("the_cursor_maps_into_clip_space") {
		Input input;
		input.set_viewport(800.0, 600.0);
		input.set_cursor(400.0, 300.0);
		CHECK(std::abs(input.cursor_clip[0]) < 1.0e-6F);
		CHECK(std::abs(input.cursor_clip[1]) < 1.0e-6F);

		input.set_cursor(800.0, 0.0);
		CHECK(std::abs(input.cursor_clip[0] - 1.0F) < 1.0e-6F);
		CHECK(std::abs(input.cursor_clip[1] - 1.0F) < 1.0e-6F);
		CHECK(std::abs(input.cursor_delta[0] - 800.0F) < 1.0e-6F);
		CHECK(std::abs(input.cursor_delta[1]) < 1.0e-6F);
	}

	TEST_CASE("typing_is_text_control_characters_are_keys") {
		Input input;
		input.type_text("ab");
		input.type_text("c");
		CHECK(input.typed() == "abc");

		input.type_text("x\r\n\ty\b");
		CHECK(input.typed() == "abcxy");
		input.end_step();
		CHECK(input.typed().empty());
	}

	TEST_CASE("typing_more_than_fits_drops_it_whole_rather_than_cutting_it") {
		Input input;
		input.type_text(std::string(TYPED_BYTES - 1, 'x'));
		input.type_text("ж");
		input.type_text("y");

		CHECK(input.typed().size() == TYPED_BYTES);
		CHECK(input.typed().ends_with('y'));
	}

	TEST_CASE("an_oversized_string_does_not_leave_its_first_bytes_behind") {
		Input input;
		input.type_text(std::string(TYPED_BYTES - 2, 'x'));
		input.type_text("abж");

		CHECK(!input.typed().ends_with("ab"));
		CHECK(input.typed().size() == TYPED_BYTES - 2);
	}

	TEST_CASE("an_action_reads_the_variable_it_is_named_after") {
		cvar::Cvars cvars;
		cvars.saved("in.jump", cvar::Value::text("space"), "");

		CHECK(input::bound(cvars, "jump") == Bound(Key::Space));
		CHECK(!input::bound(cvars, "crouch"));
		CHECK(!input::bound(cvars, "in.jump"));
		const auto actions = input::actions(cvars);
		REQUIRE(actions.size() == 1);
		CHECK(actions[0] == "jump");
	}

	TEST_CASE("an_action_bound_to_nothing_reads_as_nothing_rather_than_failing") {
		cvar::Cvars cvars;
		cvars.saved("in.jump", cvar::Value::text(""), "");
		CHECK(!input::bound(cvars, "jump"));

		cvars.saved("in.command", cvar::Value::text("space"), "");
		cvars.command("in.list", nullptr, "");
		const auto actions = input::actions(cvars);
		CHECK(actions.size() == 2);
	}

} // namespace colby::core::abi
