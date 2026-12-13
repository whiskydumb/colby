#include "runtime/runtime.hpp"

#include "core/abi/console.hpp"
#include "core/abi/world.hpp"
#include "core/defer.hpp"
#include "core/log.hpp"
#include "core/time.hpp"
#include "engine/engine.hpp"
#include "engine/gpu.hpp"
#include "engine/mesh_capture.hpp"
#include "engine/scene_capture.hpp"
#include "physics/simulation.hpp"
#include "runtime/digest.hpp"
#include "runtime/input.hpp"
#include "runtime/step.hpp"

#include <lodepng.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <string_view>
#include <system_error>

#ifndef COLBY_SHADER_DIRECTORY
	#define COLBY_SHADER_DIRECTORY "shaders"
#endif

namespace colby::runtime {

	namespace {

		constexpr int WINDOW_WIDTH = 1280;
		constexpr int WINDOW_HEIGHT = 720;
		constexpr std::string_view FRAMES_FLAG = "--frames";
		constexpr std::string_view RESIZE_STRESS_FLAG = "--resize-stress";
		constexpr std::string_view MESH_DIFF_FLAG = "--mesh-diff";
		constexpr std::string_view SCENE_DIFF_FLAG = "--scene-diff";
		constexpr std::string_view SHADOW_DIFF_FLAG = "--shadow-diff";
		constexpr std::string_view LAMPS_DIFF_FLAG = "--lamps-diff";
		constexpr std::string_view STEPS_FLAG = "--steps";

		struct Options {
			bool bounded = false;
			std::uint32_t frames = 0;
			bool resize_stress = false;
			bool mesh_diff = false;
			bool scene_diff = false;
			bool shadow_diff = false;
			bool lamps_diff = false;
			bool steps_mode = false;
			std::uint32_t steps = 0;
		};

		[[nodiscard]] core::Error sdl_error(std::string_view action) {
			return core::Error::graphics(std::format("{}: {}", action, SDL_GetError()));
		}

		[[nodiscard]] core::Result<std::uint32_t> parse_frame_count(std::string_view text) {
			std::uint32_t count = 0;
			const char* first = text.data();
			const char* last = text.data() + text.size();
			const auto [end, error] = std::from_chars(first, last, count);

			if (error != std::errc() || end != last || count == 0) {
				return std::unexpected(core::Error::err(std::format("expected a positive integer, got '{}'", text)));
			}

			return count;
		}

		[[nodiscard]] core::Result<Options> parse_options(const std::vector<std::string>& arguments) {
			Options options;

			for (std::size_t index = 0; index < arguments.size(); ++index) {
				const std::string_view word(arguments[index]);

				if (word == RESIZE_STRESS_FLAG) {
					options.resize_stress = true;
					continue;
				}

				if (word == MESH_DIFF_FLAG) {
					options.mesh_diff = true;
					continue;
				}

				if (word == SCENE_DIFF_FLAG) {
					options.scene_diff = true;
					continue;
				}

				if (word == SHADOW_DIFF_FLAG) {
					options.shadow_diff = true;
					continue;
				}

				if (word == LAMPS_DIFF_FLAG) {
					options.lamps_diff = true;
					continue;
				}

				if (word == STEPS_FLAG) {
					if (index + 1 >= arguments.size()) {
						return std::unexpected(core::Error::err("--steps needs a positive integer after it"));
					}

					auto count = parse_frame_count(arguments[index + 1]);
					if (!count) {
						return std::unexpected(count.error());
					}

					options.steps_mode = true;
					options.steps = *count;
					++index;
					continue;
				}

				if (word == FRAMES_FLAG) {
					if (index + 1 >= arguments.size()) {
						return std::unexpected(core::Error::err("--frames needs a positive integer after it"));
					}

					auto count = parse_frame_count(arguments[index + 1]);
					if (!count) {
						return std::unexpected(count.error());
					}

					options.bounded = true;
					options.frames = *count;
					++index;
					continue;
				}

				const std::string inline_steps = std::format("{}=", STEPS_FLAG);
				if (word.starts_with(inline_steps)) {
					auto count = parse_frame_count(word.substr(inline_steps.size()));
					if (!count) {
						return std::unexpected(count.error());
					}

					options.steps_mode = true;
					options.steps = *count;
					continue;
				}

				const std::string inline_prefix = std::format("{}=", FRAMES_FLAG);
				if (word.starts_with(inline_prefix)) {
					auto count = parse_frame_count(word.substr(inline_prefix.size()));
					if (!count) {
						return std::unexpected(count.error());
					}

					options.bounded = true;
					options.frames = *count;
					continue;
				}

				return std::unexpected(core::Error::err(std::format("not a flag this host knows: {}", word)));
			}

			return options;
		}

		void resize_now(engine::Renderer& renderer, SDL_Window* window) {
			int width = 0;
			int height = 0;
			if (!SDL_GetWindowSizeInPixels(window, &width, &height)) {
				renderer.resize(0, 0);
				return;
			}

			renderer.resize(static_cast<std::uint32_t>(width < 0 ? 0 : width),
							static_cast<std::uint32_t>(height < 0 ? 0 : height));
		}

		/// changes the size on a schedule no person has to reproduce by hand.
		/// minimization is part of the schedule because a zero-sized surface is
		/// the path real minimization exercises on windows.
		void apply_resize_stress(SDL_Window* window, std::uint64_t iteration) {
			switch (iteration % 32) {
			case 0:
				static_cast<void>(SDL_SetWindowSize(window, 1280, 720));
				break;
			case 4:
				static_cast<void>(SDL_SetWindowSize(window, 640, 360));
				break;
			case 8:
				static_cast<void>(SDL_SetWindowSize(window, 1001, 641));
				break;
			case 12:
				static_cast<void>(SDL_SetWindowSize(window, 1280, 720));
				break;
			case 16:
				static_cast<void>(SDL_MinimizeWindow(window));
				break;
			case 20:
				static_cast<void>(SDL_RestoreWindow(window));
				static_cast<void>(SDL_SetWindowSize(window, 1280, 720));
				break;
			default:
				break;
			}
		}

		void quit_command(core::abi::World* world, const core::abi::cvar::Args* args) {
			static_cast<void>(args);
			world->quit = true;
		}

		void step_command(core::abi::World* world, const core::abi::cvar::Args* args) {
			const std::int64_t asked =
				std::clamp(args->integer(0).value_or(1), static_cast<std::int64_t>(1), step::MAX_STEP);
			world->owed_steps = std::min<std::uint64_t>(static_cast<std::uint64_t>(world->owed_steps) +
															static_cast<std::uint64_t>(asked),
														std::numeric_limits<std::uint32_t>::max());
		}

		void reset_command(core::abi::World* world, const core::abi::cvar::Args* args) {
			if (const auto name = args->word(0)) {
				static_cast<void>(world->cvars.reset(*name));
			}
		}

		// NOLINTNEXTLINE(misc-const-correctness) command ABI takes a mutable world even when echo does not
		void echo_command(core::abi::World* world, const core::abi::cvar::Args* args) {
			static_cast<void>(world);
			COLBY_INFO(args->rest());
		}

		void install_console(core::abi::World& world) {
			world.cvars.command("echo", echo_command, "print the rest of the line");
			world.cvars.command("reset", reset_command, "put a variable back to the value its code registered");
			world.cvars.command("quit", quit_command, "stop the process");
			world.cvars.var("sim.pause", core::abi::cvar::Value::boolean(false),
							"hold the simulation still; the picture goes on being drawn");
			world.cvars.var("sim.speed", core::abi::cvar::Value::number(1.0F),
							"how fast simulated time runs against real time");
			world.cvars.command("sim.step", step_command, "run this many simulation steps, paused or not");
			world.cvars.saved("sim.rate", core::abi::cvar::Value::integer(core::RATE_DEFAULT.hz()),
							  "how many simulation steps there are in a second");
			world.cvars.var("phys.gravity", core::abi::cvar::Value::number(-9.81F),
							"how hard everything is pulled downwards, in units a second squared");
		}

		struct OrbitControl {
			float yaw = 0.65F;
			float pitch = 0.42F;
			float distance = 6.0F;

			void update(core::abi::World& world) {
				const core::abi::Input& input = world.input;
				if (input.button_held(core::abi::Button::Right)) {
					yaw += input.cursor_delta[0] * 0.006F;
					pitch += input.cursor_delta[1] * 0.006F;
				}
				if (input.wheel != 0.0F) {
					distance *= std::exp(-input.wheel * 0.12F);
					distance = std::clamp(distance, 2.0F, 14.0F);
				}

				const float forward_amount = input.axis(core::abi::Key::S, core::abi::Key::W);
				const float right_amount = input.axis(core::abi::Key::A, core::abi::Key::D);
				if (forward_amount != 0.0F || right_amount != 0.0F) {
					const core::Vec3 forward(-std::sin(yaw), 0.0F, -std::cos(yaw));
					const core::Vec3 right(std::cos(yaw), 0.0F, -std::sin(yaw));
					world.camera.target += ((forward * forward_amount) + (right * right_amount)) * (world.dt * 2.5F);
				}

				world.camera.orbit(yaw, pitch, distance);
			}
		};

		[[nodiscard]] core::Result<> mesh_diff() {
			const std::filesystem::path golden_path = std::filesystem::path("tests") / "golden" / "mesh_scene.png";
			const std::filesystem::path pyramid_path = std::filesystem::path("tests") / "golden" / "pyramid.cmesh";
			std::vector<std::uint8_t> expected_pixels;
			unsigned width = 0;
			unsigned height = 0;
			if (const unsigned error = lodepng::decode(expected_pixels, width, height, golden_path.string());
				error != 0) {
				return std::unexpected(
					core::Error::asset(std::format("{}: {}", golden_path.string(), lodepng_error_text(error))));
			}
			if (!SDL_Init(SDL_INIT_VIDEO)) {
				return std::unexpected(sdl_error("initializing SDL video"));
			}
			COLBY_DEFER(SDL_Quit());
			auto gpu_result = engine::Gpu::open(nullptr);
			if (!gpu_result) {
				return std::unexpected(gpu_result.error());
			}
			std::unique_ptr<engine::Gpu> const gpu = std::move(*gpu_result);
			const auto shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "mesh_scene.spv";
			auto capture_result = engine::MeshCapture::create(*gpu, shader, width, height);
			if (!capture_result) {
				return std::unexpected(capture_result.error());
			}
			std::unique_ptr<engine::MeshCapture> const capture = std::move(*capture_result);
			auto scene_result = engine::control_mesh_scene(pyramid_path);
			if (!scene_result) {
				return std::unexpected(scene_result.error());
			}
			auto actual_result = capture->render(*scene_result);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			const engine::CapturedImage& actual = *actual_result;
			static_cast<void>(lodepng::encode("mesh_scene_actual.png", actual.pixels, actual.width, actual.height));
			if (actual.width != width || actual.height != height || actual.pixels.size() != expected_pixels.size()) {
				return std::unexpected(core::Error::graphics("the mesh capture size does not match the golden"));
			}
			std::vector<std::uint8_t> diff(expected_pixels.size());
			std::size_t differing = 0;
			std::uint32_t maximum = 0;
			for (std::size_t at = 0; at < expected_pixels.size(); at += 4) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const int delta = std::abs(static_cast<int>(actual.pixels[at + channel]) -
											   static_cast<int>(expected_pixels[at + channel]));
					maximum = std::max<std::uint32_t>(maximum, static_cast<std::uint32_t>(delta));
					changed = changed || delta != 0;
					diff[at + channel] = static_cast<std::uint8_t>(std::min(255, delta * 16));
				}
				diff[at + 3] = 255;
				differing += changed ? 1U : 0U;
			}
			static_cast<void>(lodepng::encode("mesh_scene_diff.png", diff, width, height));
			const std::size_t pixels = static_cast<std::size_t>(width) * height;
			const bool pass = maximum <= 3 && differing * 1000 < pixels;
			std::cout << std::format(
				"mesh diff: differing_pixels={} max_channel_delta={} threshold_pixels<={} result={}\n", differing,
				maximum, ((pixels + 999) / 1000) - 1, pass ? "pass" : "fail");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!pass) {
				return std::unexpected(
					core::Error::graphics("the mesh capture differs from the golden beyond tolerance"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> scene_diff() {
			const std::filesystem::path golden_path = std::filesystem::path("tests") / "golden" / "scene_pbr.png";
			std::vector<std::uint8_t> expected_pixels;
			unsigned width = 0;
			unsigned height = 0;
			if (const unsigned error = lodepng::decode(expected_pixels, width, height, golden_path.string());
				error != 0) {
				return std::unexpected(
					core::Error::asset(std::format("{}: {}", golden_path.string(), lodepng_error_text(error))));
			}
			if (!SDL_Init(SDL_INIT_VIDEO)) {
				return std::unexpected(sdl_error("initializing SDL video"));
			}
			COLBY_DEFER(SDL_Quit());
			auto gpu_result = engine::Gpu::open(nullptr);
			if (!gpu_result) {
				return std::unexpected(gpu_result.error());
			}
			std::unique_ptr<engine::Gpu> const gpu = std::move(*gpu_result);
			const auto scene_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "scene.spv";
			const auto shadow_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "shadow.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, post_shader, width, height);
			if (!capture_result) {
				return std::unexpected(capture_result.error());
			}
			std::unique_ptr<engine::SceneCapture> const capture = std::move(*capture_result);
			const engine::SceneDescription scene = engine::golden_scene_description();
			auto actual_result = capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			const engine::CapturedImage& actual = *actual_result;
			static_cast<void>(lodepng::encode("scene_pbr_actual.png", actual.pixels, actual.width, actual.height));
			if (actual.width != width || actual.height != height || actual.pixels.size() != expected_pixels.size()) {
				return std::unexpected(core::Error::graphics("the scene capture size does not match the golden"));
			}
			std::vector<std::uint8_t> diff(expected_pixels.size());
			std::size_t differing = 0;
			std::uint32_t maximum = 0;
			for (std::size_t at = 0; at < expected_pixels.size(); at += 4) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const int delta = std::abs(static_cast<int>(actual.pixels[at + channel]) -
											   static_cast<int>(expected_pixels[at + channel]));
					maximum = std::max<std::uint32_t>(maximum, static_cast<std::uint32_t>(delta));
					changed = changed || delta != 0;
					diff[at + channel] = static_cast<std::uint8_t>(std::min(255, delta * 16));
				}
				diff[at + 3] = 255;
				differing += changed ? 1U : 0U;
			}
			static_cast<void>(lodepng::encode("scene_pbr_diff.png", diff, width, height));
			const std::size_t pixels = static_cast<std::size_t>(width) * height;
			const bool pass = maximum <= 3 && differing * 1000 < pixels;
			std::cout << std::format(
				"scene diff: differing_pixels={} max_channel_delta={} threshold_pixels<={} result={}\n", differing,
				maximum, ((pixels + 999) / 1000) - 1, pass ? "pass" : "fail");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!pass) {
				return std::unexpected(
					core::Error::graphics("the scene capture differs from the golden beyond tolerance"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> shadow_diff() {
			const std::filesystem::path golden_path = std::filesystem::path("tests") / "golden" / "scene_shadows.png";
			std::vector<std::uint8_t> expected_pixels;
			unsigned width = 0;
			unsigned height = 0;
			if (const unsigned error = lodepng::decode(expected_pixels, width, height, golden_path.string());
				error != 0) {
				return std::unexpected(
					core::Error::asset(std::format("{}: {}", golden_path.string(), lodepng_error_text(error))));
			}
			if (!SDL_Init(SDL_INIT_VIDEO)) {
				return std::unexpected(sdl_error("initializing SDL video"));
			}
			COLBY_DEFER(SDL_Quit());
			auto gpu_result = engine::Gpu::open(nullptr);
			if (!gpu_result) {
				return std::unexpected(gpu_result.error());
			}
			std::unique_ptr<engine::Gpu> const gpu = std::move(*gpu_result);
			const auto scene_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "scene.spv";
			const auto shadow_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "shadow.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, post_shader, width, height);
			if (!capture_result) {
				return std::unexpected(capture_result.error());
			}
			std::unique_ptr<engine::SceneCapture> const capture = std::move(*capture_result);
			const engine::SceneDescription scene = engine::shadow_scene_description();
			auto actual_result = capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			const engine::CapturedImage& actual = *actual_result;
			static_cast<void>(lodepng::encode("scene_shadows_actual.png", actual.pixels, actual.width, actual.height));
			if (actual.width != width || actual.height != height || actual.pixels.size() != expected_pixels.size()) {
				return std::unexpected(core::Error::graphics("the scene capture size does not match the golden"));
			}
			std::vector<std::uint8_t> diff(expected_pixels.size());
			std::size_t differing = 0;
			std::uint32_t maximum = 0;
			for (std::size_t at = 0; at < expected_pixels.size(); at += 4) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const int delta = std::abs(static_cast<int>(actual.pixels[at + channel]) -
											   static_cast<int>(expected_pixels[at + channel]));
					maximum = std::max<std::uint32_t>(maximum, static_cast<std::uint32_t>(delta));
					changed = changed || delta != 0;
					diff[at + channel] = static_cast<std::uint8_t>(std::min(255, delta * 16));
				}
				diff[at + 3] = 255;
				differing += changed ? 1U : 0U;
			}
			static_cast<void>(lodepng::encode("scene_shadows_diff.png", diff, width, height));
			const std::size_t pixels = static_cast<std::size_t>(width) * height;
			const bool pass = maximum <= 3 && differing * 1000 < pixels;
			std::cout << std::format(
				"shadow diff: differing_pixels={} max_channel_delta={} threshold_pixels<={} result={}\n", differing,
				maximum, ((pixels + 999) / 1000) - 1, pass ? "pass" : "fail");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!pass) {
				return std::unexpected(
					core::Error::graphics("the scene capture differs from the golden beyond tolerance"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> lamps_diff() {
			const std::filesystem::path golden_path = std::filesystem::path("tests") / "golden" / "scene_lamps.png";
			std::vector<std::uint8_t> expected_pixels;
			unsigned width = 0;
			unsigned height = 0;
			if (const unsigned error = lodepng::decode(expected_pixels, width, height, golden_path.string());
				error != 0) {
				return std::unexpected(
					core::Error::asset(std::format("{}: {}", golden_path.string(), lodepng_error_text(error))));
			}
			if (!SDL_Init(SDL_INIT_VIDEO)) {
				return std::unexpected(sdl_error("initializing SDL video"));
			}
			COLBY_DEFER(SDL_Quit());
			auto gpu_result = engine::Gpu::open(nullptr);
			if (!gpu_result) {
				return std::unexpected(gpu_result.error());
			}
			std::unique_ptr<engine::Gpu> const gpu = std::move(*gpu_result);
			const auto scene_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "scene.spv";
			const auto shadow_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "shadow.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, post_shader, width, height);
			if (!capture_result) {
				return std::unexpected(capture_result.error());
			}
			std::unique_ptr<engine::SceneCapture> const capture = std::move(*capture_result);
			const engine::SceneDescription scene = engine::lamp_scene_description();
			auto actual_result = capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			const engine::CapturedImage& actual = *actual_result;
			static_cast<void>(lodepng::encode("scene_lamps_actual.png", actual.pixels, actual.width, actual.height));
			if (actual.width != width || actual.height != height || actual.pixels.size() != expected_pixels.size()) {
				return std::unexpected(core::Error::graphics("the lamp capture size does not match the golden"));
			}
			std::vector<std::uint8_t> diff(expected_pixels.size());
			std::size_t differing = 0;
			std::uint32_t maximum = 0;
			for (std::size_t at = 0; at < expected_pixels.size(); at += 4) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const int delta = std::abs(static_cast<int>(actual.pixels[at + channel]) -
											   static_cast<int>(expected_pixels[at + channel]));
					maximum = std::max<std::uint32_t>(maximum, static_cast<std::uint32_t>(delta));
					changed = changed || delta != 0;
					diff[at + channel] = static_cast<std::uint8_t>(std::min(255, delta * 16));
				}
				diff[at + 3] = 255;
				differing += changed ? 1U : 0U;
			}
			static_cast<void>(lodepng::encode("scene_lamps_diff.png", diff, width, height));
			const std::size_t pixels = static_cast<std::size_t>(width) * height;
			const bool pass = maximum <= 3 && differing * 1000 < pixels;
			std::cout << std::format(
				"lamps diff: differing_pixels={} max_channel_delta={} threshold_pixels<={} result={}\n", differing,
				maximum, ((pixels + 999) / 1000) - 1, pass ? "pass" : "fail");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!pass) {
				return std::unexpected(
					core::Error::graphics("the lamp capture differs from the golden beyond tolerance"));
			}
			return {};
		}

	} // namespace

	core::Result<> run(const std::vector<std::string>& arguments) {
		auto parsed = parse_options(arguments);
		if (!parsed) {
			return std::unexpected(parsed.error());
		}
		const Options options = *parsed;
		if (options.mesh_diff) {
			return mesh_diff();
		}
		if (options.scene_diff) {
			return scene_diff();
		}
		if (options.shadow_diff) {
			return shadow_diff();
		}
		if (options.lamps_diff) {
			return lamps_diff();
		}

		if (options.steps_mode) {
			const std::uint64_t digest = digest::run(options.steps, digest::scripted_events());
			std::cout << std::format("steps={} digest={:016x}\n", options.steps, digest);
			return {};
		}

		if (!SDL_Init(SDL_INIT_VIDEO)) {
			return std::unexpected(sdl_error("initializing SDL video"));
		}
		COLBY_DEFER(SDL_Quit());

		SDL_Window* window =
			SDL_CreateWindow("colby", WINDOW_WIDTH, WINDOW_HEIGHT, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN);
		if (window == nullptr) {
			return std::unexpected(sdl_error("creating the colby window"));
		}
		COLBY_DEFER(SDL_DestroyWindow(window));

		std::uint64_t iterations = 0;
		{
			auto gpu_result = engine::Gpu::open(window);
			if (!gpu_result) {
				return std::unexpected(gpu_result.error());
			}
			std::unique_ptr<engine::Gpu> const gpu = std::move(*gpu_result);

			const std::filesystem::path triangle_shader =
				std::filesystem::path(COLBY_SHADER_DIRECTORY) / "camera_cube.spv";
			auto renderer_result = engine::Renderer::create(*gpu, window, triangle_shader);
			if (!renderer_result) {
				return std::unexpected(renderer_result.error());
			}
			std::unique_ptr<engine::Renderer> const renderer = std::move(*renderer_result);

			// boxed before the world and never moved afterwards: the query table
			// installed into the world holds this simulation's address.
			std::unique_ptr<physics::Simulation> const simulation = std::make_unique<physics::Simulation>();
			core::abi::World world;
			world.install_physics(simulation->table());
			install_console(world);
			core::abi::Input input;
			int pixel_width = 0;
			int pixel_height = 0;
			if (SDL_GetWindowSizeInPixels(window, &pixel_width, &pixel_height)) {
				input.set_viewport(static_cast<double>(pixel_width), static_cast<double>(pixel_height));
				if (pixel_height > 0) {
					world.aspect = static_cast<float>(pixel_width) / static_cast<float>(pixel_height);
				}
			}
			static_cast<void>(SDL_StartTextInput(window));

			OrbitControl orbit;
			orbit.update(world);
			world.snap_camera();
			world.settle();

			step::Slots slots;
			slots.game_update = [&orbit](core::abi::World& stepped) {
				orbit.update(stepped);
			};

			core::Clock clock;
			bool quit = false;
			std::uint64_t minimized_iterations = 0;
			while (!quit && !world.quit) {
				double mouse_scale_x = 1.0;
				double mouse_scale_y = 1.0;
				{
					int logical_width = 0;
					int logical_height = 0;
					int physical_width = 0;
					int physical_height = 0;
					if (SDL_GetWindowSize(window, &logical_width, &logical_height) &&
						SDL_GetWindowSizeInPixels(window, &physical_width, &physical_height) && logical_width > 0 &&
						logical_height > 0) {
						mouse_scale_x = static_cast<double>(physical_width) / static_cast<double>(logical_width);
						mouse_scale_y = static_cast<double>(physical_height) / static_cast<double>(logical_height);
					}
				}

				SDL_Event event{};
				while (SDL_PollEvent(&event)) {
					input::apply(input, event, 0.0, 0.0, mouse_scale_x, mouse_scale_y);
					switch (event.type) {
					case SDL_EVENT_QUIT:
					case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
						quit = true;
						break;
					case SDL_EVENT_KEY_DOWN:
						if (event.key.scancode == SDL_SCANCODE_ESCAPE) {
							quit = true;
						}
						break;
					case SDL_EVENT_WINDOW_RESIZED:
					case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
						resize_now(*renderer, window);
						break;
					case SDL_EVENT_WINDOW_MINIMIZED:
						renderer->resize(0, 0);
						break;
					case SDL_EVENT_WINDOW_RESTORED:
						resize_now(*renderer, window);
						break;
					default:
						break;
					}
				}

				if (quit) {
					break;
				}

				if (options.resize_stress) {
					apply_resize_stress(window, iterations);
				}

				// the pace is set before the time it applies to is measured.
				const bool paused = world.cvars.boolean("sim.pause").value_or(false);
				const float speed = world.cvars.floating("sim.speed").value_or(1.0F);
				clock.set_rate(step::rate_of(world.cvars));
				clock.set_speed(paused ? 0.0F : speed);
				static_cast<void>(clock.tick());

				step::pay(world, clock);

				const float gravity = world.cvars.floating("phys.gravity").value_or(-9.81F);
				world.gravity = core::Vec3(0.0F, gravity, 0.0F);

				// the window's shape is host input too, and gameplay asking for it
				// inside a step is given this frame's answer rather than last frame's.
				int width = 0;
				int height = 0;
				if (SDL_GetWindowSizeInPixels(window, &width, &height)) {
					input.set_viewport(static_cast<double>(width), static_cast<double>(height));
					if (height > 0) {
						world.aspect = static_cast<float>(width) / static_cast<float>(height);
					}
				}

				// read once for the whole pass: two steps of one frame are the same
				// length whatever a console said between them.
				const core::Rate rate = clock.rate();
				while (const auto time = clock.step()) {
					step::run(world, slots, *simulation, input, rate, *time, false);
				}

				world.set_interpolation(clock.interpolation());

				if (renderer->size().first == 0) {
					++minimized_iterations;
				}

				const core::Mat4 view_projection = world.render_camera().view_projection(world.aspect);
				if (const auto result = renderer->render(view_projection); !result) {
					return std::unexpected(result.error());
				}

				++iterations;
				if (options.bounded && iterations >= options.frames) {
					break;
				}
			}

			COLBY_INFO(std::format("window loop stopped after {} iterations", iterations),
					   core::field("resize_stress", options.resize_stress),
					   core::field("minimized_iterations", minimized_iterations));
		}

		const std::uint64_t validation_problems = engine::Gpu::validation_problems();
		if (validation_problems != 0) {
			return std::unexpected(core::Error::graphics(
				std::format("vulkan validation reported {} warning/error message(s)", validation_problems)));
		}

		return {};
	}

} // namespace colby::runtime
