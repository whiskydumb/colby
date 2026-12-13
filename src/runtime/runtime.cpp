#include "runtime/runtime.hpp"

#include "core/defer.hpp"
#include "core/log.hpp"
#include "engine/engine.hpp"
#include "engine/gpu.hpp"
#include "engine/mesh_capture.hpp"

#include <lodepng.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <charconv>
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

		struct Options {
			bool bounded = false;
			std::uint32_t frames = 0;
			bool resize_stress = false;
			bool mesh_diff = false;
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
				return std::unexpected(
					core::Error::err(std::format("--frames needs a positive integer, got '{}'", text)));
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

		[[nodiscard]] std::uint32_t nonnegative_dimension(std::int32_t value) {
			return value <= 0 ? 0U : static_cast<std::uint32_t>(value);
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
				std::filesystem::path(COLBY_SHADER_DIRECTORY) / "triangle.spv";
			auto renderer_result = engine::Renderer::create(*gpu, window, triangle_shader);
			if (!renderer_result) {
				return std::unexpected(renderer_result.error());
			}
			std::unique_ptr<engine::Renderer> const renderer = std::move(*renderer_result);

			bool quit = false;
			std::uint64_t minimized_iterations = 0;
			while (!quit) {
				SDL_Event event{};
				while (SDL_PollEvent(&event)) {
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
						renderer->resize(nonnegative_dimension(event.window.data1),
										 nonnegative_dimension(event.window.data2));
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

				if (renderer->size().first == 0) {
					++minimized_iterations;
				}

				if (const auto result = renderer->render(); !result) {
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
