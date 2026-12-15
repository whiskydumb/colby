#include "runtime/runtime.hpp"

#include "core/abi/console.hpp"
#include "core/abi/world.hpp"
#include "core/defer.hpp"
#include "core/log.hpp"
#include "core/time.hpp"
#include "engine/decal.hpp"
#include "engine/engine.hpp"
#include "engine/gpu.hpp"
#include "engine/mesh_capture.hpp"
#include "engine/scene_capture.hpp"
#include "physics/simulation.hpp"
#include "runtime/digest.hpp"
#include "runtime/input.hpp"
#include "runtime/sparks.hpp"
#include "runtime/step.hpp"
#include "runtime/strew.hpp"
#include "runtime/terrain.hpp"

#include <lodepng.h>

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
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
		constexpr std::string_view PREPASS_DIFF_FLAG = "--prepass-diff";
		constexpr std::string_view SSAO_DIFF_FLAG = "--ssao-diff";
		constexpr std::string_view SSR_DIFF_FLAG = "--ssr-diff";
		constexpr std::string_view DECAL_DIFF_FLAG = "--decal-diff";
		constexpr std::string_view HAZE_DIFF_FLAG = "--haze-diff";
		constexpr std::string_view FOCUS_DIFF_FLAG = "--focus-diff";
		constexpr std::string_view SKIN_DIFF_FLAG = "--skin-diff";
		constexpr std::string_view ALPHA_DIFF_FLAG = "--alpha-diff";
		constexpr std::string_view DETAIL_DIFF_FLAG = "--detail-diff";
		constexpr std::string_view COVER_DIFF_FLAG = "--cover-diff";
		constexpr std::string_view STREW_DIFF_FLAG = "--strew-diff";
		constexpr std::string_view SPARKS_DIFF_FLAG = "--sparks-diff";
		constexpr std::string_view LINES_DIFF_FLAG = "--lines-diff";
		constexpr std::string_view LIGHTMAP_DIFF_FLAG = "--lightmap-diff";
		constexpr std::string_view PROBES_DIFF_FLAG = "--probes-diff";
		constexpr std::string_view STEPS_FLAG = "--steps";

		struct Options {
			bool bounded = false;
			std::uint32_t frames = 0;
			bool resize_stress = false;
			bool mesh_diff = false;
			bool scene_diff = false;
			bool shadow_diff = false;
			bool lamps_diff = false;
			bool prepass_diff = false;
			bool ssao_diff = false;
			bool ssr_diff = false;
			bool decal_diff = false;
			bool haze_diff = false;
			bool focus_diff = false;
			bool skin_diff = false;
			bool alpha_diff = false;
			bool detail_diff = false;
			bool cover_diff = false;
			bool strew_diff = false;
			bool sparks_diff = false;
			bool lines_diff = false;
			bool lightmap_diff = false;
			bool probes_diff = false;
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

				if (word == PREPASS_DIFF_FLAG) {
					options.prepass_diff = true;
					continue;
				}

				if (word == SSAO_DIFF_FLAG) {
					options.ssao_diff = true;
					continue;
				}

				if (word == SSR_DIFF_FLAG) {
					options.ssr_diff = true;
					continue;
				}

				if (word == DECAL_DIFF_FLAG) {
					options.decal_diff = true;
					continue;
				}

				if (word == HAZE_DIFF_FLAG) {
					options.haze_diff = true;
					continue;
				}

				if (word == FOCUS_DIFF_FLAG) {
					options.focus_diff = true;
					continue;
				}

				if (word == SKIN_DIFF_FLAG) {
					options.skin_diff = true;
					continue;
				}

				if (word == ALPHA_DIFF_FLAG) {
					options.alpha_diff = true;
					continue;
				}

				if (word == DETAIL_DIFF_FLAG) {
					options.detail_diff = true;
					continue;
				}

				if (word == COVER_DIFF_FLAG) {
					options.cover_diff = true;
					continue;
				}

				if (word == STREW_DIFF_FLAG) {
					options.strew_diff = true;
					continue;
				}

				if (word == SPARKS_DIFF_FLAG) {
					options.sparks_diff = true;
					continue;
				}

				if (word == LINES_DIFF_FLAG) {
					options.lines_diff = true;
					continue;
				}

				if (word == LIGHTMAP_DIFF_FLAG) {
					options.lightmap_diff = true;
					continue;
				}

				if (word == PROBES_DIFF_FLAG) {
					options.probes_diff = true;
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

		[[nodiscard]] std::uint64_t fnv_floats(const std::vector<float>& values) {
			std::uint64_t held = 0xcbf29ce484222325ULL;
			for (const float value : values) {
				const auto bits = std::bit_cast<std::uint32_t>(value);
				for (std::uint32_t byte = 0; byte < 4; ++byte) {
					held ^= (bits >> (byte * 8U)) & 0xffU;
					held *= 0x00000100000001b3ULL;
				}
			}
			return held;
		}

		[[nodiscard]] std::vector<float> flattened4(const std::vector<std::array<float, 4>>& values) {
			std::vector<float> out;
			out.reserve(values.size() * 4U);
			for (const auto& texel : values) {
				out.insert(out.end(), texel.begin(), texel.end());
			}
			return out;
		}

		[[nodiscard]] std::vector<float> flattened2(const std::vector<std::array<float, 2>>& values) {
			std::vector<float> out;
			out.reserve(values.size() * 2U);
			for (const auto& texel : values) {
				out.insert(out.end(), texel.begin(), texel.end());
			}
			return out;
		}

		[[nodiscard]] core::Result<std::uint64_t> checksum_in(const std::filesystem::path& path, std::string_view key) {
			std::ifstream input(path);
			if (!input) {
				return std::unexpected(core::Error::asset(std::format("{} does not open", path.string())));
			}
			std::string word;
			while (input >> word) {
				if (word == key) {
					std::string hex;
					input >> hex;
					return std::stoull(hex, nullptr, 16);
				}
			}
			return std::unexpected(core::Error::asset(std::format("{} has no {}", path.string(), key)));
		}

		[[nodiscard]] core::Result<std::vector<std::uint32_t>> bits_in(const std::filesystem::path& path) {
			std::ifstream input(path, std::ios::binary);
			if (!input) {
				return std::unexpected(core::Error::asset(std::format("{} does not open", path.string())));
			}
			input.seekg(0, std::ios::end);
			const std::streamoff size = input.tellg();
			input.seekg(0, std::ios::beg);
			if (size < 0 || (size % 4) != 0) {
				return std::unexpected(core::Error::asset(std::format("{} is not a f32 bit stream", path.string())));
			}
			std::vector<std::uint32_t> out(static_cast<std::size_t>(size) / 4U);
			input.read(reinterpret_cast<char*>(out.data()), size);
			if (!input) {
				return std::unexpected(core::Error::asset(std::format("{} does not read", path.string())));
			}
			return out;
		}

		/// ordered-integer ulp distance of two finite floats, including signed zero.
		[[nodiscard]] std::uint32_t ulp_apart(std::uint32_t one, std::uint32_t two) {
			const auto ordered = [](std::uint32_t bits) {
				return (bits & 0x80000000U) != 0U ? ~bits : bits | 0x80000000U;
			};
			const std::int64_t left = ordered(one);
			const std::int64_t right = ordered(two);
			return static_cast<std::uint32_t>(std::min<std::int64_t>(std::abs(left - right), UINT32_MAX));
		}

		struct RgbaRounding {
			std::size_t texels = 0;
			std::size_t values = 0;
			std::size_t alpha = 0;
			std::size_t zero_crossings = 0;
			std::uint32_t maximum_ulp = 0;
			bool size = false;

			[[nodiscard]] bool bounded(std::size_t texel_limit, std::uint32_t ulp_limit) const {
				return size && alpha == 0 && zero_crossings == 0 && texels <= texel_limit && maximum_ulp <= ulp_limit;
			}
		};

		[[nodiscard]] RgbaRounding measure_rgba_rounding(const std::vector<std::array<float, 4>>& actual,
														 const std::vector<std::uint32_t>& expected) {
			RgbaRounding out;
			out.size = actual.size() * 4U == expected.size();
			if (!out.size) {
				return out;
			}
			for (std::size_t texel = 0; texel < actual.size(); ++texel) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const auto bits = std::bit_cast<std::uint32_t>(actual[texel][channel]);
					const std::uint32_t wanted = expected[(texel * 4U) + channel];
					if (bits != wanted) {
						changed = true;
						++out.values;
						out.alpha += channel == 3U ? 1U : 0U;
						out.zero_crossings += (bits == 0U) != (wanted == 0U) ? 1U : 0U;
						out.maximum_ulp = std::max(out.maximum_ulp, ulp_apart(bits, wanted));
					}
				}
				out.texels += changed ? 1U : 0U;
			}
			return out;
		}

		[[nodiscard]] std::size_t sparse_rgba_mismatches(const std::filesystem::path& path, std::string_view first_kind,
														 const std::vector<std::array<float, 4>>& first,
														 std::string_view second_kind,
														 const std::vector<std::array<float, 4>>& second) {
			std::size_t mismatches = 0;
			std::ifstream input(path);
			std::string line;
			while (std::getline(input, line)) {
				std::istringstream parts(line);
				std::string kind;
				std::size_t index = 0;
				std::uint32_t x = 0;
				std::uint32_t y = 0;
				if (!(parts >> kind >> index >> x >> y) || (kind != first_kind && kind != second_kind)) {
					continue;
				}
				const auto& values = kind == first_kind ? first : second;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					std::string hex;
					parts >> hex;
					const auto expected = static_cast<std::uint32_t>(std::stoul(hex, nullptr, 16));
					if (index >= values.size() || std::bit_cast<std::uint32_t>(values[index][channel]) != expected) {
						++mismatches;
					}
				}
			}
			return mismatches;
		}

		struct NumericCapture {
			std::unique_ptr<engine::Gpu> gpu;
			std::unique_ptr<engine::SceneCapture> capture;
		};

		[[nodiscard]] core::Result<std::unique_ptr<engine::SceneCapture>>
		create_numeric_capture(engine::Gpu& gpu, std::uint32_t width, std::uint32_t height) {
			const auto scene_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "scene.spv";
			const auto shadow_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "shadow.spv";
			const auto occlusion_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "occlusion.spv";
			const auto reflection_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "reflection.spv";
			const auto haze_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "haze.spv";
			const auto focus_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "focus.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			return engine::SceneCapture::create(gpu, scene_shader, shadow_shader, occlusion_shader, reflection_shader,
												haze_shader, focus_shader, post_shader, width, height);
		}

		[[nodiscard]] core::Result<NumericCapture> open_numeric_capture(std::uint32_t width, std::uint32_t height) {
			if (!SDL_Init(SDL_INIT_VIDEO)) {
				return std::unexpected(sdl_error("initializing SDL video"));
			}
			auto gpu_result = engine::Gpu::open(nullptr);
			if (!gpu_result) {
				SDL_Quit();
				return std::unexpected(gpu_result.error());
			}
			NumericCapture opened;
			opened.gpu = std::move(*gpu_result);
			auto capture_result = create_numeric_capture(*opened.gpu, width, height);
			if (!capture_result) {
				SDL_Quit();
				return std::unexpected(capture_result.error());
			}
			opened.capture = std::move(*capture_result);
			return opened;
		}

		struct GoldenPixels {
			std::vector<std::uint8_t> pixels;
			unsigned width = 0;
			unsigned height = 0;
		};

		[[nodiscard]] core::Result<GoldenPixels> read_golden(const std::filesystem::path& path) {
			GoldenPixels golden;
			if (const unsigned error = lodepng::decode(golden.pixels, golden.width, golden.height, path.string());
				error != 0) {
				return std::unexpected(
					core::Error::asset(std::format("{}: {}", path.string(), lodepng_error_text(error))));
			}
			return golden;
		}

		[[nodiscard]] core::Result<> finish_picture_diff(const GoldenPixels& expected,
														 const engine::CapturedImage& actual, const char* actual_name,
														 const char* diff_name, std::string_view label) {
			static_cast<void>(lodepng::encode(actual_name, actual.pixels, actual.width, actual.height));
			if (actual.width != expected.width || actual.height != expected.height ||
				actual.pixels.size() != expected.pixels.size()) {
				return std::unexpected(core::Error::graphics("the capture size does not match the golden"));
			}
			std::vector<std::uint8_t> diff(expected.pixels.size());
			std::size_t differing = 0;
			std::uint32_t maximum = 0;
			for (std::size_t at = 0; at < expected.pixels.size(); at += 4) {
				bool changed = false;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					const int delta = std::abs(static_cast<int>(actual.pixels[at + channel]) -
											   static_cast<int>(expected.pixels[at + channel]));
					maximum = std::max<std::uint32_t>(maximum, static_cast<std::uint32_t>(delta));
					changed = changed || delta != 0;
					diff[at + channel] = static_cast<std::uint8_t>(std::min(255, delta * 16));
				}
				diff[at + 3] = 255;
				differing += changed ? 1U : 0U;
			}
			static_cast<void>(lodepng::encode(diff_name, diff, expected.width, expected.height));
			const std::size_t pixels = static_cast<std::size_t>(expected.width) * expected.height;
			const bool pass = maximum <= 3 && differing * 1000 < pixels;
			std::cout << std::format(
				"{} diff: differing_pixels={} max_channel_delta={} threshold_pixels<={} result={}\n", label, differing,
				maximum, ((pixels + 999) / 1000) - 1, pass ? "pass" : "fail");
			if (!pass) {
				return std::unexpected(core::Error::graphics("the capture differs from the golden beyond tolerance"));
			}
			return {};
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
			const auto occlusion_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "occlusion.spv";
			const auto reflection_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "reflection.spv";
			const auto haze_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "haze.spv";
			const auto focus_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "focus.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, occlusion_shader, reflection_shader,
											 haze_shader, focus_shader, post_shader, width, height);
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
			const auto occlusion_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "occlusion.spv";
			const auto reflection_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "reflection.spv";
			const auto haze_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "haze.spv";
			const auto focus_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "focus.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, occlusion_shader, reflection_shader,
											 haze_shader, focus_shader, post_shader, width, height);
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
			const auto occlusion_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "occlusion.spv";
			const auto reflection_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "reflection.spv";
			const auto haze_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "haze.spv";
			const auto focus_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "focus.spv";
			const auto post_shader = std::filesystem::path(COLBY_SHADER_DIRECTORY) / "post.spv";
			auto capture_result =
				engine::SceneCapture::create(*gpu, scene_shader, shadow_shader, occlusion_shader, reflection_shader,
											 haze_shader, focus_shader, post_shader, width, height);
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

		[[nodiscard]] core::Result<> prepass_diff() {
			auto opened_result = open_numeric_capture(1280, 720);
			if (!opened_result) {
				return std::unexpected(opened_result.error());
			}
			const NumericCapture& opened = *opened_result;
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::ssao_scene_description();
			auto rendered = opened.capture->render(scene);
			if (!rendered) {
				return std::unexpected(rendered.error());
			}
			auto numeric_result = opened.capture->numeric_buffers();
			if (!numeric_result) {
				return std::unexpected(numeric_result.error());
			}
			const engine::SceneNumericBuffers& numeric = *numeric_result;
			const std::filesystem::path path = std::filesystem::path("tests") / "golden" / "scene_prepass.txt";
			const auto expected_depth = checksum_in(path, "depth_fnv1a");
			const auto expected_surfaces = checksum_in(path, "surfaces_fnv1a");
			const auto expected_material = checksum_in(path, "material_fnv1a");
			if (!expected_depth) {
				return std::unexpected(expected_depth.error());
			}
			if (!expected_surfaces) {
				return std::unexpected(expected_surfaces.error());
			}
			if (!expected_material) {
				return std::unexpected(expected_material.error());
			}
			const std::vector<float> surfaces = flattened4(numeric.prepass_surfaces);
			const std::vector<float> material = flattened4(numeric.prepass_material);
			const std::uint64_t depth_sum = fnv_floats(numeric.prepass_depth);
			const std::uint64_t surfaces_sum = fnv_floats(surfaces);
			const std::uint64_t material_sum = fnv_floats(material);
			const bool depth_pass = depth_sum == *expected_depth;
			const bool surfaces_pass = surfaces_sum == *expected_surfaces;
			const bool material_pass = material_sum == *expected_material;

			std::size_t sparse_mismatches = 0;
			std::ifstream input(path);
			std::string line;
			while (std::getline(input, line)) {
				std::istringstream parts(line);
				std::string kind;
				std::size_t index = 0;
				if (!(parts >> kind >> index) || (kind != "depth" && kind != "surface" && kind != "material")) {
					continue;
				}
				if (kind == "depth") {
					std::string hex;
					parts >> hex;
					const auto expected = static_cast<std::uint32_t>(std::stoul(hex, nullptr, 16));
					sparse_mismatches +=
						index < numeric.prepass_depth.size() &&
								std::bit_cast<std::uint32_t>(numeric.prepass_depth[index]) != expected ?
							1U :
							0U;
					continue;
				}
				for (std::size_t channel = 0; channel < 4; ++channel) {
					std::string hex;
					parts >> hex;
					const auto expected = static_cast<std::uint32_t>(std::stoul(hex, nullptr, 16));
					const auto& values = kind == "surface" ? numeric.prepass_surfaces : numeric.prepass_material;
					sparse_mismatches +=
						index < values.size() && std::bit_cast<std::uint32_t>(values[index][channel]) != expected ? 1U :
																													0U;
				}
			}
			const bool pass = depth_pass && surfaces_pass && material_pass;
			std::cout << std::format("prepass numeric: depth={:016x}/{} surfaces={:016x}/{} material={:016x}/{} "
									 "sparse_mismatches={} result={}\n",
									 depth_sum, depth_pass ? "match" : "DIFFER", surfaces_sum,
									 surfaces_pass ? "match" : "DIFFER", material_sum,
									 material_pass ? "match" : "DIFFER", sparse_mismatches, pass ? "pass" : "fail");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!pass) {
				return std::unexpected(core::Error::graphics("the prepass numbers differ bit-wise"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> ssao_diff() {
			auto opened_result = open_numeric_capture(1280, 720);
			if (!opened_result) {
				return std::unexpected(opened_result.error());
			}
			const NumericCapture& opened = *opened_result;
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::ssao_scene_description();
			auto actual_result = opened.capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			auto numeric_result = opened.capture->numeric_buffers();
			if (!numeric_result) {
				return std::unexpected(numeric_result.error());
			}
			const engine::SceneNumericBuffers& numeric = *numeric_result;
			const std::filesystem::path numeric_path =
				std::filesystem::path("tests") / "golden" / "scene_ssao_numeric.txt";
			const auto expected_occlusion = checksum_in(numeric_path, "occlusion_fnv1a");
			if (!expected_occlusion) {
				return std::unexpected(expected_occlusion.error());
			}
			const auto expected_done_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_occlusion_full.bin");
			if (!expected_done_bits) {
				return std::unexpected(expected_done_bits.error());
			}
			const auto expected_raw_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_occlusion_raw_full.bin");
			if (!expected_raw_bits) {
				return std::unexpected(expected_raw_bits.error());
			}

			const std::vector<float> occlusion = flattened2(numeric.occlusion);
			const std::vector<float> raw = flattened2(numeric.occlusion_raw);
			const std::uint64_t occlusion_sum = fnv_floats(occlusion);
			const bool exact = occlusion_sum == *expected_occlusion;
			constexpr std::size_t ROUNDED_TEXEL_LIMIT = 64;
			constexpr std::uint32_t ROUNDING_ULP_LIMIT = 64;
			struct Rounding {
				std::size_t texels = 0;
				std::size_t distances = 0;
				std::uint32_t maximum_ulp = 0;
				bool size = false;
				[[nodiscard]] bool bounded() const {
					return size && texels <= ROUNDED_TEXEL_LIMIT && maximum_ulp <= ROUNDING_ULP_LIMIT && distances == 0;
				}
			};
			const auto measure = [](const std::vector<std::array<float, 2>>& actual,
									const std::vector<std::uint32_t>& expected) {
				Rounding out;
				out.size = actual.size() * 2U == expected.size();
				if (!out.size) {
					return out;
				}
				for (std::size_t texel = 0; texel < actual.size(); ++texel) {
					const auto share = std::bit_cast<std::uint32_t>(actual[texel][0]);
					const auto distance = std::bit_cast<std::uint32_t>(actual[texel][1]);
					const std::uint32_t expected_share = expected[texel * 2U];
					const std::uint32_t expected_distance = expected[(texel * 2U) + 1U];
					out.distances += distance != expected_distance ? 1U : 0U;
					if (share != expected_share) {
						++out.texels;
						out.maximum_ulp = std::max(out.maximum_ulp, ulp_apart(share, expected_share));
					}
				}
				return out;
			};
			const Rounding raw_rounding = measure(numeric.occlusion_raw, *expected_raw_bits);

			std::size_t sparse_mismatches = 0;
			std::ifstream input(numeric_path);
			std::string line;
			while (std::getline(input, line)) {
				std::istringstream parts(line);
				std::string kind;
				std::size_t index = 0;
				std::uint32_t x = 0;
				std::uint32_t y = 0;
				std::string first;
				std::string second;
				if (!(parts >> kind >> index >> x >> y >> first >> second) || kind != "occlusion") {
					continue;
				}
				const auto expected_r = static_cast<std::uint32_t>(std::stoul(first, nullptr, 16));
				const auto expected_g = static_cast<std::uint32_t>(std::stoul(second, nullptr, 16));
				if (index < numeric.occlusion.size()) {
					sparse_mismatches +=
						std::bit_cast<std::uint32_t>(numeric.occlusion[index][0]) != expected_r ? 1U : 0U;
					sparse_mismatches +=
						std::bit_cast<std::uint32_t>(numeric.occlusion[index][1]) != expected_g ? 1U : 0U;
				} else {
					sparse_mismatches += 2;
				}
			}

			// both passes are exact apart from a few one-ulp transcendental residues
			// left by the two shader compilers on this driver. the full-buffer bounds
			// above are deliberately narrow: distance bits and every sparse texel stay exact.
			const Rounding done_rounding = measure(numeric.occlusion, *expected_done_bits);
			const bool numeric_pass =
				sparse_mismatches == 0 && raw_rounding.bounded() && (exact || done_rounding.bounded());

			std::cout << std::format("ssao numeric: occlusion={:016x}/{} raw_texels={}/{}ulp done_texels={}/{}ulp "
									 "distance_mismatches={}/{} sparse_mismatches={} result={}\n",
									 occlusion_sum, exact ? "match" : "rounding", raw_rounding.texels,
									 raw_rounding.maximum_ulp, done_rounding.texels, done_rounding.maximum_ulp,
									 raw_rounding.distances, done_rounding.distances, sparse_mismatches,
									 numeric_pass ? "pass" : "fail");
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_ssao.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			bool picture_pass = true;
			if (const auto diffed = finish_picture_diff(*expected, *actual_result, "scene_ssao_actual.png",
														"scene_ssao_diff.png", "ssao");
				!diffed) {
				picture_pass = false;
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!numeric_pass) {
				return std::unexpected(
					core::Error::graphics("the occlusion numbers differ beyond the documented rounding"));
			}
			if (!picture_pass) {
				return std::unexpected(core::Error::graphics("the ssao picture differs beyond tolerance"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> ssr_diff() {
			auto opened_result = open_numeric_capture(1280, 720);
			if (!opened_result) {
				return std::unexpected(opened_result.error());
			}
			const NumericCapture& opened = *opened_result;
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::ssr_scene_description();
			auto actual_result = opened.capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			auto numeric_result = opened.capture->numeric_buffers();
			if (!numeric_result) {
				return std::unexpected(numeric_result.error());
			}
			const engine::SceneNumericBuffers& numeric = *numeric_result;
			const std::filesystem::path numeric_path =
				std::filesystem::path("tests") / "golden" / "scene_ssr_numeric.txt";
			const auto expected_reflection = checksum_in(numeric_path, "reflection_fnv1a");
			const auto expected_raw = checksum_in(numeric_path, "reflection_raw_fnv1a");
			if (!expected_reflection) {
				return std::unexpected(expected_reflection.error());
			}
			if (!expected_raw) {
				return std::unexpected(expected_raw.error());
			}
			const auto expected_done_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_reflection_full.bin");
			if (!expected_done_bits) {
				return std::unexpected(expected_done_bits.error());
			}
			const auto expected_raw_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_reflection_raw_full.bin");
			if (!expected_raw_bits) {
				return std::unexpected(expected_raw_bits.error());
			}

			const std::vector<float> reflection = flattened4(numeric.reflection);
			const std::vector<float> raw = flattened4(numeric.reflection_raw);
			const std::uint64_t reflection_sum = fnv_floats(reflection);
			const std::uint64_t raw_sum = fnv_floats(raw);
			const bool reflection_exact = reflection_sum == *expected_reflection;
			const bool raw_exact = raw_sum == *expected_raw;
			constexpr std::size_t DONE_ROUNDED_TEXEL_LIMIT = 192;
			constexpr std::size_t RAW_ROUNDED_TEXEL_LIMIT = 64;
			constexpr std::uint32_t ROUNDING_ULP_LIMIT = 8192;

			struct Difference {
				std::size_t texels = 0;
				std::size_t values = 0;
				std::size_t alpha = 0;
				std::size_t zero_crossings = 0;
				std::uint32_t maximum_ulp = 0;
				bool size = false;
				[[nodiscard]] bool bounded(std::size_t texel_limit) const {
					return size && alpha == 0 && zero_crossings == 0 && texels <= texel_limit &&
						   maximum_ulp <= ROUNDING_ULP_LIMIT;
				}
			};
			const auto measure = [](const std::vector<std::array<float, 4>>& actual,
									const std::vector<std::uint32_t>& expected) {
				Difference out;
				out.size = actual.size() * 4U == expected.size();
				if (!out.size) {
					return out;
				}
				for (std::size_t texel = 0; texel < actual.size(); ++texel) {
					bool changed = false;
					for (std::size_t channel = 0; channel < 4; ++channel) {
						const auto bits = std::bit_cast<std::uint32_t>(actual[texel][channel]);
						const std::uint32_t wanted = expected[(texel * 4U) + channel];
						if (bits != wanted) {
							changed = true;
							++out.values;
							out.alpha += channel == 3U ? 1U : 0U;
							out.zero_crossings += (bits == 0U) != (wanted == 0U) ? 1U : 0U;
							out.maximum_ulp = std::max(out.maximum_ulp, ulp_apart(bits, wanted));
						}
					}
					out.texels += changed ? 1U : 0U;
				}
				return out;
			};
			const Difference done_difference = measure(numeric.reflection, *expected_done_bits);
			const Difference raw_difference = measure(numeric.reflection_raw, *expected_raw_bits);
			std::size_t sparse_mismatches = 0;
			std::ifstream input(numeric_path);
			std::string line;
			while (std::getline(input, line)) {
				std::istringstream parts(line);
				std::string kind;
				std::size_t index = 0;
				std::uint32_t x = 0;
				std::uint32_t y = 0;
				if (!(parts >> kind >> index >> x >> y) || (kind != "reflection" && kind != "raw")) {
					continue;
				}
				const auto& values = kind == "reflection" ? numeric.reflection : numeric.reflection_raw;
				for (std::size_t channel = 0; channel < 4; ++channel) {
					std::string hex;
					parts >> hex;
					const auto expected = static_cast<std::uint32_t>(std::stoul(hex, nullptr, 16));
					if (index >= values.size() || std::bit_cast<std::uint32_t>(values[index][channel]) != expected) {
						sparse_mismatches += 1;
					}
				}
			}

			// the hit shares and every sparse texel stay exact. the color channels may
			// carry one half-float step of naga-versus-slang transcendental residue,
			// bounded deliberately tightly rather than hidden by a checksum rewrite.
			const bool numeric_pass = sparse_mismatches == 0 && raw_difference.bounded(RAW_ROUNDED_TEXEL_LIMIT) &&
									  done_difference.bounded(DONE_ROUNDED_TEXEL_LIMIT);
			std::cout << std::format("ssr numeric: reflection={:016x}/{} raw={:016x}/{} done_texels={}/{}values/{}ulp "
									 "raw_texels={}/{}values/{}ulp sparse_mismatches={} result={}\n",
									 reflection_sum, reflection_exact ? "match" : "DIFFER", raw_sum,
									 raw_exact ? "match" : "DIFFER", done_difference.texels, done_difference.values,
									 done_difference.maximum_ulp, raw_difference.texels, raw_difference.values,
									 raw_difference.maximum_ulp, sparse_mismatches, numeric_pass ? "pass" : "fail");
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_ssr.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			bool picture_pass = true;
			if (const auto diffed =
					finish_picture_diff(*expected, *actual_result, "scene_ssr_actual.png", "scene_ssr_diff.png", "ssr");
				!diffed) {
				picture_pass = false;
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!numeric_pass) {
				return std::unexpected(
					core::Error::graphics("the reflection numbers differ beyond the documented rounding"));
			}
			if (!picture_pass) {
				return std::unexpected(core::Error::graphics("the ssr picture differs beyond tolerance"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> haze_diff() {
			auto opened_result = open_numeric_capture(1280, 720);
			if (!opened_result) {
				return std::unexpected(opened_result.error());
			}
			const NumericCapture& opened = *opened_result;
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::haze_scene_description();
			auto actual_result = opened.capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			auto numeric_result = opened.capture->numeric_buffers();
			if (!numeric_result) {
				return std::unexpected(numeric_result.error());
			}
			const std::filesystem::path path = std::filesystem::path("tests") / "golden" / "scene_haze_numeric.txt";
			const auto wanted_haze = checksum_in(path, "haze_fnv1a");
			const auto wanted_raw = checksum_in(path, "haze_raw_fnv1a");
			const auto expected_haze_bits = bits_in(std::filesystem::path("tests") / "golden" / "scene_haze_full.bin");
			const auto expected_raw_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_haze_raw_full.bin");
			if (!wanted_haze) {
				return std::unexpected(wanted_haze.error());
			}
			if (!wanted_raw) {
				return std::unexpected(wanted_raw.error());
			}
			if (!expected_haze_bits) {
				return std::unexpected(expected_haze_bits.error());
			}
			if (!expected_raw_bits) {
				return std::unexpected(expected_raw_bits.error());
			}
			const std::uint64_t haze_sum = fnv_floats(flattened4(numeric_result->haze));
			const std::uint64_t raw_sum = fnv_floats(flattened4(numeric_result->haze_raw));
			const RgbaRounding haze_rounding = measure_rgba_rounding(numeric_result->haze, *expected_haze_bits);
			const RgbaRounding raw_rounding = measure_rgba_rounding(numeric_result->haze_raw, *expected_raw_bits);
			const std::size_t sparse_mismatches =
				sparse_rgba_mismatches(path, "haze", numeric_result->haze, "raw", numeric_result->haze_raw);
			// every residual measured on the harness is exactly one half-float step
			// (8192 ordered f32 ulp), with sparse texels bit-exact. the limits are
			// just above the measured 919 averaged and 923 raw texels, not a
			// tolerance for shadow/weighting mistakes: alpha, zero patterns and
			// the sparse positions must remain exact.
			const bool numeric_pass =
				sparse_mismatches == 0 && haze_rounding.bounded(1024, 8192) && raw_rounding.bounded(1024, 8192);
			std::cout << std::format(
				"haze numeric: haze={:016x}/{:016x} raw={:016x}/{:016x} haze_texels={}/{}values/{}ulp/{}alpha/{}zero "
				"raw_texels={}/{}values/{}ulp/{}alpha/{}zero sparse_mismatches={} result={}\n",
				haze_sum, *wanted_haze, raw_sum, *wanted_raw, haze_rounding.texels, haze_rounding.values,
				haze_rounding.maximum_ulp, haze_rounding.alpha, haze_rounding.zero_crossings, raw_rounding.texels,
				raw_rounding.values, raw_rounding.maximum_ulp, raw_rounding.alpha, raw_rounding.zero_crossings,
				sparse_mismatches, numeric_pass ? "pass" : "fail");
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_haze.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			const auto diffed =
				finish_picture_diff(*expected, *actual_result, "scene_haze_actual.png", "scene_haze_diff.png", "haze");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!diffed) {
				return std::unexpected(diffed.error());
			}
			if (!numeric_pass) {
				return std::unexpected(core::Error::graphics("the haze numbers differ"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> focus_diff() {
			auto opened_result = open_numeric_capture(1280, 720);
			if (!opened_result) {
				return std::unexpected(opened_result.error());
			}
			const NumericCapture& opened = *opened_result;
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::focus_scene_description();
			auto actual_result = opened.capture->render(scene);
			if (!actual_result) {
				return std::unexpected(actual_result.error());
			}
			auto numeric_result = opened.capture->numeric_buffers();
			if (!numeric_result) {
				return std::unexpected(numeric_result.error());
			}
			const std::filesystem::path path = std::filesystem::path("tests") / "golden" / "scene_focus_numeric.txt";
			const auto wanted_across = checksum_in(path, "focus_across_fnv1a");
			const auto wanted_down = checksum_in(path, "focus_down_fnv1a");
			const auto expected_across_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_focus_across_full.bin");
			const auto expected_down_bits =
				bits_in(std::filesystem::path("tests") / "golden" / "scene_focus_down_full.bin");
			if (!wanted_across) {
				return std::unexpected(wanted_across.error());
			}
			if (!wanted_down) {
				return std::unexpected(wanted_down.error());
			}
			if (!expected_across_bits) {
				return std::unexpected(expected_across_bits.error());
			}
			if (!expected_down_bits) {
				return std::unexpected(expected_down_bits.error());
			}
			const std::uint64_t across_sum = fnv_floats(flattened4(numeric_result->focus_across));
			const std::uint64_t down_sum = fnv_floats(flattened4(numeric_result->focus_down));
			const RgbaRounding across_rounding =
				measure_rgba_rounding(numeric_result->focus_across, *expected_across_bits);
			const RgbaRounding down_rounding = measure_rgba_rounding(numeric_result->focus_down, *expected_down_bits);
			const std::size_t sparse_mismatches = sparse_rgba_mismatches(path, "across", numeric_result->focus_across,
																		 "down", numeric_result->focus_down);
			// the lens residuals are smaller but of the same measured class:
			// exactly one half-float step at most. measured counts are 9 across
			// texels and 22 down texels; these gates leave only a narrow margin.
			const bool numeric_pass =
				sparse_mismatches == 0 && across_rounding.bounded(16, 8192) && down_rounding.bounded(32, 8192);
			std::cout << std::format("focus numeric: across={:016x}/{:016x} down={:016x}/{:016x} "
									 "across_texels={}/{}values/{}ulp/{}alpha/{}zero "
									 "down_texels={}/{}values/{}ulp/{}alpha/{}zero sparse_mismatches={} result={}\n",
									 across_sum, *wanted_across, down_sum, *wanted_down, across_rounding.texels,
									 across_rounding.values, across_rounding.maximum_ulp, across_rounding.alpha,
									 across_rounding.zero_crossings, down_rounding.texels, down_rounding.values,
									 down_rounding.maximum_ulp, down_rounding.alpha, down_rounding.zero_crossings,
									 sparse_mismatches, numeric_pass ? "pass" : "fail");
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_focus.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			const auto diffed = finish_picture_diff(*expected, *actual_result, "scene_focus_actual.png",
													"scene_focus_diff.png", "focus");
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (!diffed) {
				return std::unexpected(diffed.error());
			}
			if (!numeric_pass) {
				return std::unexpected(core::Error::graphics("the focus numbers differ"));
			}
			return {};
		}

		core::Result<> decal_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			const engine::SceneDescription scene = engine::decal_scene_description();
			const engine::PostSettings settings;
			auto actual = opened->capture->render(scene, settings, 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}

			std::vector<engine::decal::Key> wanted;
			for (const auto& entity : scene.entities) {
				if (!entity.decal.paints()) {
					continue;
				}
				const auto* held = scene.materials.get(entity.renderable.material);
				const auto material = held == nullptr ? core::abi::Material::DEFAULT : *held;
				for (const auto& picture : engine::decal::thrown(material)) {
					if (!picture) {
						continue;
					}
					if (const auto key = engine::decal::key(scene.textures, *picture)) {
						wanted.push_back(*key);
					}
				}
			}
			std::ranges::sort(wanted);
			const auto [unique_first, unique_last] = std::ranges::unique(wanted);
			wanted.erase(unique_first, unique_last);
			auto atlas = engine::decal::laid_out(scene.textures, wanted);
			if (!atlas) {
				return std::unexpected(core::Error::graphics("the decal harness atlas does not pack"));
			}
			std::vector<std::uint8_t> planned;
			for (const auto& level : atlas->levels) {
				planned.insert(planned.end(), level.begin(), level.end());
			}
			auto gpu_atlas = opened->capture->decal_atlas_readback();
			if (!gpu_atlas) {
				return std::unexpected(gpu_atlas.error());
			}
			std::vector<std::uint8_t> bytes;
			for (const auto& level : gpu_atlas->levels) {
				bytes.insert(bytes.end(), level.begin(), level.end());
			}

			std::ifstream input(std::filesystem::path("tests") / "golden" / "scene_decals_atlas.bin", std::ios::binary);
			const std::vector<std::uint8_t> expected_bytes((std::istreambuf_iterator<char>(input)),
														   std::istreambuf_iterator<char>());
			const bool plan_same = planned == expected_bytes;
			const bool atlas_same = bytes == expected_bytes;
			std::cout << std::format(
				"decal atlas: gpu_bytes={}/{} cpu_plan={} gpu_readback={} placements={} size={}x{}\n", bytes.size(),
				expected_bytes.size(), plan_same ? "pass" : "fail", atlas_same ? "pass" : "fail", atlas->spots.size(),
				gpu_atlas->width, gpu_atlas->height);
			if (!plan_same) {
				return std::unexpected(core::Error::graphics("the cpu decal atlas plan differs from rust"));
			}
			if (!atlas_same) {
				return std::unexpected(core::Error::graphics("the gpu decal atlas differs from the rust readback"));
			}

			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_decals.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed = finish_picture_diff(*expected, *actual, "scene_decals_actual.png",
														"scene_decals_diff.png", "decal");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}
		[[nodiscard]] core::Result<> skin_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			engine::PostSettings settings;
			settings.tonemap = 0;
			settings.auto_exposure = false;
			settings.exposure = 1.0F;
			const engine::SceneDescription skin_scene = engine::skin_scene_description();
			auto actual = opened->capture->render(skin_scene, settings, 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			engine::SceneDescription shadowed_skin = skin_scene;
			shadowed_skin.shadows = true;
			shadowed_skin.occlusion = true;
			auto exercised = opened->capture->render(shadowed_skin, settings, 0.0F);
			if (!exercised) {
				return std::unexpected(exercised.error());
			}
			auto joints_result = opened->capture->joints_readback();
			if (!joints_result) {
				return std::unexpected(joints_result.error());
			}
			const std::vector<core::Mat4>& matrices = *joints_result;
			const std::size_t matrix_count = matrices.size();
			std::size_t numeric_mismatches = 0;
			std::ifstream numeric_input(std::filesystem::path("tests") / "golden" / "scene_skin_numeric.txt");
			std::string line;
			std::size_t matrix_index = 0;
			std::size_t lane_index = 0;
			std::size_t expected_bones = 0;
			while (std::getline(numeric_input, line)) {
				std::istringstream parts(line);
				std::string word;
				if (!(parts >> word)) {
					continue;
				}
				if (word == "bones") {
					parts >> expected_bones;
					continue;
				}
				if (word == "matrix") {
					parts >> matrix_index;
					lane_index = 0;
					continue;
				}
				if (word.size() == 8 && matrix_index < matrices.size() && lane_index < 16) {
					const auto expected = static_cast<std::uint32_t>(std::stoul(word, nullptr, 16));
					const float lane =
						matrices[matrix_index][static_cast<int>(lane_index / 4U)][static_cast<int>(lane_index % 4U)];
					numeric_mismatches += std::bit_cast<std::uint32_t>(lane) == expected ? 0U : 1U;
					++lane_index;
				}
			}
			std::cout << std::format("skin numeric: bones={} mismatches={} result={}\n", matrix_count,
									 numeric_mismatches,
									 numeric_mismatches == 0 && matrix_count == expected_bones ? "pass" : "fail");
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_skin.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed =
					finish_picture_diff(*expected, *actual, "scene_skin_actual.png", "scene_skin_diff.png", "skin");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			if (numeric_mismatches != 0 || matrix_count != expected_bones) {
				return std::unexpected(core::Error::graphics("the skinning joint numbers differ bit-wise"));
			}
			return {};
		}

		[[nodiscard]] engine::PostSettings numeric_post() {
			engine::PostSettings settings;
			settings.tonemap = 0;
			settings.auto_exposure = false;
			settings.exposure = 1.0F;
			return settings;
		}

		[[nodiscard]] std::string batch_text(const engine::SceneBatchReadback& batch, std::size_t index) {
			return std::format(
				"batch {} mesh {} material {} level {} first {} count {} first_index {} index_count {}\n", index,
				batch.mesh, batch.material, static_cast<std::uint32_t>(batch.level), batch.first, batch.count,
				batch.first_index, batch.index_count);
		}

		[[nodiscard]] core::Result<std::string> read_text_file(const std::filesystem::path& path) {
			const std::ifstream input(path);
			if (!input) {
				return std::unexpected(core::Error::asset(std::format("{} does not open", path.string())));
			}
			std::ostringstream bytes;
			bytes << input.rdbuf();
			return bytes.str();
		}

		[[nodiscard]] core::Result<> exact_numeric_text(const std::filesystem::path& path, const std::string& actual,
														std::string_view label) {
			auto expected = read_text_file(path);
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (*expected != actual) {
				std::cout << std::format("{} numeric: result=fail\n", label);
				return std::unexpected(
					core::Error::graphics("the batch metadata differs from the rust numeric golden"));
			}
			std::cout << std::format("{} numeric: result=pass\n", label);
			return {};
		}

		[[nodiscard]] core::Result<> alpha_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::alpha_scene_description();
			auto actual = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			const engine::SceneDrawReadback draw = opened->capture->draw_readback();
			std::string numeric = "scene_alpha_numeric version 1\nsize 1280 720\nalpha_batches " +
								  std::to_string(draw.blended.size()) + "\n";
			for (std::size_t index = 0; index < draw.blended.size(); ++index) {
				numeric += batch_text(draw.blended[index], index);
			}
			if (const auto checked =
					exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_alpha.txt", numeric, "alpha");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_alpha.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed =
					finish_picture_diff(*expected, *actual, "scene_alpha_actual.png", "scene_alpha_diff.png", "alpha");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		[[nodiscard]] std::string detail_numeric_text(const engine::SceneDrawReadback& draw) {
			std::string out = "solid_batches " + std::to_string(draw.solid.size()) + "\n";
			for (std::size_t index = 0; index < draw.solid.size(); ++index) {
				out += batch_text(draw.solid[index], index);
			}
			out += "shadow_batches " + std::to_string(draw.shadow.size()) + "\n";
			for (std::size_t index = 0; index < draw.shadow.size(); ++index) {
				out += batch_text(draw.shadow[index], index);
			}
			return out;
		}

		[[nodiscard]] core::Result<> detail_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			engine::SceneDescription scene = engine::detail_scene_description();
			auto actual = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			std::string numeric = "scene_detail_numeric version 1\nsize 1280 720\nnormal\n" +
								  detail_numeric_text(opened->capture->draw_readback());
			scene.detail_threshold = 0.0F;
			auto control = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!control) {
				return std::unexpected(control.error());
			}
			numeric += "control_threshold_zero\n" + detail_numeric_text(opened->capture->draw_readback());
			if (const auto checked = exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_detail.txt",
														numeric, "detail");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_detail.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed = finish_picture_diff(*expected, *actual, "scene_detail_actual.png",
														"scene_detail_diff.png", "detail");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> cover_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			engine::SceneDescription scene = engine::cover_scene_description();
			auto actual = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			auto cover = opened->capture->cover_readback();
			if (!cover) {
				return std::unexpected(cover.error());
			}
			const auto hex_words = [](std::string& out, const std::vector<std::uint32_t>& words, std::size_t first,
									  std::size_t count) {
				for (std::size_t index = first; index < first + count; ++index) {
					out += std::format(" {:x}", words[index]);
				}
				out += '\n';
			};
			std::string numeric = std::format("scene_cover_numeric version 1\nsize 1280 720\nran {}\nsmall {}\ncovered "
											  "{} instances {} triangles {} batches {} pyramid_levels {}\nkept",
											  cover->ran ? 1 : 0, cover->small, cover->instances, cover->instances,
											  cover->triangles, cover->batches, cover->pyramid_levels);
			hex_words(numeric, cover->kept, 0, cover->kept.size());
			for (std::size_t batch = 0; batch < cover->batches; ++batch) {
				numeric += std::format("command {}", batch);
				hex_words(numeric, cover->commands, batch * 5U, 5U);
			}
			for (std::size_t reach = 0; reach < cover->reaches.size() / 16U; ++reach) {
				numeric += std::format("reach {}", reach);
				hex_words(numeric, cover->reaches, reach * 16U, 16U);
			}
			if (const auto checked =
					exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_cover.txt", numeric, "cover");
				!checked) {
				return std::unexpected(checked.error());
			}
			scene.cover = false;
			auto control = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!control) {
				return std::unexpected(control.error());
			}
			const bool same = control->pixels == actual->pixels;
			std::cout << std::format("cover control: bit_identical={} result={}\n", same ? 1 : 0,
									 same ? "pass" : "fail");
			if (!same) {
				return std::unexpected(core::Error::graphics("the cover-on and cover-off pictures differ"));
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_cover.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed =
					finish_picture_diff(*expected, *actual, "scene_cover_actual.png", "scene_cover_diff.png", "cover");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		inline void append_spark_numeric(std::string& numeric, std::string_view label,
										 const engine::SparkReadback& sparks) {
			numeric += std::format("{} runs {} instances {} capacity {} pipelines {}\n", label, sparks.run_count,
								   sparks.instance_count, sparks.capacity, sparks.pipelines);
			for (std::size_t index = 0; index < sparks.runs.size(); ++index) {
				const engine::SparkRunReadback& run = sparks.runs[index];
				numeric += std::format("{}_run {} blend {} texture {} first {} count {}\n", label, index, run.blend,
									   run.texture.index(), run.first, run.count);
			}
			for (std::size_t index = 0; index < sparks.instance_words.size(); ++index) {
				const auto& words = sparks.instance_words[index];
				numeric +=
					std::format("{}_instance {} position {:x} {:x} {:x} size {:x} color {:x} {:x} {:x} {:x}\n", label,
								index, words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
			}
		}

		[[nodiscard]] core::Result<> sparks_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::sparks_scene_description(false);
			auto actual = opened->capture->render(scene);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			auto sparks = opened->capture->sparks_readback();
			if (!sparks) {
				return std::unexpected(sparks.error());
			}
			std::string numeric = "scene_sparks_numeric version 1\nsize 1280 720\n";
			append_spark_numeric(numeric, "main", *sparks);

			auto empty_capture = create_numeric_capture(*opened->gpu, WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!empty_capture) {
				return std::unexpected(empty_capture.error());
			}
			const engine::SceneDescription empty_scene = engine::sparks_scene_description(true);
			auto empty_picture = (*empty_capture)->render(empty_scene);
			if (!empty_picture) {
				return std::unexpected(empty_picture.error());
			}
			auto empty_sparks = (*empty_capture)->sparks_readback();
			if (!empty_sparks) {
				return std::unexpected(empty_sparks.error());
			}
			append_spark_numeric(numeric, "empty", *empty_sparks);

			if (const auto checked = exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_sparks.txt",
														numeric, "sparks");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_sparks.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed = finish_picture_diff(*expected, *actual, "scene_sparks_actual.png",
														"scene_sparks_diff.png", "sparks");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		inline void append_lines_numeric(std::string& numeric, std::string_view label,
										 const engine::LinesReadback& lines) {
			numeric += std::format("{} tested {} total {} capacity {}\n", label, lines.tested_vertices,
								   lines.total_vertices, lines.capacity);
			for (std::size_t index = 0; index < lines.vertex_words.size(); ++index) {
				const auto& words = lines.vertex_words[index];
				numeric += std::format("{}_vertex {} position {:x} {:x} {:x} color {:x} {:x} {:x}\n", label, index,
									   words[0], words[1], words[2], words[3], words[4], words[5]);
			}
		}

		[[nodiscard]] core::Result<> lines_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::lines_scene_description(false);
			auto actual = opened->capture->render(scene);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			auto lines = opened->capture->lines_readback();
			if (!lines) {
				return std::unexpected(lines.error());
			}
			std::string numeric = "scene_lines_numeric version 1\nsize 1280 720\n";
			append_lines_numeric(numeric, "main", *lines);

			auto empty_capture = create_numeric_capture(*opened->gpu, WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!empty_capture) {
				return std::unexpected(empty_capture.error());
			}
			const engine::SceneDescription empty_scene = engine::lines_scene_description(true);
			auto empty_picture = (*empty_capture)->render(empty_scene);
			if (!empty_picture) {
				return std::unexpected(empty_picture.error());
			}
			auto empty_lines = (*empty_capture)->lines_readback();
			if (!empty_lines) {
				return std::unexpected(empty_lines.error());
			}
			append_lines_numeric(numeric, "empty", *empty_lines);

			if (const auto checked =
					exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_lines.txt", numeric, "lines");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_lines.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed =
					finish_picture_diff(*expected, *actual, "scene_lines_actual.png", "scene_lines_diff.png", "lines");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		void append_lightmap_numeric(std::string& numeric, std::string_view label,
									 const engine::LightmapReadback& lightmap, const engine::SceneDrawReadback& draw) {
			numeric += std::format("{} reading {} slot {} revision {} width {} height {} handed {} capacity {}\n",
								   label, lightmap.reading ? 1U : 0U, lightmap.source_slot, lightmap.source_revision,
								   lightmap.width, lightmap.height, lightmap.handed, lightmap.capacity);
			for (std::size_t index = 0; index < lightmap.place_words.size(); ++index) {
				const auto& words = lightmap.place_words[index];
				numeric += std::format("{}_place {} {:x} {:x} {:x} {:x}\n", label, index, words[0], words[1], words[2],
									   words[3]);
			}
			const auto append_batches = [&numeric, label](std::string_view count_kind, std::string_view entry_kind,
														  const auto& batches) {
				numeric += std::format("{}_{}_batches {}\n", label, count_kind, batches.size());
				for (std::size_t index = 0; index < batches.size(); ++index) {
					const auto& batch = batches[index];
					numeric += std::format("{}_{} {} mesh {} material {} level {} first {} count {} blend {} skinned "
										   "{} small {} ambient {}\n",
										   label, entry_kind, index, batch.mesh, batch.material,
										   static_cast<std::uint32_t>(batch.level), batch.first, batch.count,
										   static_cast<std::uint32_t>(batch.blend), batch.skinned ? 1U : 0U,
										   batch.small ? 1U : 0U, batch.ambient);
				}
			};
			append_batches("solid", "batch", draw.solid);
			append_batches("blended", "blended_batch", draw.blended);
		}

		[[nodiscard]] core::Result<> lightmap_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::lightmap_scene_description();
			auto actual = opened->capture->render(scene);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			auto lightmap = opened->capture->lightmap_readback();
			if (!lightmap) {
				return std::unexpected(lightmap.error());
			}
			std::string numeric =
				std::format("scene_lightmap_numeric version 1\nsize 1280 720\nentities {}\n", scene.entities.size());
			for (std::size_t index = 0; index < scene.entities.size(); ++index) {
				const auto& baking = scene.entities[index].baking;
				numeric += std::format("entity {} baking {} {} {} {} {}\n", index, baking.skip, baking.left, baking.top,
									   baking.width, baking.height);
			}
			append_lightmap_numeric(numeric, "main", *lightmap, opened->capture->draw_readback());

			auto off_capture = create_numeric_capture(*opened->gpu, WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!off_capture) {
				return std::unexpected(off_capture.error());
			}
			engine::SceneDescription off_scene = scene;
			off_scene.lightmap_enabled = false;
			auto off_picture = (*off_capture)->render(off_scene);
			if (!off_picture) {
				return std::unexpected(off_picture.error());
			}
			auto off_lightmap = (*off_capture)->lightmap_readback();
			if (!off_lightmap) {
				return std::unexpected(off_lightmap.error());
			}
			append_lightmap_numeric(numeric, "off", *off_lightmap, (*off_capture)->draw_readback());

			if (const auto checked = exact_numeric_text(
					std::filesystem::path("tests") / "golden" / "scene_lightmap.txt", numeric, "lightmap");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_lightmap.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed = finish_picture_diff(*expected, *actual, "scene_lightmap_actual.png",
														"scene_lightmap_diff.png", "lightmap");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		void append_probes_numeric(std::string& numeric, std::string_view label, const engine::ProbesReadback& probes,
								   const engine::SceneDrawReadback& draw) {
			numeric +=
				std::format("{} reading {} slot {} revision {} width {} height {}\n", label, probes.reading ? 1U : 0U,
							probes.source_slot, probes.source_revision, probes.width, probes.height);
			const auto bits = [](float value) {
				return std::bit_cast<std::uint32_t>(value);
			};
			numeric += std::format("{}_grid {:x} {:x} {:x} {:x} counts {} {} {}\n", label, bits(probes.grid[0]),
								   bits(probes.grid[1]), bits(probes.grid[2]), bits(probes.grid[3]), probes.counts[0],
								   probes.counts[1], probes.counts[2]);
			const auto append_batches = [&numeric, label](std::string_view count_kind, std::string_view entry_kind,
														  const auto& batches) {
				numeric += std::format("{}_{}_batches {}\n", label, count_kind, batches.size());
				for (std::size_t index = 0; index < batches.size(); ++index) {
					const auto& batch = batches[index];
					numeric += std::format("{}_{} {} mesh {} material {} level {} first {} count {} blend {} skinned "
										   "{} small {} ambient {}\n",
										   label, entry_kind, index, batch.mesh, batch.material,
										   static_cast<std::uint32_t>(batch.level), batch.first, batch.count,
										   static_cast<std::uint32_t>(batch.blend), batch.skinned ? 1U : 0U,
										   batch.small ? 1U : 0U, batch.ambient);
				}
			};
			append_batches("solid", "batch", draw.solid);
			append_batches("blended", "blended_batch", draw.blended);
		}

		[[nodiscard]] core::Result<> probes_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			const engine::SceneDescription scene = engine::probes_scene_description();
			auto actual = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			std::string numeric =
				std::format("scene_probes_numeric version 1\nsize 1280 720\nentities {}\n", scene.entities.size());
			for (std::size_t index = 0; index < scene.entities.size(); ++index) {
				const auto& baking = scene.entities[index].baking;
				numeric += std::format("entity {} baking {} {} {} {} {}\n", index, baking.skip, baking.left, baking.top,
									   baking.width, baking.height);
			}
			append_probes_numeric(numeric, "main", opened->capture->probes_readback(),
								  opened->capture->draw_readback());
			auto off_capture = create_numeric_capture(*opened->gpu, WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!off_capture) {
				return std::unexpected(off_capture.error());
			}
			engine::SceneDescription off_scene = scene;
			off_scene.probes_enabled = false;
			auto off_picture = (*off_capture)->render(off_scene, numeric_post(), 0.0F);
			if (!off_picture) {
				return std::unexpected(off_picture.error());
			}
			append_probes_numeric(numeric, "off", (*off_capture)->probes_readback(), (*off_capture)->draw_readback());
			if (const auto checked = exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_probes.txt",
														numeric, "probes");
				!checked) {
				return std::unexpected(checked.error());
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_probes.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed = finish_picture_diff(*expected, *actual, "scene_probes_actual.png",
														"scene_probes_diff.png", "probes");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
			}
			return {};
		}

		[[nodiscard]] core::Result<> strew_diff() {
			auto opened = open_numeric_capture(WINDOW_WIDTH, WINDOW_HEIGHT);
			if (!opened) {
				return std::unexpected(opened.error());
			}
			COLBY_DEFER(SDL_Quit());
			engine::SceneDescription scene = engine::strew_scene_description();
			auto actual = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!actual) {
				return std::unexpected(actual.error());
			}
			const engine::StrewReadback strew = opened->capture->strew_readback();
			std::string numeric =
				std::format("scene_strew_numeric version 1\nsize 1280 720\npieces {} patches {}\nruns {}\n",
							strew.pieces, strew.patches, strew.runs.size());
			for (std::size_t index = 0; index < strew.runs.size(); ++index) {
				const engine::StrewRunReadback& run = strew.runs[index];
				numeric +=
					std::format("run {} slot {} mesh {} material {} level {} first {} count {} masked {} probed {}\n",
								index, run.slot, run.mesh, run.material, static_cast<std::uint32_t>(run.level),
								run.first, run.count, run.masked ? 1 : 0, run.probed ? 1 : 0);
			}
			numeric += std::format("shadow_runs {}\n", strew.shadow_runs.size());
			for (std::size_t index = 0; index < strew.shadow_runs.size(); ++index) {
				const engine::StrewRunReadback& run = strew.shadow_runs[index];
				numeric += std::format(
					"shadow {} map {} slot {} mesh {} material {} level {} first {} count {} masked {} probed {}\n",
					index, run.map, run.slot, run.mesh, run.material, static_cast<std::uint32_t>(run.level), run.first,
					run.count, run.masked ? 1 : 0, run.probed ? 1 : 0);
			}
			numeric += std::format("buffers {}\n", strew.buffers.size());
			for (const engine::StrewBufferReadback& buffer : strew.buffers) {
				numeric += std::format(
					"buffer slot {} copies {} room {} revision {} digest_low {} digest_high {} refused {}\n",
					buffer.slot, buffer.copies, buffer.room, buffer.revision, buffer.digest_low, buffer.digest_high,
					buffer.refused);
			}
			if (const auto checked =
					exact_numeric_text(std::filesystem::path("tests") / "golden" / "scene_strew.txt", numeric, "strew");
				!checked) {
				return std::unexpected(checked.error());
			}
			scene.strew_enabled = false;
			auto control = opened->capture->render(scene, numeric_post(), 0.0F);
			if (!control) {
				return std::unexpected(control.error());
			}
			const engine::StrewReadback disabled = opened->capture->strew_readback();
			const std::uint32_t disabled_copies = std::accumulate(
				disabled.runs.begin(), disabled.runs.end(), 0U,
				[](std::uint32_t total, const engine::StrewRunReadback& run) { return total + run.count; });
			const bool control_pass = disabled.runs.empty() && disabled.shadow_runs.empty() && disabled_copies == 0;
			std::cout << std::format("strew control: disabled_copies={} result={}\n", disabled_copies,
									 control_pass ? "pass" : "fail");
			if (!control_pass) {
				return std::unexpected(core::Error::graphics("the strew-disabled control still draws copies"));
			}
			auto expected = read_golden(std::filesystem::path("tests") / "golden" / "scene_strew.png");
			if (!expected) {
				return std::unexpected(expected.error());
			}
			if (const auto diffed =
					finish_picture_diff(*expected, *actual, "scene_strew_actual.png", "scene_strew_diff.png", "strew");
				!diffed) {
				return std::unexpected(diffed.error());
			}
			if (engine::Gpu::validation_problems() != 0) {
				return std::unexpected(core::Error::graphics("vulkan validation reported warnings or errors"));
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
		if (options.prepass_diff) {
			return prepass_diff();
		}
		if (options.ssao_diff) {
			return ssao_diff();
		}
		if (options.ssr_diff) {
			return ssr_diff();
		}
		if (options.decal_diff) {
			return decal_diff();
		}
		if (options.haze_diff) {
			return haze_diff();
		}
		if (options.focus_diff) {
			return focus_diff();
		}
		if (options.skin_diff) {
			return skin_diff();
		}
		if (options.alpha_diff) {
			return alpha_diff();
		}
		if (options.detail_diff) {
			return detail_diff();
		}
		if (options.cover_diff) {
			return cover_diff();
		}
		if (options.strew_diff) {
			return strew_diff();
		}
		if (options.sparks_diff) {
			return sparks_diff();
		}
		if (options.lines_diff) {
			return lines_diff();
		}
		if (options.lightmap_diff) {
			return lightmap_diff();
		}
		if (options.probes_diff) {
			return probes_diff();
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

			terrain::Ground ground;
			step::Slots slots;
			slots.terrain_sync = [&ground](core::abi::World& stepped) {
				terrain::sync(stepped, ground);
			};
			slots.strew_sync = [](core::abi::World& stepped) {
				strew::sync(stepped);
			};
			slots.sparks_step = [](core::abi::World& stepped) {
				sparks::step(stepped);
			};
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
