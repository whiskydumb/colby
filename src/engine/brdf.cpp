#include "engine/brdf.hpp"

#include "core/half.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace colby::engine {
	namespace {

		/// where along an axis one texel of the table sits, in `0..1`: the first
		/// is at nought and the last at one.
		[[nodiscard]] double place(std::uint32_t index) {
			return static_cast<double>(index) / static_cast<double>((BRDF_SIDE - 1) > 1 ? (BRDF_SIDE - 1) : 1);
		}

		/// `a * b + c` contracted or not exactly as the hardware does it, which is
		/// what rust's `mul_add` names explicitly. the bake's bits are the answer
		/// either way only if every product here is the same product.
		[[nodiscard]] constexpr double mul_add(double a, double b, double c) {
			return std::fma(a, b, c);
		}

		/// how much of the surface shadows itself, already divided by the four
		/// times `n.l` times `n.v` the specular term would otherwise need.
		///
		/// @param normal_dot_view - how square the eye is to the surface
		/// @param normal_dot_light - how square the sample is to it
		/// @param squared - the roughness to the fourth
		/// @return the shadowing, already divided
		[[nodiscard]] double visibility(double normal_dot_view, double normal_dot_light, double squared) {
			const double view =
				normal_dot_light * std::sqrt(mul_add(normal_dot_view * normal_dot_view, 1.0 - squared, squared));
			const double light =
				normal_dot_view * std::sqrt(mul_add(normal_dot_light * normal_dot_light, 1.0 - squared, squared));

			return 0.5 / std::max(view + light, 1.0e-12);
		}

		/// one microfacet normal out of the distribution, for a pair in `0..1`.
		///
		/// @param first - the pair's first coordinate, which turns it around
		/// @param second - its second, which tilts it away from the normal
		/// @param squared - the roughness to the fourth
		/// @return a unit direction, written into `out`
		void half_vector(double first, double second, double squared, std::array<double, 3>& out) {
			const double phi = 2.0 * std::numbers::pi * first;
			const double spread = (squared - 1.0) * second;
			const double cosine = std::sqrt(std::max((1.0 - second) / std::max(1.0 + spread, 1.0e-12), 0.0));
			const double sine = std::sqrt(std::max(1.0 - (cosine * cosine), 0.0));

			out[0] = std::cos(phi) * sine;
			out[1] = std::sin(phi) * sine;
			out[2] = cosine;
		}

		/// the low-discrepancy pair at one place in a sequence of `count`: the
		/// second coordinate is the index's bits reversed, read as a fraction of
		/// one.
		///
		/// @param index - where in the sequence
		/// @param count - how long it is
		/// @return the pair, both in `0..1`
		[[nodiscard]] std::pair<double, double> hammersley(std::uint32_t index, std::uint32_t count) {
			const double first = static_cast<double>(index) / static_cast<double>(count > 1 ? count : 1);
			std::uint32_t reversed = index;
			reversed = ((reversed & 0x55555555U) << 1U) | ((reversed >> 1U) & 0x55555555U);
			reversed = ((reversed & 0x33333333U) << 2U) | ((reversed >> 2U) & 0x33333333U);
			reversed = ((reversed & 0x0F0F0F0FU) << 4U) | ((reversed >> 4U) & 0x0F0F0F0FU);
			reversed = ((reversed & 0x00FF00FFU) << 8U) | ((reversed >> 8U) & 0x00FF00FFU);
			reversed = std::rotl(reversed, 16);

			return {first, static_cast<double>(reversed) * 2.3283064365386963e-10};
		}

		/// the split-sum integral at one angle and one roughness.
		///
		/// the surface's reflectance is `f0 * scale + f90 * bias`; the fresnel
		/// curve is linear in `f0`, so the part that multiplies it and the part
		/// that does not are gathered separately and the shader picks its own
		/// colors afterwards.
		///
		/// @param normal_dot_view - how square the eye is to the surface, in `0..1`
		/// @param roughness - the surface's own, in `0..1`
		/// @return the part that multiplies `f0` and the part that does not
		[[nodiscard]] std::pair<double, double> integrate(double normal_dot_view, double roughness) {
			const double alpha = roughness * roughness;
			const double squared = alpha * alpha;
			// the eye, in a frame where the normal is +z and the eye lies in the
			// xz plane: one angle is all the geometry there is
			const std::array<double, 3> view{
				std::sqrt(std::max(mul_add(normal_dot_view, -normal_dot_view, 1.0), 0.0)),
				0.0,
				normal_dot_view,
			};
			double scale = 0.0;
			double bias = 0.0;

			for (std::uint32_t index = 0; index < BRDF_SAMPLES; ++index) {
				const auto [first, second] = hammersley(index, BRDF_SAMPLES);
				std::array<double, 3> facet{};
				half_vector(first, second, squared, facet);
				const double along = mul_add(view[0], facet[0], view[2] * facet[2]);
				const std::array<double, 3> light{
					mul_add(2.0, along * facet[0], -view[0]),
					2.0 * along * facet[1],
					mul_add(2.0, along * facet[2], -view[2]),
				};
				const double normal_dot_light = light[2];

				if (normal_dot_light <= 0.0) {
					continue;
				}

				const double normal_dot_half = std::max(facet[2], 1.0e-9);
				const double view_dot_half = std::max(along, 0.0);
				// the four is the one the shadowing term has already divided out
				const double weight = 4.0 * visibility(normal_dot_view, normal_dot_light, squared) * normal_dot_light *
									  view_dot_half / normal_dot_half;
				const double powered = 1.0 - view_dot_half;
				// rust's `powi(5)` is exponentiation by squaring - `x * ((x*x)*(x*x))`
				// - and the association is the rounding, so it is written out.
				const double squared_term = powered * powered;
				const double curve = powered * (squared_term * squared_term);

				scale = mul_add(1.0 - curve, weight, scale);
				bias = mul_add(curve, weight, bias);
			}

			const auto count = static_cast<double>(BRDF_SAMPLES > 1 ? BRDF_SAMPLES : 1);

			return {std::max(scale / count, 0.0), std::max(bias / count, 0.0)};
		}

		/// the bake itself, which happens once. @ref `brdf_table`.
		[[nodiscard]] std::vector<std::uint8_t> baked() {
			std::vector<std::uint8_t> out;
			out.reserve(static_cast<std::size_t>(BRDF_SIDE) * BRDF_SIDE * 4);

			for (std::uint32_t down = 0; down < BRDF_SIDE; ++down) {
				const double roughness = place(down);

				for (std::uint32_t across = 0; across < BRDF_SIDE; ++across) {
					const auto [scale, bias] = integrate(place(across), roughness);
					const std::uint16_t scale_bits = core::half(static_cast<float>(scale));
					const std::uint16_t bias_bits = core::half(static_cast<float>(bias));

					out.push_back(static_cast<std::uint8_t>(scale_bits & 0xFFU));
					out.push_back(static_cast<std::uint8_t>(scale_bits >> 8U));
					out.push_back(static_cast<std::uint8_t>(bias_bits & 0xFFU));
					out.push_back(static_cast<std::uint8_t>(bias_bits >> 8U));
				}
			}

			return out;
		}

	} // namespace

	const std::vector<std::uint8_t>& brdf_table() {
		static const std::vector<std::uint8_t> table = baked();

		return table;
	}

} // namespace colby::engine
