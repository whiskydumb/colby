#pragma once

// a shape of ground, as a description an entity carries.
//
// build() is deliberately absent in this task: it returns mesh data, and mesh
// data is a later mesh-port type. height_at and normal_at are the terrain's
// semantic core and are exact.

#include "core/abi/field.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <optional>

namespace colby::core::abi {

	inline constexpr std::uint32_t MIN_SIDE = 2;
	inline constexpr std::uint32_t MAX_SIDE = 513;
	inline constexpr std::uint32_t SIDE = 129;
	inline constexpr float SIZE = 128.0F;
	inline constexpr float HEIGHT = 8.0F;
	inline constexpr float FREQUENCY = 3.0F;
	inline constexpr std::uint32_t OCTAVES = 4;
	inline constexpr std::uint32_t MAX_OCTAVES = 8;
	inline constexpr float ROUGHNESS = 0.5F;
	inline constexpr float TILING = 8.0F;

	namespace detail {

		inline constexpr std::uint64_t TERRAIN_MIX = 0x9E3779B97F4A7C15ULL;
		inline constexpr std::uint64_t TERRAIN_MIX_Z = 0x9E3779B97F4A7C15ULL; // rotated below at use
		inline constexpr std::uint32_t SAMPLE_BITS = 24;
		inline constexpr float SAMPLE_SPAN = 16777216.0F;

		[[nodiscard]] inline std::uint64_t terrain_whole(float value) {
			const float clamped = std::clamp(value, -1.0e9F, 1.0e9F);
			return std::bit_cast<std::uint64_t>(static_cast<std::int64_t>(clamped));
		}

		[[nodiscard]] inline float terrain_lerp(float from, float to, float share) {
			return std::fma(to - from, share, from);
		}

		[[nodiscard]] inline float terrain_sampled(std::uint64_t sample) {
			const auto high = static_cast<std::uint8_t>((sample >> 16U) & 0xFFU);
			const auto low = static_cast<std::uint16_t>(sample & 0xFFFFU);
			return static_cast<float>(high) * 65536.0F + static_cast<float>(low);
		}

		[[nodiscard]] inline std::uint64_t rotated_mix_z() {
			constexpr std::uint64_t value = TERRAIN_MIX;
			return (value << 31U) | (value >> 33U);
		}

		[[nodiscard]] inline float lattice(float x, float z, std::uint32_t seed, std::uint32_t octave) {
			const std::uint64_t mix_z = rotated_mix_z();
			std::uint64_t hash = terrain_whole(x) * TERRAIN_MIX + terrain_whole(z) * mix_z +
								 static_cast<std::uint64_t>(seed) * TERRAIN_MIX +
								 static_cast<std::uint64_t>(octave) * mix_z;
			hash ^= hash >> 33U;
			hash *= TERRAIN_MIX;
			hash ^= hash >> 29U;
			hash *= mix_z;
			hash ^= hash >> 32U;

			const std::uint64_t sample = hash >> (64U - SAMPLE_BITS);
			return std::fma(terrain_sampled(sample) / SAMPLE_SPAN, 2.0F, -1.0F);
		}

		[[nodiscard]] inline float terrain_noise(Vec2 at, std::uint32_t seed, std::uint32_t octave) {
			const Vec2 cell(std::floor(at.x), std::floor(at.y));
			const Vec2 inside = at - cell;
			const Vec2 smooth = inside * inside * (Vec2(3.0F) - 2.0F * inside);
			const float low = terrain_lerp(lattice(cell.x, cell.y, seed, octave),
										   lattice(cell.x + 1.0F, cell.y, seed, octave), smooth.x);
			const float high = terrain_lerp(lattice(cell.x, cell.y + 1.0F, seed, octave),
											lattice(cell.x + 1.0F, cell.y + 1.0F, seed, octave), smooth.x);
			return terrain_lerp(low, high, smooth.y);
		}

	} // namespace detail

	/// what shape of ground an entity carries.
	enum class TerrainKind : std::uint32_t {
		None = 0,
		Noise = 1,
	};

	inline constexpr std::array TERRAIN_KIND_WORDS{std::string_view("none"), std::string_view("noise")};

	[[nodiscard]] constexpr Words terrain_kind_words() {
		return Words{TERRAIN_KIND_WORDS.data(), TERRAIN_KIND_WORDS.size()};
	}

	[[nodiscard]] constexpr std::optional<TerrainKind> terrain_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return TerrainKind::None;
		case 1:
			return TerrainKind::Noise;
		default:
			return std::nullopt;
		}
	}

	[[nodiscard]] constexpr std::uint32_t terrain_kind_index(TerrainKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	[[nodiscard]] constexpr bool terrain_kind_is_ground(TerrainKind kind) {
		return kind == TerrainKind::Noise;
	}

	/// the ground an entity is.
	struct Terrain {
		TerrainKind kind = TerrainKind::None;
		float size = SIZE;
		float height = HEIGHT;
		std::uint32_t side = SIDE;
		std::uint32_t seed = 0;
		float frequency = FREQUENCY;
		std::uint32_t octaves = OCTAVES;
		float roughness = ROUGHNESS;
		float tiling = TILING;
		bool solid = true;

		static const Terrain NONE;

		[[nodiscard]] static constexpr Terrain hills() {
			Terrain held = NONE;
			held.kind = TerrainKind::Noise;
			return held;
		}

		[[nodiscard]] static constexpr Terrain of(std::uint32_t seed) {
			Terrain held = hills();
			held.seed = seed;
			return held;
		}

		[[nodiscard]] constexpr bool is_ground() const {
			return terrain_kind_is_ground(kind);
		}

		[[nodiscard]] constexpr std::uint32_t vertices_across() const {
			return std::clamp(side, MIN_SIDE, MAX_SIDE);
		}

		[[nodiscard]] constexpr std::uint32_t cells_across() const {
			return vertices_across() - 1U;
		}

		[[nodiscard]] constexpr std::uint64_t triangles() const {
			const auto cells = static_cast<std::uint64_t>(cells_across());
			return cells * cells * 2U;
		}

		/// how high the ground stands at a point of it, in entity space.
		[[nodiscard]] float height_at(Vec2 at) const {
			if (!is_ground()) {
				return 0.0F;
			}

			const float span = std::abs(size) > FLT_EPSILON ? size : SIZE;
			const Vec2 share = at / span;
			const std::uint32_t count = std::clamp(octaves, 1U, MAX_OCTAVES);
			float frequency = std::max(this->frequency, 0.0F);
			float amplitude = 1.0F;
			float total = 0.0F;
			float loudest = 0.0F;

			for (std::uint32_t octave = 0; octave < count; ++octave) {
				total = std::fma(amplitude, detail::terrain_noise(share * frequency, seed, octave), total);
				loudest += amplitude;
				frequency *= 2.0F;
				amplitude *= std::clamp(roughness, 0.0F, 1.0F);
			}

			if (loudest <= FLT_EPSILON) {
				return 0.0F;
			}
			return total / loudest * height * 0.5F;
		}

		/// which way the surface faces at a point of it, in entity space.
		[[nodiscard]] Vec3 normal_at(Vec2 at, float step) const {
			const float width = std::abs(step) > FLT_EPSILON ? std::abs(step) : 1.0F;
			const float along_x = height_at(at + Vec2(width, 0.0F)) - height_at(at - Vec2(width, 0.0F));
			const float along_z = height_at(at + Vec2(0.0F, width)) - height_at(at - Vec2(0.0F, width));
			const Vec3 normal(-along_x, 2.0F * width, -along_z);
			const float length = glm::length(normal);
			return length > 0.0F ? normal / length : Vec3(0.0F, 1.0F, 0.0F);
		}

		[[nodiscard]] bool operator==(const Terrain&) const = default;
	};

	inline const Terrain Terrain::NONE{};

	namespace detail {

		[[nodiscard]] inline Field<Terrain> terrain_side_field() {
			return Field<Terrain>{
				"side",
				"how many vertices there are on each side",
				Kind::Int(),
				[](const Terrain& terrain) -> Value { return Value::Int(static_cast<std::int64_t>(terrain.side)); },
				[](Terrain& terrain, Value value) -> bool {
					const auto* held = std::get_if<std::int64_t>(&value.storage());
					if (held == nullptr || *held < 0 || *held > UINT32_MAX) {
						return false;
					}
					terrain.side = std::clamp(static_cast<std::uint32_t>(*held), MIN_SIDE, MAX_SIDE);
					return true;
				},
			};
		}

		[[nodiscard]] inline Field<Terrain> terrain_seed_field() {
			return Field<Terrain>{
				"seed",
				"what the noise is seeded with",
				Kind::Int(),
				[](const Terrain& terrain) -> Value { return Value::Int(static_cast<std::int64_t>(terrain.seed)); },
				[](Terrain& terrain, Value value) -> bool {
					const auto* held = std::get_if<std::int64_t>(&value.storage());
					if (held == nullptr || *held < 0 || *held > UINT32_MAX) {
						return false;
					}
					terrain.seed = static_cast<std::uint32_t>(*held);
					return true;
				},
			};
		}

		[[nodiscard]] inline Field<Terrain> terrain_octaves_field() {
			return Field<Terrain>{
				"octaves",
				"how many octaves of noise are summed",
				Kind::Int(),
				[](const Terrain& terrain) -> Value { return Value::Int(static_cast<std::int64_t>(terrain.octaves)); },
				[](Terrain& terrain, Value value) -> bool {
					const auto* held = std::get_if<std::int64_t>(&value.storage());
					if (held == nullptr || *held < 0 || *held > UINT32_MAX) {
						return false;
					}
					terrain.octaves = std::clamp(static_cast<std::uint32_t>(*held), 1U, MAX_OCTAVES);
					return true;
				},
			};
		}

	} // namespace detail

	inline const Field<Terrain> TERRAIN_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Terrain, kind, terrain_kind_words(), terrain_kind_at, terrain_kind_index, "kind",
							 "what shape of ground this is, or none"),
		COLBY_ABI_FIELD(Terrain, size, Kind::Float(), "size", "how wide the ground is on a side, in world units"),
		COLBY_ABI_FIELD(Terrain, height, Kind::Float(), "height", "how far it rises and falls from end to end"),
		detail::terrain_side_field(),
		detail::terrain_seed_field(),
		COLBY_ABI_FIELD(Terrain, frequency, Kind::Float(), "frequency", "how many hills fit across it"),
		detail::terrain_octaves_field(),
		COLBY_ABI_FIELD(Terrain, roughness, Kind::Float(), "roughness", "how loud each octave is against the last"),
		COLBY_ABI_FIELD(Terrain, tiling, Kind::Float(), "tiling", "how many units of ground one texture repeat covers"),
		COLBY_ABI_FIELD(Terrain, solid, Kind::Bool(), "solid", "whether anything can stand on it"),
	};

} // namespace colby::core::abi
