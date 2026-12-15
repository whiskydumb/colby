#pragma once

// what an entity throws off, when it throws particles.
//
// the emitter record, one particle and the flat live pool are plain host state:
// repeatable, bounded and never saved.

#include "core/abi/field.hpp"

#include <array>
#include <cstdint>
#include <numbers>
#include <optional>

namespace colby::core::abi {

	/// how many particles the whole world may have alive at once.
	inline constexpr std::size_t MAX_SPARKS = 4096;

	/// what shape an emitter throws particles into.
	enum class EmitterKind : std::uint32_t {
		None = 0,
		Point = 1,
		Cone = 2,
	};

	inline constexpr std::array EMITTER_KIND_WORDS{std::string_view("none"), std::string_view("point"),
												   std::string_view("cone")};

	[[nodiscard]] constexpr Words emitter_kind_words() {
		return Words{EMITTER_KIND_WORDS.data(), EMITTER_KIND_WORDS.size()};
	}

	[[nodiscard]] constexpr std::optional<EmitterKind> emitter_kind_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return EmitterKind::None;
		case 1:
			return EmitterKind::Point;
		case 2:
			return EmitterKind::Cone;
		default:
			return std::nullopt;
		}
	}

	[[nodiscard]] constexpr std::uint32_t emitter_kind_index(EmitterKind kind) {
		return static_cast<std::uint32_t>(kind);
	}

	[[nodiscard]] constexpr bool emitter_kind_throws(EmitterKind kind) {
		return kind != EmitterKind::None;
	}

	/// how a particle's color reaches the picture.
	enum class SparkBlend : std::uint32_t {
		/// added to what is behind it, which makes order irrelevant.
		Additive = 0,

		/// alpha says how much of what is behind it still shows.
		Alpha = 1,
	};

	inline constexpr std::array SPARK_BLEND_WORDS{std::string_view("additive"), std::string_view("alpha")};

	[[nodiscard]] constexpr Words spark_blend_words() {
		return Words{SPARK_BLEND_WORDS.data(), SPARK_BLEND_WORDS.size()};
	}

	[[nodiscard]] constexpr std::optional<SparkBlend> spark_blend_at(std::uint32_t index) {
		switch (index) {
		case 0:
			return SparkBlend::Additive;
		case 1:
			return SparkBlend::Alpha;
		default:
			return std::nullopt;
		}
	}

	[[nodiscard]] constexpr std::uint32_t spark_blend_index(SparkBlend blend) {
		return static_cast<std::uint32_t>(blend);
	}

	/// one entity's emitter: what it throws, how fast, and what becomes of it.
	struct Emitter {
		EmitterKind kind = EmitterKind::None;
		SparkBlend blend = SparkBlend::Additive;
		TextureId texture = TextureId::NONE;
		float rate = 32.0F;
		std::uint32_t cap = 256;
		float life = 1.5F;
		float life_spread = 0.3F;
		float speed = 2.0F;
		float speed_spread = 0.4F;
		float spread = std::numbers::pi_v<float> / 4.0F;
		float size = 0.2F;
		float size_end = 0.6F;
		Vec3 color = Vec3(1.0F);
		Vec3 color_end = Vec3(1.0F);
		float opacity = 1.0F;
		float gravity = 0.0F;
		float drag = 0.5F;

		/// no emitter at all, carrying the numbers a useful one starts with.
		static const Emitter NONE;

		/// a point throwing in every direction.
		[[nodiscard]] static constexpr Emitter point(float rate, float life) {
			Emitter held = NONE;
			held.kind = EmitterKind::Point;
			held.rate = rate;
			held.life = life;
			return held;
		}

		/// a cone down the entity's own -z.
		[[nodiscard]] static constexpr Emitter cone(float rate, float life, float spread) {
			Emitter held = NONE;
			held.kind = EmitterKind::Cone;
			held.rate = rate;
			held.life = life;
			held.spread = spread;
			return held;
		}

		/// whether this throws anything at all.
		[[nodiscard]] bool throws() const {
			return emitter_kind_throws(kind) && rate > 0.0F && life > 0.0F && cap > 0;
		}

		/// how many particles this would like to have thrown by now.
		[[nodiscard]] float owed(float dt) const {
			return rate * dt;
		}

		[[nodiscard]] bool operator==(const Emitter&) const = default;
	};

	inline const Emitter Emitter::NONE{};

	namespace detail {

		[[nodiscard]] inline Field<Emitter> emitter_cap_field() {
			return Field<Emitter>{
				"cap",
				"the most it may have alive at once",
				Kind::Int(),
				[](const Emitter& emitter) -> Value { return Value::Int(static_cast<std::int64_t>(emitter.cap)); },
				[](Emitter& emitter, Value value) -> bool {
					const auto* held = std::get_if<std::int64_t>(&value.storage());
					if (held == nullptr || *held < 0 || *held > UINT32_MAX) {
						return false;
					}
					emitter.cap = std::min(static_cast<std::uint32_t>(*held), static_cast<std::uint32_t>(MAX_SPARKS));
					return true;
				},
			};
		}

	} // namespace detail

	/// an emitter's fields, for an inspector, a reader and a writer.
	inline const Field<Emitter> EMITTER_FIELDS[]{
		COLBY_ABI_WORD_FIELD(Emitter, kind, emitter_kind_words(), emitter_kind_at, emitter_kind_index, "kind",
							 "what shape it throws into, or none"),
		COLBY_ABI_WORD_FIELD(Emitter, blend, spark_blend_words(), spark_blend_at, spark_blend_index, "blend",
							 "whether the cloud lightens what is behind it or covers it"),
		COLBY_ABI_FIELD(Emitter, texture, Kind::Texture(), "texture",
						"the picture one particle is drawn with, or none"),
		COLBY_ABI_FIELD(Emitter, rate, Kind::Float(), "rate", "how many particles a second it throws"),
		detail::emitter_cap_field(),
		COLBY_ABI_FIELD(Emitter, life, Kind::Float(), "life", "how long a particle lives, in seconds"),
		COLBY_ABI_FIELD(Emitter, life_spread, Kind::Float(), "life_spread",
						"how much of that is thrown away at random"),
		COLBY_ABI_FIELD(Emitter, speed, Kind::Float(), "speed", "how fast a particle leaves, in units a second"),
		COLBY_ABI_FIELD(Emitter, speed_spread, Kind::Float(), "speed_spread",
						"how much of that is thrown away at random"),
		COLBY_ABI_FIELD(Emitter, spread, Kind::Float(), "spread", "the half-angle of a cone's mouth, in radians"),
		COLBY_ABI_FIELD(Emitter, size, Kind::Float(), "size", "how wide a particle is when it is thrown"),
		COLBY_ABI_FIELD(Emitter, size_end, Kind::Float(), "size_end", "how wide it is when it dies"),
		COLBY_ABI_FIELD(Emitter, color, Kind::Color(), "color", "the color it is thrown with"),
		COLBY_ABI_FIELD(Emitter, color_end, Kind::Color(), "color_end", "the color it dies with"),
		COLBY_ABI_FIELD(Emitter, opacity, Kind::Float(), "opacity", "how opaque a particle is at its brightest"),
		COLBY_ABI_FIELD(Emitter, gravity, Kind::Float(), "gravity", "how much of the world's gravity a particle feels"),
		COLBY_ABI_FIELD(Emitter, drag, Kind::Float(), "drag", "how much of its speed it loses a second, as a share"),
	};

	/// one live particle.
	struct Spark {
		Vec3 position = Vec3(0.0F);
		Vec3 velocity = Vec3(0.0F);
		float age = 0.0F;
		float life = 0.0F;
		EntityId owner;

		/// how far through its life it is, clamped to nought through one.
		[[nodiscard]] float through() const {
			return life > 0.0F ? colby::core::detail::rust_clamp(age / life, 0.0F, 1.0F) : 1.0F;
		}

		/// whether it is still alive.
		[[nodiscard]] bool alive() const {
			return age < life;
		}

		/// how opaque it is right now, before the emitter's own opacity.
		[[nodiscard]] float fade() const {
			constexpr float IN = 0.1F;
			constexpr float OUT = 0.667F;
			const float share = through();
			if (share < IN) {
				return share / IN;
			}
			if (share > OUT) {
				return (1.0F - share) / (1.0F - OUT);
			}
			return 1.0F;
		}

		[[nodiscard]] bool operator==(const Spark&) const = default;
	};

	/// every particle alive in the world, and what each emitter is owed.
	class Sparks {
	public:
		/// how many particles are alive.
		[[nodiscard]] std::size_t size() const {
			return live_.size();
		}

		/// whether none are.
		[[nodiscard]] bool is_empty() const {
			return live_.empty();
		}

		/// every live particle, in pool order.
		[[nodiscard]] const std::vector<Spark>& live() const {
			return live_;
		}

		/// every live particle, to be moved by the host.
		[[nodiscard]] std::vector<Spark>& live_mut() {
			return live_;
		}

		/// how much of a particle an entity slot has been owed.
		[[nodiscard]] float owed(std::size_t slot) const {
			return slot < owed_.size() ? owed_[slot] : 0.0F;
		}

		/// records what an entity slot is owed after this step's spawning.
		void set_owed(std::size_t slot, float owed) {
			if (slot >= owed_.size()) {
				owed_.resize(slot + 1U, 0.0F);
			}
			owed_[slot] = owed;
		}

		/// puts a particle in the pool if the world's ceiling has room for it.
		bool push(const Spark& spark) {
			if (live_.size() >= MAX_SPARKS) {
				refused = refused == UINT64_MAX ? UINT64_MAX : refused + 1U;
				return false;
			}
			live_.push_back(spark);
			return true;
		}

		/// how many of the pool belong to one entity.
		[[nodiscard]] std::size_t count(EntityId owner) const {
			return static_cast<std::size_t>(
				std::ranges::count_if(live_, [owner](const Spark& spark) { return spark.owner == owner; }));
		}

		/// drops every dead or orphaned particle, preserving pool order.
		template <class Alive>
		void sweep(Alive&& alive) {
			std::erase_if(live_, [&](const Spark& spark) { return !spark.alive() || !alive(spark.owner); });
		}

		/// drops every particle an entity threw.
		void forget(EntityId owner) {
			std::erase_if(live_, [owner](const Spark& spark) { return spark.owner == owner; });
		}

		/// empties the pool, the remainders and the refusal counter.
		void clear() {
			live_.clear();
			owed_.clear();
			refused = 0;
		}

		/// how many particles the pool refused since the world started.
		std::uint64_t refused = 0;

	private:
		std::vector<Spark> live_;
		std::vector<float> owed_;
	};

} // namespace colby::core::abi
