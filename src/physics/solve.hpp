#pragma once

// sequential impulses: gravity in, contacts resolved, transforms out.

#include "core/abi/joint.hpp"
#include "core/abi/physics.hpp"
#include "core/math.hpp"
#include "physics/contact.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace colby::physics::solve {

	using core::Mat3;
	using core::Quat;
	using core::Vec3;
	using core::abi::Bodies;
	using core::abi::Body;
	using core::abi::BodyId;
	using core::abi::Joint;
	using core::abi::Joints;

	/// how many times the velocities are corrected each step, unless the console says otherwise.
	inline constexpr std::size_t VELOCITY_PASSES = 10;

	/// the most the console will ask for.
	inline constexpr std::size_t MAX_PASSES = 64;

	namespace detail {
		inline constexpr std::size_t POSITION_PASSES = 5;
		inline constexpr float SLOP = 0.005F;
		inline constexpr float RECOVERY = 0.25F;
		inline constexpr float BOUNCE_FLOOR = 1.0F;
		inline constexpr float LINEAR_DAMPING = 0.06F;
		inline constexpr float ANGULAR_DAMPING = 0.12F;
		inline constexpr float SLEEP_SPEED = 0.06F;
		inline constexpr float SLEEP_SPIN = 0.2F;
		inline constexpr float SLEEP_AFTER = 0.45F;
		inline constexpr float EPSILON = 1.0e-8F;
		inline constexpr float MEND = 0.2F;
		inline constexpr float JOINT_SLOP = 1.0e-3F;
		inline constexpr std::size_t REMEMBERED = 4;
	} // namespace detail

	/// what a joint's spring works out to, for one step at one rate.
	struct Spring {
		/// what fraction of the error is asked back as a velocity each step.
		float bias = detail::MEND;

		/// what fraction of the impulse a rigid joint would want this one takes.
		float push = 1.0F;

		/// the constraint this table solved before springs existed.
		[[nodiscard]] static constexpr Spring rigid() {
			return {};
		}

		/// what a joint's numbers work out to at this step length.
		[[nodiscard]] static Spring of(const Joint& joint, float dt);

		/// how much of what has already been spent is handed back each pass.
		[[nodiscard]] constexpr float relax() const {
			return 1.0F - push;
		}

		[[nodiscard]] bool operator==(const Spring&) const = default;
	};

	/// what one joint has spent so far this step.
	struct Spent {
		Vec3 linear = Vec3(0.0F);
		Vec3 angular = Vec3(0.0F);
	};

	/// holds a running total to a ceiling and says what may still be applied.
	[[nodiscard]] Vec3 hold(Vec3& total, const Vec3& wanted, float ceiling);

	/// whether a body can disturb something asleep.
	[[nodiscard]] bool disturbs(const Body& body);

	/// the matrix that turns a vector into its cross product with `arm`.
	[[nodiscard]] Mat3 skew(const Vec3& arm);

	/// two unit directions across a normal.
	[[nodiscard]] std::array<Vec3, 2> across(const Vec3& normal);

	/// one contact point, with everything the passes need already worked out.
	struct Row {
		std::uint32_t feature = 0;
		std::size_t manifold = 0;
		std::size_t first = 0;
		std::size_t second = 0;
		Vec3 normal = Vec3(0.0F);
		std::array<Vec3, 2> tangents{};
		Vec3 from_first = Vec3(0.0F);
		Vec3 from_second = Vec3(0.0F);
		float normal_mass = 0.0F;
		std::array<float, 2> tangent_mass{};
		float bounce = 0.0F;
		float recovery = 0.0F;
		float normal_impulse = 0.0F;
		std::array<float, 2> tangent_impulse{};
		float push_impulse = 0.0F;
		float friction = 0.0F;
	};

	/// what one contact point pushed with, kept for the next step.
	struct Remembered {
		std::uint32_t id = 0;
		float normal_impulse = 0.0F;
		std::array<float, 2> tangent_impulse{};
		bool real = false;
	};

	namespace detail {
		struct CacheKey {
			BodyId first;
			BodyId second;
			std::uint32_t shard = 0;

			[[nodiscard]] bool operator==(const CacheKey&) const = default;
		};

		struct CacheKeyHash {
			[[nodiscard]] std::size_t operator()(const CacheKey& key) const;
		};
	} // namespace detail

	/// every body's state while the passes run, indexed by body slot.
	class Solver {
	public:
		Solver() = default;

		/// drops what this solver knows that outlives a step.
		void forget();

		/// advances every dynamic body by one step.
		void run(Bodies& bodies, const Joints& joints, const std::vector<contact::Manifold>& manifolds,
				 const Vec3& gravity, float dt, std::size_t passes);

	private:
		std::vector<float> inverse_mass_;
		std::vector<Mat3> inverse_inertia_;
		std::vector<Vec3> center_;
		std::vector<Vec3> velocity_;
		std::vector<Vec3> angular_;
		std::vector<Quat> rotation_;
		std::vector<Vec3> pseudo_;
		std::vector<float> resting_;
		std::vector<bool> touching_;
		std::vector<std::size_t> parent_;
		std::vector<Row> rows_;
		std::vector<std::pair<std::size_t, std::size_t>> groups_;
		std::unordered_map<detail::CacheKey, std::array<Remembered, detail::REMEMBERED>, detail::CacheKeyHash> cache_;
		std::vector<Spent> spent_;

		void rest(const Bodies& bodies, const std::vector<contact::Manifold>& manifolds, float dt);
		void island(Bodies& bodies, const std::vector<contact::Manifold>& manifolds);
		[[nodiscard]] bool awake(std::size_t slot) const;
		std::size_t root(std::size_t slot);
		void join(std::size_t first, std::size_t second);
		void warm();
		void remember(const std::vector<contact::Manifold>& manifolds);
		void rouse(Bodies& bodies, const Joints& joints);
		void joint(std::size_t slot, const Joint& joint, float dt);
		void rope(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots,
				  std::pair<Vec3, Vec3> anchors, float dt, const Spring& spring);
		void pinned(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots,
					std::pair<Vec3, Vec3> anchors, float dt, const Spring& spring);
		void aligned(std::size_t slot, const Joint& joint, std::pair<std::size_t, std::size_t> slots, float dt,
					 const Spring& spring);
		[[nodiscard]] std::pair<Vec3, Vec3> arms(std::pair<std::size_t, std::size_t> slots,
												 std::pair<Vec3, Vec3> anchors) const;
		void revive(Bodies& bodies, BodyId id);
		void load(const Bodies& bodies);
		void wake(Bodies& bodies, const std::vector<contact::Manifold>& manifolds);
		void accelerate(const Bodies& bodies, const Vec3& gravity, float dt);
		void rows(const Bodies& bodies, const std::vector<contact::Manifold>& manifolds, float dt);
		void append(std::size_t index, const contact::Manifold& manifold, std::pair<std::size_t, std::size_t> slots,
					float dt);
		[[nodiscard]] Row row(std::size_t manifold_index, const contact::Manifold& manifold,
							  std::pair<std::size_t, std::size_t> slots, const contact::Contact& point, float dt) const;
		[[nodiscard]] Vec3 relative(std::size_t first, std::size_t second, const Vec3& from_first,
									const Vec3& from_second) const;
		[[nodiscard]] Vec3 relative_pseudo(std::size_t first, std::size_t second) const;
		[[nodiscard]] float effective(std::size_t first, std::size_t second, const Vec3& from_first,
									  const Vec3& from_second, const Vec3& direction) const;
		void push();
		void together(std::size_t start, std::size_t end);
		void rub(std::size_t index);
		void separate();
		void apply(std::size_t first, std::size_t second, const Vec3& from_first, const Vec3& from_second,
				   const Vec3& impulse);
		void integrate(Bodies& bodies, float dt) const;
	};

	/// copies last step's impulses onto the row for the same contact point.
	void seed(Row& row, const std::array<Remembered, detail::REMEMBERED>& previous);

} // namespace colby::physics::solve
