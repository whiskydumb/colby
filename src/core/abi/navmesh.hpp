#pragma once

// where a thing that walks may stand, and how it gets from here to there.
//
// a grid of standable cells rather than a mesh of convex polygons. the bake
// reads the collision world rather than the drawn one, keeps one surface in
// each column, erodes the walkable set by the agent radius, and pulls paths
// straight only across links the bake really made.

#include "core/abi/character.hpp"
#include "core/abi/mesh.hpp"
#include "core/abi/physics.hpp"
#include "core/api.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

namespace colby::core::abi {

	namespace navmesh {

		/// how wide one cell is unless somebody says otherwise, in world units.
		inline constexpr float CELL = 0.5F;

		/// the smallest cell a bake will use.
		inline constexpr float MIN_CELL = 0.05F;

		/// how far from a wall a walkable cell must be, in world units.
		inline constexpr float RADIUS = 0.4F;

		/// the most cells a navmesh may have.
		inline constexpr std::size_t MAX_CELLS = 262144;

		/// the most cells on any one axis.
		inline constexpr std::uint32_t MAX_AXIS = 1024;

		/// how far above the highest static body a bake's rays start.
		inline constexpr float SKY = 1.0F;

		namespace detail {

			inline constexpr std::uint16_t ORTHOGONAL = 3;
			inline constexpr std::uint16_t DIAGONAL = 4;
			inline constexpr float WHOLE = 3.0F;
			inline constexpr std::size_t REACH = 128;
			inline constexpr float CORNER_COST = 1.4142135623730951F;
			static_assert(std::bit_cast<std::uint32_t>(CORNER_COST) == 0x3fb504f3U);
			inline constexpr std::uint16_t FAR = std::numeric_limits<std::uint16_t>::max() - DIAGONAL;

			inline constexpr std::array<std::pair<std::int32_t, std::int32_t>, 8> NEIGHBORS{
				std::pair{-1, -1}, std::pair{0, -1}, std::pair{1, -1}, std::pair{-1, 0},
				std::pair{1, 0},   std::pair{-1, 1}, std::pair{0, 1},  std::pair{1, 1},
			};

			inline constexpr std::array<std::size_t, 4> ORTHOGONALS{1, 3, 4, 6};

			using CornerPair = std::optional<std::pair<std::size_t, std::size_t>>;
			inline constexpr std::array<CornerPair, 8> CORNERS{
				CornerPair{std::pair<std::size_t, std::size_t>{1, 3}},
				std::nullopt,
				CornerPair{std::pair<std::size_t, std::size_t>{1, 4}},
				std::nullopt,
				std::nullopt,
				CornerPair{std::pair<std::size_t, std::size_t>{6, 3}},
				std::nullopt,
				CornerPair{std::pair<std::size_t, std::size_t>{6, 4}},
			};

			/// rust f32::total_cmp's ordering key: ieee bits with every non-sign
			/// bit inverted for negative values, then a signed integer comparison.
			[[nodiscard]] constexpr std::int32_t total_order_key(float value) {
				const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
				const std::uint32_t ordered = (bits & 0x80000000U) != 0U ? bits ^ 0x7FFFFFFFU : bits;
				return std::bit_cast<std::int32_t>(ordered);
			}

			/// rust f32::total_cmp as -1, 0, 1.
			[[nodiscard]] constexpr int total_cmp(float one, float two) {
				const std::int32_t left = total_order_key(one);
				const std::int32_t right = total_order_key(two);
				if (left < right) {
					return -1;
				}
				if (left > right) {
					return 1;
				}
				return 0;
			}

			/// a number a bake can use, or a default for one it cannot.
			[[nodiscard]] inline float sane_or(float value, float fallback) {
				if (std::isfinite(value)) {
					return colby::core::detail::rust_clamp(value, 0.0F, 64.0F);
				}
				return fallback;
			}

			/// a float as a count of cells, with everything below one counting as none.
			[[nodiscard]] inline std::uint32_t cells_in(float value) {
				if (std::isnan(value) || value < 1.0F) {
					return 0;
				}

				const float held = std::min(value, static_cast<float>(std::numeric_limits<std::uint16_t>::max()));
				return static_cast<std::uint32_t>(held);
			}

			/// how many cells of a size cover a span, at least one.
			[[nodiscard]] inline std::uint32_t spread(float span, float cell) {
				return std::clamp(cells_in(std::ceil(span / cell)), 1U, MAX_AXIS);
			}

			/// how many cells a grid of a shape has.
			[[nodiscard]] constexpr std::size_t count(std::uint32_t across, std::uint32_t deep) {
				const std::uint64_t held = static_cast<std::uint64_t>(across) * static_cast<std::uint64_t>(deep);
				if constexpr (std::numeric_limits<std::size_t>::digits < 64) {
					if (held > std::numeric_limits<std::size_t>::max()) {
						return MAX_CELLS;
					}
				}
				return static_cast<std::size_t>(held);
			}

			/// where a cell is in the flat array.
			[[nodiscard]] constexpr std::size_t place(std::uint32_t across,
													  std::pair<std::uint32_t, std::uint32_t> at) {
				const std::uint64_t held = static_cast<std::uint64_t>(at.second) * static_cast<std::uint64_t>(across) +
										   static_cast<std::uint64_t>(at.first);
				if constexpr (std::numeric_limits<std::size_t>::digits < 64) {
					if (held > std::numeric_limits<std::size_t>::max()) {
						return 0;
					}
				}
				return static_cast<std::size_t>(held);
			}

			/// a usize as u32, or zero where rust's fallible conversion fails.
			[[nodiscard]] constexpr std::uint32_t u32_or_zero(std::size_t value) {
				if constexpr (std::numeric_limits<std::size_t>::digits > 32) {
					if (value > std::numeric_limits<std::uint32_t>::max()) {
						return 0;
					}
				}
				return static_cast<std::uint32_t>(value);
			}

			/// which cell an index in the flat array is.
			[[nodiscard]] constexpr std::pair<std::uint32_t, std::uint32_t> split(std::size_t at,
																				  std::uint32_t across) {
				const std::size_t width = static_cast<std::size_t>(std::max(across, 1U));
				const std::uint32_t x = u32_or_zero(at % width);
				const std::uint32_t z = u32_or_zero(at / width);
				return {x, z};
			}

			/// a count of cells as a float, through rust's u16 conversion.
			[[nodiscard]] constexpr float wide(std::uint32_t count) {
				const std::uint16_t held = count > std::numeric_limits<std::uint16_t>::max() ?
											   std::numeric_limits<std::uint16_t>::max() :
											   static_cast<std::uint16_t>(count);
				return static_cast<float>(held);
			}

			/// how many cells a bake gets on each axis, and how wide one is.
			[[nodiscard]] inline std::optional<std::tuple<float, std::uint32_t, std::uint32_t>>
			shape_of(float asked, float wide_span, float deep_span) {
				if (!(wide_span > 0.0F && deep_span > 0.0F)) {
					return std::nullopt;
				}

				float cell = colby::core::detail::rust_max(asked, MIN_CELL);
				for (int turn = 0; turn < 64; ++turn) {
					const std::uint32_t across = spread(wide_span, cell);
					const std::uint32_t down = spread(deep_span, cell);

					if (across <= MAX_AXIS && down <= MAX_AXIS && count(across, down) <= MAX_CELLS) {
						return std::tuple{cell, across, down};
					}

					cell *= 2.0F;
				}

				return std::nullopt;
			}

		} // namespace detail

		/// how well a path answered the question.
		enum class PathKind : std::uint32_t {
			/// nowhere to start, nowhere to finish, or nothing baked.
			None = 0,
			/// the path ends at the standable cell nearest the goal.
			Partial = 1,
			/// the path reaches the goal.
			Full = 2,
		};

		/// whether there is a path at all, complete or not.
		[[nodiscard]] constexpr bool is_some(PathKind kind) {
			return kind != PathKind::None;
		}

		/// how big the thing that walks is, and what it will climb.
		struct NavSettings {
			/// how wide one cell is, in world units.
			float cell = CELL;
			/// how far from a wall a cell must be to be walkable, in world units.
			float radius = RADIUS;
			/// the tallest lip between two cells that are still neighbors.
			float step = STEP;
			/// the steepest ground that is still ground, as a cosine from straight up.
			float slope = GROUND;

			static const NavSettings DEFAULT;

			/// the same settings with every number forced into a range a bake can use.
			[[nodiscard]] NavSettings sane() const {
				NavSettings held;
				held.cell = std::isfinite(cell) ? colby::core::detail::rust_max(cell, MIN_CELL) : CELL;
				held.radius = detail::sane_or(radius, RADIUS);
				held.step = detail::sane_or(step, STEP);
				held.slope = std::isfinite(slope) ? colby::core::detail::rust_clamp(slope, -1.0F, 1.0F) : GROUND;
				return held;
			}

			[[nodiscard]] bool operator==(const NavSettings&) const = default;
		};

		inline const NavSettings NavSettings::DEFAULT{CELL, RADIUS, STEP, GROUND};

		/// what a bake found in one column of the world.
		struct Column {
			/// how high the standable surface is.
			float height = 0.0F;
			/// which way it faces.
			Vec3 normal = Vec3(0.0F);

			[[nodiscard]] bool operator==(const Column&) const = default;
		};

		static_assert(sizeof(PathKind) == 4 && sizeof(NavSettings) == 16 && sizeof(Column) == 16,
					  "the small navmesh records keep rust's sizes");

		/// where a thing that walks may stand, and what is next to what.
		class Navmesh {
			struct Cell {
				float height = 0.0F;
				std::uint8_t links = 0;
				bool open = false;
			};

			struct Step {
				float estimate = 0.0F;
				std::size_t at = 0;
			};

			struct StepLess {
				/// rust Step::cmp as a strict less-than predicate. estimates are
				/// reversed through total_cmp and equal estimates reverse the cell
				/// index, so the maximum pops the lowest estimate and then the lowest index.
				[[nodiscard]] bool operator()(const Step& one, const Step& two) const {
					const int order = detail::total_cmp(two.estimate, one.estimate);
					if (order < 0) {
						return true;
					}
					if (order > 0) {
						return false;
					}
					return two.at < one.at;
				}
			};

			using StepQueue = std::priority_queue<Step, std::vector<Step>, StepLess>;
			using Best = std::optional<std::pair<std::pair<std::uint32_t, std::uint32_t>, float>>;

		public:
			Navmesh() = default;

			/// nothing baked. named `create` rather than rust's `new`, a c++ keyword.
			[[nodiscard]] static Navmesh create() {
				return Navmesh();
			}

			/// bakes a grid over a box of the world.
			///
			/// @param settings - how big the thing that walks is
			/// @param low - the low corner of the world to bake, in world space
			/// @param high - its high corner
			/// @param sampler - what is standable in one column, given its middle
			/// @return the grid, empty if the box has no extent
			template <class Sampler>
			[[nodiscard]] static Navmesh build(NavSettings settings, const Vec3& low, const Vec3& high,
											   Sampler sampler) {
				settings = settings.sane();
				const Vec3 span = colby::core::detail::glam_max(high - low, Vec3(0.0F));
				const auto shape = detail::shape_of(settings.cell, span.x, span.z);
				if (!shape.has_value()) {
					return Navmesh::create();
				}

				const auto [cell, across, deep] = *shape;
				Navmesh grid;
				grid.settings_ = settings;
				grid.settings_.cell = cell;
				grid.origin_ = Vec3(low.x, high.y + SKY, low.z);
				grid.across_ = across;
				grid.deep_ = deep;
				grid.cells_.assign(detail::count(across, deep), Cell{});

				for (std::size_t at = 0; at < grid.cells_.size(); ++at) {
					const auto [x, z] = detail::split(at, across);
					const std::optional<Column> column = sampler(grid.middle(x, z));
					if (!column.has_value()) {
						continue;
					}

					// a surface too steep to stand on is not "no surface": the height
					// stays so the cell beside it can measure how far down the cliff goes.
					grid.cells_[at] = Cell{
						.height = column->height,
						.links = 0,
						.open = column->normal.y >= grid.settings_.slope,
					};
				}

				grid.erode();
				grid.link();
				return grid;
			}

			/// how wide one cell actually is, which may be more than was asked for.
			[[nodiscard]] float cell() const {
				return settings_.cell;
			}

			/// what this was baked for.
			[[nodiscard]] NavSettings settings() const {
				return settings_;
			}

			/// how many cells there are along x.
			[[nodiscard]] std::uint32_t across() const {
				return across_;
			}

			/// how many cells there are along z.
			[[nodiscard]] std::uint32_t deep() const {
				return deep_;
			}

			/// how many cells there are in all.
			[[nodiscard]] std::size_t len() const {
				return cells_.size();
			}

			/// whether nothing was baked.
			[[nodiscard]] bool is_empty() const {
				return cells_.empty();
			}

			/// how many cells anything may stand on.
			[[nodiscard]] std::size_t walkable() const {
				std::size_t total = 0;
				for (const Cell& cell : cells_) {
					if (cell.open) {
						++total;
					}
				}
				return total;
			}

			/// whether a cell may be stood on.
			[[nodiscard]] COLBY_CORE_API bool is_open(std::uint32_t x, std::uint32_t z) const;

			/// where the middle of a cell's surface is, in world space.
			[[nodiscard]] COLBY_CORE_API std::optional<Vec3> point(std::uint32_t x, std::uint32_t z) const;

			/// the nearest cell anything may stand on.
			[[nodiscard]] COLBY_CORE_API std::optional<std::pair<std::uint32_t, std::uint32_t>>
			nearest(const Vec3& at) const;

			/// a path from one point to another.
			COLBY_CORE_API PathKind find_path(const Vec3& from, const Vec3& to, std::vector<Vec3>& into) const;

		private:
			[[nodiscard]] const Cell* at(std::uint32_t x, std::uint32_t z) const;

			/// where the middle of a cell is in the plane, in world space.
			[[nodiscard]] Vec2 middle(std::uint32_t x, std::uint32_t z) const {
				return Vec2(colby::core::detail::rust_mul_add(detail::wide(x) + 0.5F, settings_.cell, origin_.x),
							colby::core::detail::rust_mul_add(detail::wide(z) + 0.5F, settings_.cell, origin_.z));
			}

			[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> clamped(const Vec3& at) const;
			[[nodiscard]] bool reaches(std::pair<std::uint32_t, std::uint32_t> cell, const Vec3& to) const;
			void ring(const Vec3& at, std::pair<std::uint32_t, std::uint32_t> from, std::uint32_t ring,
					  Best& best) const;
			void consider(const Vec3& at, std::pair<std::int64_t, std::int64_t> cell, Best& best) const;
			COLBY_CORE_API void erode();
			[[nodiscard]] std::vector<std::uint16_t> rim() const;
			[[nodiscard]] bool walled(std::size_t at) const;
			void sweep(std::vector<std::uint16_t>& away, bool forwards) const;
			[[nodiscard]] std::uint16_t
			reached(const std::vector<std::uint16_t>& away, std::size_t at,
					const std::array<std::pair<std::int32_t, std::int32_t>, 4>& looking) const;
			COLBY_CORE_API void link();
			[[nodiscard]] std::uint8_t stepped(std::size_t at, float step) const;
			[[nodiscard]] std::optional<std::size_t> offset(std::pair<std::uint32_t, std::uint32_t> from,
															std::pair<std::int32_t, std::int32_t> by) const;
			[[nodiscard]] std::optional<std::vector<std::size_t>>
			search(std::pair<std::uint32_t, std::uint32_t> start, std::pair<std::uint32_t, std::uint32_t> goal) const;
			void expand(std::size_t at, std::pair<std::uint32_t, std::uint32_t> goal, std::vector<std::size_t>& came,
						std::vector<float>& spent, StepQueue& queue, std::pair<std::size_t, float>& nearest) const;
			[[nodiscard]] float guess(std::pair<std::uint32_t, std::uint32_t> from,
									  std::pair<std::uint32_t, std::uint32_t> to) const;
			void pull(const std::vector<std::size_t>& corridor, std::vector<Vec3>& into) const;
			[[nodiscard]] std::size_t farthest(const std::vector<std::size_t>& corridor, std::size_t anchor) const;
			[[nodiscard]] bool sees(std::size_t from, std::size_t to) const;
			[[nodiscard]] bool links(std::pair<std::uint32_t, std::uint32_t> from,
									 std::pair<std::int64_t, std::int64_t> step) const;
			[[nodiscard]] Vec3 surface(std::size_t at) const;

			NavSettings settings_;
			Vec3 origin_ = Vec3(0.0F);
			std::uint32_t across_ = 0;
			std::uint32_t deep_ = 0;
			std::vector<Cell> cells_;
		};

		/// the smallest box holding everything a thing that walks could stand on.
		[[nodiscard]] COLBY_CORE_API std::optional<std::pair<Vec3, Vec3>> ground_bounds(const Bodies& bodies,
																						const Meshes& meshes);

	} // namespace navmesh

	// rust re-exports these three names and navmesh::Column at the abi boundary.
	// the module constants stay inside navmesh, exactly as they do in rust. the
	// column is the one name not re-exported here, because the already-ported
	// record abi owns flat abi::Column.
	using navmesh::Navmesh;
	using navmesh::NavSettings;
	using navmesh::PathKind;

} // namespace colby::core::abi
