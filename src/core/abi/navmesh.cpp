#include "core/abi/navmesh.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace colby::core::abi::navmesh {

	namespace {

		constexpr float NEGATIVE_QUIET_NAN = std::bit_cast<float>(0xFFC00000U);
		constexpr float NEGATIVE_SIGNALING_NAN = std::bit_cast<float>(0xFF800001U);
		constexpr float POSITIVE_SIGNALING_NAN = std::bit_cast<float>(0x7F800001U);
		constexpr float POSITIVE_QUIET_NAN = std::bit_cast<float>(0x7FC00000U);
		constexpr float MIN_SUBNORMAL = std::bit_cast<float>(0x00000001U);
		static_assert(detail::total_cmp(NEGATIVE_QUIET_NAN, NEGATIVE_SIGNALING_NAN) < 0);
		static_assert(detail::total_cmp(NEGATIVE_SIGNALING_NAN, -std::numeric_limits<float>::infinity()) < 0);
		static_assert(detail::total_cmp(-std::numeric_limits<float>::infinity(), -1.0F) < 0);
		static_assert(detail::total_cmp(-MIN_SUBNORMAL, -0.0F) < 0);
		static_assert(detail::total_cmp(-0.0F, 0.0F) < 0);
		static_assert(detail::total_cmp(0.0F, MIN_SUBNORMAL) < 0);
		static_assert(detail::total_cmp(MIN_SUBNORMAL, 1.0F) < 0);
		static_assert(detail::total_cmp(1.0F, std::numeric_limits<float>::infinity()) < 0);
		static_assert(detail::total_cmp(std::numeric_limits<float>::infinity(), POSITIVE_SIGNALING_NAN) < 0);
		static_assert(detail::total_cmp(POSITIVE_SIGNALING_NAN, POSITIVE_QUIET_NAN) < 0);

		/// glam Vec2::dot's scalar association.
		[[nodiscard]] float dot2(const Vec2& one, const Vec2& two) {
			return (one.x * two.x) + (one.y * two.y);
		}

		/// glam Vec2::distance exactly: the length of the subtraction.
		[[nodiscard]] float distance2(const Vec2& one, const Vec2& two) {
			const Vec2 between = one - two;
			return std::sqrt(dot2(between, between));
		}

		/// rust u32::try_from for the i64 coordinates ring and ray walking use.
		[[nodiscard]] std::optional<std::uint32_t> u32_from_i64(std::int64_t value) {
			if (value < 0) {
				return std::nullopt;
			}
			const auto wide = static_cast<std::uint64_t>(value);
			if (wide > std::numeric_limits<std::uint32_t>::max()) {
				return std::nullopt;
			}
			return static_cast<std::uint32_t>(wide);
		}

		/// rust u32::abs_diff.
		[[nodiscard]] constexpr std::uint32_t abs_diff(std::uint32_t one, std::uint32_t two) {
			return one >= two ? one - two : two - one;
		}

		/// rust i64::signum for the small grid differences walkable code uses.
		[[nodiscard]] constexpr std::int64_t signum(std::int64_t value) {
			if (value > 0) {
				return 1;
			}
			if (value < 0) {
				return -1;
			}
			return 0;
		}

		/// rust i64::abs for the small grid differences walkable code uses.
		[[nodiscard]] constexpr std::int64_t absolute(std::int64_t value) {
			return value < 0 ? -value : value;
		}

		/// rust u16::saturating_add.
		[[nodiscard]] constexpr std::uint16_t saturating_add(std::uint16_t value, std::uint16_t added) {
			const std::uint32_t sum = static_cast<std::uint32_t>(value) + static_cast<std::uint32_t>(added);
			if (sum > std::numeric_limits<std::uint16_t>::max()) {
				return std::numeric_limits<std::uint16_t>::max();
			}
			return static_cast<std::uint16_t>(sum);
		}

		/// takes back every diagonal link whose two orthogonals are not both there.
		[[nodiscard]] std::uint8_t corners_of(std::uint8_t mask) {
			std::uint8_t out = mask;

			for (std::size_t index = 0; index < detail::CORNERS.size(); ++index) {
				const auto& corner = detail::CORNERS[index];
				if (!corner.has_value()) {
					continue;
				}

				const auto [first, second] = *corner;
				const bool first_open = (mask & (1U << first)) != 0U;
				const bool second_open = (mask & (1U << second)) != 0U;
				if (!first_open || !second_open) {
					out &= static_cast<std::uint8_t>(~(1U << index));
				}
			}

			return out;
		}

		/// walks the trail of what came from where, back to front.
		[[nodiscard]] std::vector<std::size_t> trail(const std::vector<std::size_t>& came, std::size_t from,
													 std::size_t to) {
			constexpr std::size_t missing = std::numeric_limits<std::size_t>::max();
			std::vector<std::size_t> path{to};
			std::size_t at = to;

			// bounded by the number of cells, because every entry was written once
			// and a cycle would need one to be written twice.
			for (std::size_t step = 0; step < came.size(); ++step) {
				if (at == from) {
					break;
				}
				if (at >= came.size() || came[at] == missing) {
					break;
				}

				const std::size_t before = came[at];
				path.push_back(before);
				at = before;
			}

			std::ranges::reverse(path);
			return path;
		}

		/// a box through a transform, made axis-aligned again.
		[[nodiscard]] std::pair<Vec3, Vec3> placed(const Mat4& matrix, const Vec3& low, const Vec3& high) {
			Vec3 near(std::numeric_limits<float>::infinity());
			Vec3 far(-std::numeric_limits<float>::infinity());

			for (std::uint32_t index = 0; index < 8U; ++index) {
				const Vec3 corner((index & 1U) == 0U ? low.x : high.x, (index & 2U) == 0U ? low.y : high.y,
								  (index & 4U) == 0U ? low.z : high.z);
				const Vec3 put = colby::core::detail::glam_mat4_transform_point3(matrix, corner);
				near = colby::core::detail::glam_min(near, put);
				far = colby::core::detail::glam_max(far, put);
			}

			return {near, far};
		}

		/// one body's world-space box, mesh or otherwise.
		[[nodiscard]] std::optional<std::pair<Vec3, Vec3>> around(const std::optional<std::pair<Vec3, Vec3>>& plain,
																  const Body& body, const Meshes& meshes) {
			if (plain.has_value()) {
				return plain;
			}
			if (body.shape.kind != ShapeKind::Mesh) {
				return std::nullopt;
			}

			const Mesh* mesh = meshes.get(body.shape.mesh);
			if (mesh == nullptr) {
				return std::nullopt;
			}
			const MeshData& value = mesh->value();
			if (value.is_empty()) {
				return std::nullopt;
			}

			const auto [near, far] = value.bounds();
			return placed(body.transform.matrix(), near, far);
		}

	} // namespace

	bool Navmesh::is_open(std::uint32_t x, std::uint32_t z) const {
		const Cell* cell = at(x, z);
		return cell != nullptr && cell->open;
	}

	std::optional<Vec3> Navmesh::point(std::uint32_t x, std::uint32_t z) const {
		const Cell* cell = at(x, z);
		if (cell == nullptr) {
			return std::nullopt;
		}

		const Vec2 flat = middle(x, z);
		return Vec3(flat.x, cell->height, flat.y);
	}

	std::optional<std::pair<std::uint32_t, std::uint32_t>> Navmesh::nearest(const Vec3& at) const {
		const auto [x, z] = clamped(at);

		if (is_open(x, z)) {
			return std::pair{x, z};
		}

		// outwards a square ring at a time from where the point landed, stopping
		// at the first ring holding anything.
		const std::uint32_t reach = std::max(across_, deep_);
		Best best;

		for (std::uint32_t ring = 1; ring <= reach; ++ring) {
			this->ring(at, {x, z}, ring, best);
			if (best.has_value()) {
				break;
			}
		}

		if (!best.has_value()) {
			return std::nullopt;
		}
		return best->first;
	}

	PathKind Navmesh::find_path(const Vec3& from, const Vec3& to, std::vector<Vec3>& into) const {
		into.clear();

		const auto start = nearest(from);
		const auto goal = nearest(to);
		if (!start.has_value() || !goal.has_value()) {
			return PathKind::None;
		}

		const auto corridor = search(*start, *goal);
		if (!corridor.has_value() || corridor->empty()) {
			return PathKind::None;
		}

		const std::size_t last = corridor->back();
		pull(*corridor, into);

		// both conditions are needed: the search may have returned only the nearest
		// it reached, and the goal cell itself may be far from the point asked about.
		if (last == detail::place(across_, *goal) && reaches(*goal, to)) {
			return PathKind::Full;
		}
		return PathKind::Partial;
	}

	const Navmesh::Cell* Navmesh::at(std::uint32_t x, std::uint32_t z) const {
		if (x >= across_ || z >= deep_) {
			return nullptr;
		}

		const std::size_t index = detail::place(across_, {x, z});
		if (index >= cells_.size()) {
			return nullptr;
		}
		return &cells_[index];
	}

	std::pair<std::uint32_t, std::uint32_t> Navmesh::clamped(const Vec3& at) const {
		const float cell = settings_.cell;
		const auto along = [cell](float value, float origin, std::uint32_t total) {
			const std::uint32_t last = total == 0U ? 0U : total - 1U;
			return std::min(detail::cells_in((value - origin) / cell), last);
		};

		return {along(at.x, origin_.x, across_), along(at.z, origin_.z, deep_)};
	}

	bool Navmesh::reaches(std::pair<std::uint32_t, std::uint32_t> cell, const Vec3& to) const {
		return distance2(middle(cell.first, cell.second), Vec2(to.x, to.z)) <= settings_.cell;
	}

	void Navmesh::ring(const Vec3& at, std::pair<std::uint32_t, std::uint32_t> from, std::uint32_t ring,
					   Best& best) const {
		const auto cx = static_cast<std::int64_t>(from.first);
		const auto cz = static_cast<std::int64_t>(from.second);
		const auto reach = static_cast<std::int64_t>(ring);

		for (std::int64_t step = -reach; step <= reach; ++step) {
			// the four sides of the square at once, so the corners are looked at
			// twice and nothing is looked at zero times.
			consider(at, {cx + step, cz - reach}, best);
			consider(at, {cx + step, cz + reach}, best);
			consider(at, {cx - reach, cz + step}, best);
			consider(at, {cx + reach, cz + step}, best);
		}
	}

	void Navmesh::consider(const Vec3& at, std::pair<std::int64_t, std::int64_t> cell, Best& best) const {
		const auto x = u32_from_i64(cell.first);
		const auto z = u32_from_i64(cell.second);
		if (!x.has_value() || !z.has_value()) {
			return;
		}

		const std::optional<Vec3> point = this->point(*x, *z);
		if (!point.has_value() || !is_open(*x, *z)) {
			return;
		}

		const float away = colby::core::detail::glam_length_squared(*point - at);
		if (!best.has_value() || away < best->second) {
			best = std::pair{std::pair{*x, *z}, away};
		}
	}

	void Navmesh::erode() {
		const float reach = (settings_.radius / settings_.cell) * detail::WHOLE;

		if (reach <= 0.0F || cells_.empty()) {
			return;
		}

		std::vector<std::uint16_t> away = rim();
		sweep(away, true);
		sweep(away, false);

		for (std::size_t at = 0; at < cells_.size(); ++at) {
			cells_[at].open &= static_cast<float>(away[at]) >= reach;
		}
	}

	std::vector<std::uint16_t> Navmesh::rim() const {
		std::vector<std::uint16_t> out;
		out.reserve(cells_.size());
		for (std::size_t at = 0; at < cells_.size(); ++at) {
			out.push_back(walled(at) ? 0U : detail::FAR);
		}
		return out;
	}

	bool Navmesh::walled(std::size_t at) const {
		if (!cells_[at].open) {
			return true;
		}

		const auto here = detail::split(at, across_);
		return std::ranges::any_of(detail::ORTHOGONALS, [&](std::size_t index) {
			const std::optional<std::size_t> other = offset(here, detail::NEIGHBORS[index]);
			return !other.has_value() || !cells_[*other].open;
		});
	}

	void Navmesh::sweep(std::vector<std::uint16_t>& away, bool forwards) const {
		static constexpr std::array<std::pair<std::int32_t, std::int32_t>, 4> FORWARD{
			std::pair{-1, -1},
			std::pair{0, -1},
			std::pair{1, -1},
			std::pair{-1, 0},
		};
		static constexpr std::array<std::pair<std::int32_t, std::int32_t>, 4> BACKWARD{
			std::pair{1, 1},
			std::pair{0, 1},
			std::pair{-1, 1},
			std::pair{1, 0},
		};
		const auto& looking = forwards ? FORWARD : BACKWARD;
		const std::size_t total = cells_.size();

		for (std::size_t step = 0; step < total; ++step) {
			const std::size_t at = forwards ? step : total - 1U - step;
			if (cells_[at].open) {
				away[at] = reached(away, at, looking);
			} else {
				away[at] = 0;
			}
		}
	}

	std::uint16_t Navmesh::reached(const std::vector<std::uint16_t>& away, std::size_t at,
								   const std::array<std::pair<std::int32_t, std::int32_t>, 4>& looking) const {
		const auto here = detail::split(at, across_);
		std::uint16_t best = away[at];

		for (const auto& [dx, dz] : looking) {
			const std::optional<std::size_t> other = offset(here, {dx, dz});
			if (!other.has_value()) {
				continue;
			}

			const std::uint16_t weight = dx == 0 || dz == 0 ? detail::ORTHOGONAL : detail::DIAGONAL;
			best = std::min(best, saturating_add(away[*other], weight));
		}

		return best;
	}

	void Navmesh::link() {
		const float step = settings_.step;
		std::vector<std::uint8_t> links(cells_.size(), 0U);

		for (std::size_t at = 0; at < links.size(); ++at) {
			if (cells_[at].open) {
				links[at] = corners_of(stepped(at, step));
			}
		}

		for (std::size_t at = 0; at < cells_.size(); ++at) {
			cells_[at].links = links[at];
		}
	}

	std::uint8_t Navmesh::stepped(std::size_t at, float step) const {
		const auto here = detail::split(at, across_);
		const float height = cells_[at].height;
		std::uint8_t mask = 0;

		for (std::size_t index = 0; index < detail::NEIGHBORS.size(); ++index) {
			const auto [dx, dz] = detail::NEIGHBORS[index];
			const std::optional<std::size_t> other = offset(here, {dx, dz});
			if (!other.has_value()) {
				continue;
			}

			const Cell& neighbor = cells_[*other];
			if (neighbor.open && std::abs(neighbor.height - height) <= step) {
				mask |= static_cast<std::uint8_t>(1U << index);
			}
		}

		return mask;
	}

	std::optional<std::size_t> Navmesh::offset(std::pair<std::uint32_t, std::uint32_t> from,
											   std::pair<std::int32_t, std::int32_t> by) const {
		const auto x = u32_from_i64(static_cast<std::int64_t>(from.first) + static_cast<std::int64_t>(by.first));
		const auto z = u32_from_i64(static_cast<std::int64_t>(from.second) + static_cast<std::int64_t>(by.second));
		if (!x.has_value() || !z.has_value()) {
			return std::nullopt;
		}
		if (*x >= across_ || *z >= deep_) {
			return std::nullopt;
		}

		return detail::place(across_, {*x, *z});
	}

	std::optional<std::vector<std::size_t>> Navmesh::search(std::pair<std::uint32_t, std::uint32_t> start,
															std::pair<std::uint32_t, std::uint32_t> goal) const {
		const std::size_t from = detail::place(across_, start);
		const std::size_t to = detail::place(across_, goal);

		if (from >= cells_.size() || !cells_[from].open) {
			return std::nullopt;
		}

		constexpr std::size_t missing = std::numeric_limits<std::size_t>::max();
		std::vector<std::size_t> came(cells_.size(), missing);
		std::vector<float> spent(cells_.size(), std::numeric_limits<float>::infinity());
		StepQueue queue;
		std::pair<std::size_t, float> nearest{from, guess(start, goal)};

		spent[from] = 0.0F;
		queue.push(Step{.estimate = nearest.second, .at = from});

		while (!queue.empty()) {
			const Step step = queue.top();
			queue.pop();
			const std::size_t at = step.at;

			if (at == to) {
				return trail(came, from, to);
			}

			// a cell reached again by a cheaper route is already in the queue twice;
			// the stale copy is the one whose estimate no longer matches what was spent.
			if (step.estimate > spent[at] + guess(detail::split(at, across_), goal)) {
				continue;
			}

			expand(at, goal, came, spent, queue, nearest);
		}

		return trail(came, from, nearest.first);
	}

	void Navmesh::expand(std::size_t at, std::pair<std::uint32_t, std::uint32_t> goal, std::vector<std::size_t>& came,
						 std::vector<float>& spent, StepQueue& queue, std::pair<std::size_t, float>& nearest) const {
		const auto here = detail::split(at, across_);
		const std::uint8_t links = cells_[at].links;

		for (std::size_t index = 0; index < detail::NEIGHBORS.size(); ++index) {
			if ((links & (1U << index)) == 0U) {
				continue;
			}

			const auto [dx, dz] = detail::NEIGHBORS[index];
			const std::optional<std::size_t> other = offset(here, {dx, dz});
			if (!other.has_value()) {
				continue;
			}

			const float factor = dx == 0 || dz == 0 ? 1.0F : detail::CORNER_COST;
			const float flat = factor * settings_.cell;
			const float climb = cells_[*other].height - cells_[at].height;
			const float cost = spent[at] + std::hypot(flat, climb);

			if (cost >= spent[*other]) {
				continue;
			}

			const float left = guess(detail::split(*other, across_), goal);
			came[*other] = at;
			spent[*other] = cost;
			queue.push(Step{.estimate = cost + left, .at = *other});

			if (left < nearest.second) {
				nearest = {*other, left};
			}
		}
	}

	float Navmesh::guess(std::pair<std::uint32_t, std::uint32_t> from,
						 std::pair<std::uint32_t, std::uint32_t> to) const {
		const float dx = detail::wide(abs_diff(from.first, to.first));
		const float dz = detail::wide(abs_diff(from.second, to.second));
		const float long_side = colby::core::detail::rust_max(dx, dz);
		const float short_side = colby::core::detail::rust_min(dx, dz);

		return colby::core::detail::rust_mul_add(short_side, detail::CORNER_COST, long_side - short_side) *
			   settings_.cell;
	}

	void Navmesh::pull(const std::vector<std::size_t>& corridor, std::vector<Vec3>& into) const {
		if (corridor.empty()) {
			return;
		}

		into.push_back(surface(corridor.front()));
		std::size_t anchor = 0;

		while (anchor + 1U < corridor.size()) {
			const std::size_t reach = farthest(corridor, anchor);
			into.push_back(surface(corridor[reach]));
			anchor = reach;
		}
	}

	std::size_t Navmesh::farthest(const std::vector<std::size_t>& corridor, std::size_t anchor) const {
		std::size_t reach = anchor + 1U;
		const std::size_t end = std::min(anchor + detail::REACH, corridor.size());

		for (std::size_t step = anchor + 2U; step < end; ++step) {
			if (!sees(corridor[anchor], corridor[step])) {
				break;
			}

			reach = step;
		}

		return reach;
	}

	bool Navmesh::sees(std::size_t from, std::size_t to) const {
		const auto start = detail::split(from, across_);
		const auto goal = detail::split(to, across_);
		auto x = static_cast<std::int64_t>(start.first);
		auto z = static_cast<std::int64_t>(start.second);
		const auto tx = static_cast<std::int64_t>(goal.first);
		const auto tz = static_cast<std::int64_t>(goal.second);
		const std::int64_t wide = absolute(tx - x);
		const std::int64_t deep = absolute(tz - z);
		const std::int64_t along_x = signum(tx - x);
		const std::int64_t along_z = signum(tz - z);
		std::int64_t error = wide - deep;

		for (std::int64_t count = 0; count <= wide + deep; ++count) {
			if (x == tx && z == tz) {
				return true;
			}

			// bresenham's choice, one axis at a time rather than both at once, so
			// the walk never cuts through the corner between two cells it did not visit.
			const bool sideways = error * 2 > -deep;
			const std::pair<std::int64_t, std::int64_t> step = sideways ?
																   std::pair<std::int64_t, std::int64_t>{along_x, 0} :
																   std::pair<std::int64_t, std::int64_t>{0, along_z};
			const auto here_x = u32_from_i64(x);
			const auto here_z = u32_from_i64(z);
			if (!here_x.has_value() || !here_z.has_value()) {
				return false;
			}

			if (!links({*here_x, *here_z}, step)) {
				return false;
			}

			if (sideways) {
				error -= deep;
				x += along_x;
			} else {
				error += wide;
				z += along_z;
			}
		}

		return false;
	}

	bool Navmesh::links(std::pair<std::uint32_t, std::uint32_t> from,
						std::pair<std::int64_t, std::int64_t> step) const {
		for (std::size_t index = 0; index < detail::NEIGHBORS.size(); ++index) {
			const auto [dx, dz] = detail::NEIGHBORS[index];
			if (static_cast<std::int64_t>(dx) != step.first || static_cast<std::int64_t>(dz) != step.second) {
				continue;
			}

			const Cell* cell = at(from.first, from.second);
			return cell != nullptr && (cell->links & (1U << index)) != 0U;
		}

		return false;
	}

	Vec3 Navmesh::surface(std::size_t at) const {
		const auto [x, z] = detail::split(at, across_);
		return point(x, z).value_or(origin_);
	}

	std::optional<std::pair<Vec3, Vec3>> ground_bounds(const Bodies& bodies, const Meshes& meshes) {
		Vec3 low(std::numeric_limits<float>::infinity());
		Vec3 high(-std::numeric_limits<float>::infinity());
		bool found = false;

		for (const BodyEntry& entry : bodies.iter()) {
			const Body& body = *entry.body;
			if (body.kind != BodyKind::Static) {
				continue;
			}

			const std::optional<std::pair<Vec3, Vec3>> bounds = around(body.bounds(), body, meshes);
			if (!bounds.has_value()) {
				continue;
			}

			low = colby::core::detail::glam_min(low, bounds->first);
			high = colby::core::detail::glam_max(high, bounds->second);
			found = true;
		}

		if (!found) {
			return std::nullopt;
		}
		return std::pair{low, high};
	}

} // namespace colby::core::abi::navmesh
