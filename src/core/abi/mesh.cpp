#include "core/abi/mesh.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

namespace colby::core::abi {

	namespace {

		/// how small a triangle's uv area has to be before it is treated as collapsed.
		constexpr float DEGENERATE_UV = 1.0e-10F;

		/// how many bands of latitude the built-in sphere has.
		constexpr std::size_t SPHERE_RINGS = 16;

		/// how many segments of longitude it has.
		constexpr std::size_t SPHERE_SEGMENTS = 24;

		/// the content of one primitive face chart at five texels a unit, plus its gutter.
		constexpr std::uint32_t PRIMITIVE_CELL = 5 + unwrap::GUTTER;
		constexpr std::uint32_t PRIMITIVE_MARGIN = unwrap::GUTTER / 2;

		[[nodiscard]] Vec3 vec3_of(const std::array<float, 3>& held) {
			return {held[0], held[1], held[2]};
		}

		[[nodiscard]] Vec2 vec2_of(const std::array<float, 2>& held) {
			return {held[0], held[1]};
		}

		[[nodiscard]] std::uint32_t vertex_count(const MeshData& mesh) {
			return mesh.vertices.size() > UINT32_MAX ? 0U : static_cast<std::uint32_t>(mesh.vertices.size());
		}

		/// adds one triangle's frame to each of its three vertices.
		void spread(const MeshData& mesh, const std::array<std::uint32_t, 3>& triangle, std::vector<Vec3>& along_u,
					std::vector<Vec3>& along_v) {
			std::array<std::size_t, 3> slots{};
			for (std::size_t slot = 0; slot < slots.size(); ++slot) {
				const auto at = static_cast<std::size_t>(triangle.at(slot));
				if (at >= mesh.vertices.size()) {
					return;
				}
				slots.at(slot) = at;
			}

			const auto position = [&mesh, &slots](std::size_t slot) {
				return vec3_of(mesh.vertices.at(slots.at(slot)).position);
			};
			const auto texcoord = [&mesh, &slots](std::size_t slot) {
				return vec2_of(mesh.vertices.at(slots.at(slot)).uv);
			};

			const Vec3 edge_a = position(1) - position(0);
			const Vec3 edge_b = position(2) - position(0);
			const Vec2 uv_a = texcoord(1) - texcoord(0);
			const Vec2 uv_b = texcoord(2) - texcoord(0);

			// twice the signed area on the texture, with the product in the
			// subtraction rounded first exactly as glam's mul_add spelling does.
			const float area = std::fma(uv_a.x, uv_b.y, -(uv_b.x * uv_a.y));
			if (std::abs(area) < DEGENERATE_UV) {
				return;
			}

			const float scale = 1.0F / area;
			const Vec3 u = (edge_a * uv_b.y - edge_b * uv_a.y) * scale;
			const Vec3 v = (edge_b * uv_a.x - edge_a * uv_b.x) * scale;

			if (!::colby::core::detail::glam_is_finite(u) || !::colby::core::detail::glam_is_finite(v)) {
				return;
			}

			for (const std::size_t slot : slots) {
				along_u.at(slot) += u;
				along_v.at(slot) += v;
			}
		}

		/// the part of an accumulated tangent that is perpendicular to the normal.
		[[nodiscard]] Vec3 orthogonal(const Vec3& normal, const Vec3& accumulated) {
			const Vec3 projected = accumulated - normal * ::colby::core::detail::glam_dot(normal, accumulated);
			if (const auto axis = ::colby::core::detail::glam_try_normalize(projected)) {
				return *axis;
			}
			return ::colby::core::detail::glam_any_orthonormal_vector(normal);
		}

		/// one coordinate of the primitive charts, through double precision and
		/// narrowed only at the end, exactly as the unwrap writes them.
		[[nodiscard]] float primitive_sheet_coordinate(double along, std::uint32_t side) {
			return static_cast<float>(along / static_cast<double>(side));
		}

		/// reproduces the fixed chart layout the full unwrap gives these two
		/// primitives: each unit face is one unrotated five-texel chart in a
		/// seven-texel cell. the general charting/packing algorithm itself is
		// still the bake step's port, not duplicated here.
		void lay_primitive_sheet(MeshData& mesh, const std::array<std::uint32_t, 2>& sheet, std::uint32_t columns) {
			mesh.paint.clear();
			mesh.paint.reserve(mesh.vertices.size());

			for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
				const MeshVertex& vertex = mesh.vertices.at(index);
				const std::size_t face = index / 4;
				const auto cell_x = static_cast<std::uint32_t>((face % columns) * PRIMITIVE_CELL);
				const auto cell_y = static_cast<std::uint32_t>((face / columns) * PRIMITIVE_CELL);
				const double across =
					static_cast<double>(cell_x + PRIMITIVE_MARGIN) + (static_cast<double>(vertex.uv[0]) * 5.0);
				const double down =
					static_cast<double>(cell_y + PRIMITIVE_MARGIN) + (static_cast<double>(vertex.uv[1]) * 5.0);

				PaintVertex entry;
				entry.uv2 = {primitive_sheet_coordinate(across, sheet[0]), primitive_sheet_coordinate(down, sheet[1])};
				mesh.paint.push_back(entry);
			}

			mesh.sheet = sheet;
		}

		/// a face as normal, right and up arrays, exactly as the rust table spells them.
		struct Face {
			std::array<float, 3> normal;
			std::array<float, 3> right;
			std::array<float, 3> up;
		};

		/// the six faces of a cube. right crossed with up gives normal.
		constexpr std::array<Face, 6> CUBE_FACES{
			Face{.normal = {1.0F, 0.0F, 0.0F}, .right = {0.0F, 0.0F, -1.0F}, .up = {0.0F, 1.0F, 0.0F}},
			Face{.normal = {-1.0F, 0.0F, 0.0F}, .right = {0.0F, 0.0F, 1.0F}, .up = {0.0F, 1.0F, 0.0F}},
			Face{.normal = {0.0F, 1.0F, 0.0F}, .right = {1.0F, 0.0F, 0.0F}, .up = {0.0F, 0.0F, -1.0F}},
			Face{.normal = {0.0F, -1.0F, 0.0F}, .right = {1.0F, 0.0F, 0.0F}, .up = {0.0F, 0.0F, 1.0F}},
			Face{.normal = {0.0F, 0.0F, 1.0F}, .right = {1.0F, 0.0F, 0.0F}, .up = {0.0F, 1.0F, 0.0F}},
			Face{.normal = {0.0F, 0.0F, -1.0F}, .right = {-1.0F, 0.0F, 0.0F}, .up = {0.0F, 1.0F, 0.0F}},
		};

		/// the corners of a face, counter-clockwise, as multiples along right and up.
		constexpr std::array<std::array<float, 2>, 4> FACE_CORNERS{
			std::array<float, 2>{-1.0F, -1.0F},
			std::array<float, 2>{1.0F, -1.0F},
			std::array<float, 2>{1.0F, 1.0F},
			std::array<float, 2>{-1.0F, 1.0F},
		};

		/// adds one flat quadrilateral face to a mesh.
		void push_face(MeshData& mesh, const Vec3& center, const Vec3& right, const Vec3& up, const Vec3& normal) {
			if (mesh.vertices.size() > UINT32_MAX) {
				return;
			}
			const auto base = static_cast<std::uint32_t>(mesh.vertices.size());

			for (const auto& corner : FACE_CORNERS) {
				const float across = corner[0];
				const float along = corner[1];
				const Vec2 uv(std::fma(across, 0.5F, 0.5F), std::fma(along, -0.5F, 0.5F));
				mesh.vertices.emplace_back(center + right * across + up * along, normal, uv);
			}

			mesh.indices.insert(mesh.indices.end(), {base, base + 1U, base + 2U, base, base + 2U, base + 3U});
		}

		/// a small count as a float, for the sphere's parameters.
		[[nodiscard]] float fraction(std::size_t count) {
			return static_cast<float>(count > UINT16_MAX ? UINT16_MAX : static_cast<std::uint16_t>(count));
		}

	} // namespace

	std::pair<Vec3, Vec3> MeshData::bounds() const {
		if (vertices.empty()) {
			return {Vec3(0.0F), Vec3(0.0F)};
		}

		Vec3 low(std::numeric_limits<float>::infinity());
		Vec3 high(-std::numeric_limits<float>::infinity());
		for (const MeshVertex& vertex : vertices) {
			const Vec3 position = vec3_of(vertex.position);
			low = ::colby::core::detail::glam_min(low, position);
			high = ::colby::core::detail::glam_max(high, position);
		}
		return {low, high};
	}

	bool MeshData::indices_are_in_range() const {
		const std::uint32_t count = vertex_count(*this);
		return std::ranges::all_of(indices, [count](const std::uint32_t index) { return index < count; });
	}

	bool MeshData::weights_are_whole() const {
		return std::ranges::all_of(skin, [](const SkinVertex& vertex) { return vertex.is_sound(); });
	}

	bool MeshData::bones_are_in_range(std::size_t bones) const {
		return std::ranges::all_of(skin, [bones](const SkinVertex& vertex) { return vertex.bones_below(bones); });
	}

	bool MeshData::levels_are_in_range() const {
		const std::uint32_t count = vertex_count(*this);
		if (levels.size() > MAX_LEVELS) {
			return false;
		}

		return std::ranges::all_of(levels, [count](const Level& level) {
			return !level.indices.empty() && level.indices.size() % 3 == 0 &&
				   std::ranges::all_of(level.indices, [count](const std::uint32_t index) { return index < count; });
		});
	}

	bool MeshData::levels_thin_out() const {
		std::size_t before_indices = indices.size();
		float before_error = 0.0F;

		for (const Level& level : levels) {
			const bool thinner = level.indices.size() < before_indices;
			const bool further = std::isfinite(level.error) && level.error >= before_error;
			before_indices = level.indices.size();
			before_error = level.error;
			if (!thinner || !further) {
				return false;
			}
		}
		return true;
	}

	void tangents(MeshData& mesh) {
		std::vector<Vec3> along_u(mesh.vertices.size(), Vec3(0.0F));
		std::vector<Vec3> along_v(mesh.vertices.size(), Vec3(0.0F));

		for (std::size_t at = 0; at + 2 < mesh.indices.size(); at += 3) {
			spread(mesh, {mesh.indices[at], mesh.indices[at + 1], mesh.indices[at + 2]}, along_u, along_v);
		}

		for (std::size_t index = 0; index < mesh.vertices.size(); ++index) {
			MeshVertex& vertex = mesh.vertices.at(index);
			const Vec3 normal =
				::colby::core::detail::glam_normalize_or(vec3_of(vertex.normal), Vec3(0.0F, 1.0F, 0.0F));
			const Vec3 axis = orthogonal(normal, along_u.at(index));
			const float sign = ::colby::core::detail::glam_dot(::colby::core::detail::glam_cross(normal, axis),
															   along_v.at(index)) < 0.0F ?
								   -1.0F :
								   1.0F;
			vertex.tangent = {axis.x, axis.y, axis.z, sign};
		}
	}

	MeshData cube() {
		MeshData mesh;
		mesh.vertices.reserve(CUBE_FACES.size() * FACE_CORNERS.size());
		mesh.indices.reserve(CUBE_FACES.size() * 6);

		for (const Face& face : CUBE_FACES) {
			const Vec3 normal = vec3_of(face.normal);
			const Vec3 right = vec3_of(face.right);
			const Vec3 up = vec3_of(face.up);
			push_face(mesh, normal * 0.5F, right * 0.5F, up * 0.5F, normal);
		}

		tangents(mesh);
		lay_primitive_sheet(mesh, {2U * PRIMITIVE_CELL, 3U * PRIMITIVE_CELL}, 2);
		return mesh;
	}

	MeshData quad() {
		MeshData mesh;
		push_face(mesh, Vec3(0.0F), Vec3(0.5F, 0.0F, 0.0F), Vec3(0.0F, 0.0F, -0.5F), Vec3(0.0F, 1.0F, 0.0F));
		tangents(mesh);
		lay_primitive_sheet(mesh, {PRIMITIVE_CELL, PRIMITIVE_CELL}, 1);
		return mesh;
	}

	MeshData sphere() {
		MeshData mesh;
		mesh.vertices.reserve((SPHERE_RINGS + 1) * (SPHERE_SEGMENTS + 1));
		mesh.indices.reserve(SPHERE_RINGS * SPHERE_SEGMENTS * 6);

		const float rings = fraction(SPHERE_RINGS);
		const float segments = fraction(SPHERE_SEGMENTS);

		for (std::size_t ring = 0; ring <= SPHERE_RINGS; ++ring) {
			const float down = fraction(ring) / rings;
			const float angle = down * std::numbers::pi_v<float>;
			const float radius = std::sin(angle);
			const float height = std::cos(angle);

			for (std::size_t segment = 0; segment <= SPHERE_SEGMENTS; ++segment) {
				const float around = fraction(segment) / segments;
				const float turn = around * (2.0F * std::numbers::pi_v<float>);
				const Vec3 normal(radius * std::cos(turn), height, radius * std::sin(turn));
				mesh.vertices.emplace_back(normal * 0.5F, normal, Vec2(around, down));
			}
		}

		const std::size_t stride = SPHERE_SEGMENTS + 1;
		for (std::size_t ring = 0; ring < SPHERE_RINGS; ++ring) {
			for (std::size_t segment = 0; segment < SPHERE_SEGMENTS; ++segment) {
				const std::size_t top = (ring * stride) + segment;
				const std::size_t bottom = top + stride;
				for (const std::size_t corner : {top, top + 1, bottom, top + 1, bottom + 1, bottom}) {
					mesh.indices.push_back(static_cast<std::uint32_t>(corner));
				}
			}
		}

		tangents(mesh);

		mesh.paint.clear();
		mesh.paint.reserve(mesh.vertices.size());
		for (const MeshVertex& vertex : mesh.vertices) {
			PaintVertex entry;
			entry.uv2 = {unwrap::onto(vertex.uv[0], SPHERE_SHEET[0]), unwrap::onto(vertex.uv[1], SPHERE_SHEET[1])};
			mesh.paint.push_back(entry);
		}
		mesh.sheet = SPHERE_SHEET;

		return mesh;
	}

	Meshes::Meshes(): entries_(MeshData{}) {
		insert(CUBE_NAME, cube());
		insert(QUAD_NAME, quad());
		insert(SPHERE_NAME, sphere());
	}

	MeshId Meshes::find(std::string_view name) const {
		return MeshId(entries_.find(name));
	}

	MeshId Meshes::insert(std::string_view name, MeshData data) {
		return MeshId(entries_.insert(name, std::move(data)));
	}

	const Mesh* Meshes::get(MeshId id) const {
		return entries_.entry(id.index());
	}

	MeshId Meshes::find_by_id(Id id) const {
		return MeshId(entries_.find_by_id(id));
	}

	MeshId Meshes::adopt(std::string_view name, Id id) {
		return MeshId(entries_.adopt(name, id));
	}

} // namespace colby::core::abi
