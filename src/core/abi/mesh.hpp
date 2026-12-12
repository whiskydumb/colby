#pragma once

// geometry: the vertex layout, the container it comes in, and the host's
// registry of every mesh the renderer can draw.
//
// the vertex blocks are exactly the bytes the asset format stores and exactly
// the bytes a vertex buffer holds; they are plain arrays rather than glm types
// for that reason.

#include "core/abi/handles.hpp"
#include "core/abi/registry.hpp"
#include "core/api.hpp"
#include "core/math.hpp"
#include "core/unwrap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace colby::core::abi {

	/// the name MeshId::CUBE is registered under.
	inline constexpr std::string_view CUBE_NAME{"cube"};

	/// the name MeshId::QUAD is registered under.
	inline constexpr std::string_view QUAD_NAME{"quad"};

	/// the name MeshId::SPHERE is registered under.
	inline constexpr std::string_view SPHERE_NAME{"sphere"};

	/// the sheet the built-in ball's second set is written onto: ten texels
	/// around it and eight from pole to pole, and the gutter.
	inline constexpr std::array<std::uint32_t, 2> SPHERE_SHEET{10U + unwrap::GUTTER, 8U + unwrap::GUTTER};

	/// one vertex of a mesh, as the vertex stage reads it.
	struct MeshVertex {
		/// position in the mesh's own space.
		std::array<float, 3> position{};

		/// unit normal, in the same space.
		std::array<float, 3> normal{};

		/// where this vertex samples a texture, origin top left.
		std::array<float, 2> uv{};

		/// the direction u grows in, and the sign the bitangent is turned by.
		std::array<float, 4> tangent{};

		MeshVertex() = default;

		/// a vertex from its three attributes, with no tangent.
		MeshVertex(const Vec3& position, const Vec3& normal, const Vec2& uv)
			: position{position.x, position.y, position.z}, normal{normal.x, normal.y, normal.z}, uv{uv.x, uv.y} { }

		/// the tangent frame's first axis.
		[[nodiscard]] Vec3 tangent_axis() const {
			return Vec3(tangent[0], tangent[1], tangent[2]);
		}

		[[nodiscard]] bool operator==(const MeshVertex&) const = default;
	};

	static_assert(std::is_trivially_copyable_v<MeshVertex>);
	static_assert(std::is_standard_layout_v<MeshVertex>);
	static_assert(sizeof(MeshVertex) == 48);
	static_assert(alignof(MeshVertex) == 4);
	static_assert(offsetof(MeshVertex, position) == 0);
	static_assert(offsetof(MeshVertex, normal) == 12);
	static_assert(offsetof(MeshVertex, uv) == 24);
	static_assert(offsetof(MeshVertex, tangent) == 32);

	/// how many coarser levels a mesh may carry beside itself.
	inline constexpr std::size_t MAX_LEVELS = 7;

	/// a coarser way to draw a mesh: fewer of its own triangles, over the same vertices.
	struct Level {
		/// three indices per triangle, each addressing the mesh's own vertices.
		std::vector<std::uint32_t> indices;

		/// how far this level may stand from the mesh itself, in the mesh's own units.
		float error = 0.0F;

		[[nodiscard]] bool operator==(const Level&) const = default;
	};

	/// how many bones may move one vertex.
	inline constexpr std::size_t BONES_PER_VERTEX = 4;

	/// what a vertex adds when the mesh it belongs to is moved by bones.
	struct SkinVertex {
		/// which bones move this vertex, as indices into its skeleton.
		std::array<std::uint16_t, BONES_PER_VERTEX> bones{};

		/// how much each of them moves it, as a fraction of 255.
		std::array<std::uint8_t, BONES_PER_VERTEX> weights{};

		/// what the weights of one vertex must add up to.
		static constexpr std::uint16_t WHOLE = 255;

		/// a vertex carried by one bone and nothing else.
		[[nodiscard]] static constexpr SkinVertex rigid(std::uint16_t bone) {
			SkinVertex held{};
			held.bones[0] = bone;
			held.weights[0] = 255;
			return held;
		}

		/// what this vertex's weights add up to.
		[[nodiscard]] constexpr std::uint16_t total() const {
			std::uint16_t held = 0;
			for (const std::uint8_t weight : weights) {
				held = static_cast<std::uint16_t>(held + weight);
			}
			return held;
		}

		/// whether the weights add up to the whole of one vertex.
		[[nodiscard]] constexpr bool is_sound() const {
			return total() == WHOLE;
		}

		/// whether every bone this vertex actually reads is below a bound.
		[[nodiscard]] constexpr bool bones_below(std::size_t bones) const {
			for (std::size_t index = 0; index < BONES_PER_VERTEX; ++index) {
				if (weights[index] != 0 && static_cast<std::size_t>(this->bones[index]) >= bones) {
					return false;
				}
			}
			return true;
		}

		[[nodiscard]] bool operator==(const SkinVertex&) const = default;
	};

	static_assert(std::is_trivially_copyable_v<SkinVertex>);
	static_assert(std::is_standard_layout_v<SkinVertex>);
	static_assert(sizeof(SkinVertex) == 12);
	static_assert(alignof(SkinVertex) == 2);
	static_assert(offsetof(SkinVertex, bones) == 0);
	static_assert(offsetof(SkinVertex, weights) == 8);

	/// what a vertex adds when somebody gave it a color and a second unwrap.
	struct PaintVertex {
		/// the color painted onto it, linear rgba, each channel a fraction of WHOLE.
		std::array<std::uint16_t, 4> color{WHOLE, WHOLE, WHOLE, WHOLE};

		/// where this vertex samples the second set, origin top left.
		std::array<float, 2> uv2{};

		/// what a vertex nobody painted holds: white, opaque, and the corner of the picture.
		static const PaintVertex PLAIN;

		/// the whole of one channel of color.
		static constexpr std::uint16_t WHOLE = UINT16_MAX;

		PaintVertex() = default;

		/// a vertex painted a color, with a second set of coordinates.
		PaintVertex(const Vec4& color, const Vec2& uv2)
			: color{fraction_of_whole(color.x), fraction_of_whole(color.y), fraction_of_whole(color.z),
					fraction_of_whole(color.w)},
			  uv2{uv2.x, uv2.y} { }

		/// the color, as the linear fractions it stands for.
		///
		/// @note: rust can spell this `color()` beside the field of the same name;
		/// c++ cannot, so the method's name says what the conversion returns.
		[[nodiscard]] Vec4 color_fractions() const {
			const float whole = static_cast<float>(WHOLE);
			return Vec4(static_cast<float>(color[0]) / whole, static_cast<float>(color[1]) / whole,
						static_cast<float>(color[2]) / whole, static_cast<float>(color[3]) / whole);
		}

		[[nodiscard]] bool operator==(const PaintVertex&) const = default;

	private:
		/// one channel of a color as the nearest fraction of WHOLE; nan is nought.
		[[nodiscard]] static std::uint16_t fraction_of_whole(float channel) {
			const float whole = static_cast<float>(WHOLE);
			const float held = std::isnan(channel) ? 0.0F : std::clamp(channel, 0.0F, 1.0F);
			return static_cast<std::uint16_t>(std::round(held * whole));
		}
	};

	inline const PaintVertex PaintVertex::PLAIN{};

	static_assert(std::is_trivially_copyable_v<PaintVertex>);
	static_assert(std::is_standard_layout_v<PaintVertex>);
	static_assert(sizeof(PaintVertex) == 16);
	static_assert(alignof(PaintVertex) == 4);
	static_assert(offsetof(PaintVertex, color) == 0);
	static_assert(offsetof(PaintVertex, uv2) == 8);

	/// a mesh as plain data, before it reaches the gpu.
	struct MeshData {
		/// the vertices, in no particular order.
		std::vector<MeshVertex> vertices;

		/// three indices per triangle, each addressing vertices.
		std::vector<std::uint32_t> indices;

		/// what moves each vertex, or empty for a mesh nothing moves.
		std::vector<SkinVertex> skin;

		/// coarser ways to draw it, the finest first.
		std::vector<Level> levels;

		/// what each vertex was painted with and where it samples the second set.
		std::vector<PaintVertex> paint;

		/// how many texels across and down the second set was laid out for.
		std::array<std::uint32_t, 2> sheet{0, 0};

		/// how many triangles this draws.
		[[nodiscard]] constexpr std::size_t triangles() const {
			return indices.size() / 3;
		}

		/// whether there is anything to draw at all.
		[[nodiscard]] constexpr bool is_empty() const {
			return indices.empty();
		}

		/// the smallest axis-aligned box containing every vertex.
		[[nodiscard]] COLBY_CORE_API std::pair<Vec3, Vec3> bounds() const;

		/// whether every index addresses a vertex that exists.
		[[nodiscard]] COLBY_CORE_API bool indices_are_in_range() const;

		/// whether bones move this mesh at all.
		[[nodiscard]] constexpr bool is_skinned() const {
			return !skin.empty();
		}

		/// whether the skin block, if there is one, covers every vertex.
		[[nodiscard]] constexpr bool skin_fits() const {
			return skin.empty() || skin.size() == vertices.size();
		}

		/// whether every vertex is pulled by a whole bone's worth of weight.
		[[nodiscard]] COLBY_CORE_API bool weights_are_whole() const;

		/// whether anybody painted this mesh or gave it a second unwrap.
		[[nodiscard]] constexpr bool is_painted() const {
			return !paint.empty();
		}

		/// whether the paint block, if there is one, covers every vertex.
		[[nodiscard]] constexpr bool paint_fits() const {
			return paint.empty() || paint.size() == vertices.size();
		}

		/// whether the sheet is one the second set can be laid on.
		[[nodiscard]] constexpr bool sheet_fits() const {
			if (sheet[0] == 0 && sheet[1] == 0) {
				return true;
			}
			if (sheet[0] == 0 || sheet[1] == 0) {
				return false;
			}
			return !paint.empty();
		}

		/// whether every bone a vertex names could be a bone.
		[[nodiscard]] COLBY_CORE_API bool bones_are_in_range(std::size_t bones) const;

		/// whether every level is whole triangles over vertices that exist.
		[[nodiscard]] COLBY_CORE_API bool levels_are_in_range() const;

		/// whether each level draws fewer triangles than the one before it and stands no nearer.
		[[nodiscard]] COLBY_CORE_API bool levels_thin_out() const;

		[[nodiscard]] bool operator==(const MeshData&) const = default;
	};

	/// fills in every vertex's tangent frame from the way the mesh is unwrapped.
	COLBY_CORE_API void tangents(MeshData& mesh);

	/// a cube one unit on a side, centered on the origin.
	[[nodiscard]] COLBY_CORE_API MeshData cube();

	/// a square one unit on a side in the xz plane, facing up.
	[[nodiscard]] COLBY_CORE_API MeshData quad();

	/// a ball of radius a half, centered on the origin.
	[[nodiscard]] COLBY_CORE_API MeshData sphere();

	/// one entry of the mesh registry.
	using Mesh = Entry<MeshData>;

	/// every mesh the renderer can draw, addressed by MeshId.
	class Meshes {
	public:
		using const_iterator = Registry<MeshData>::const_iterator;

		/// a registry holding the null mesh and the built-in primitives.
		COLBY_CORE_API Meshes();

		/// looks a mesh up by name.
		[[nodiscard]] COLBY_CORE_API MeshId find(std::string_view name) const;

		/// registers geometry under a name, replacing whatever was there.
		COLBY_CORE_API MeshId insert(std::string_view name, MeshData data);

		/// one mesh, by handle.
		[[nodiscard]] COLBY_CORE_API const Mesh* get(MeshId id) const;

		/// which of these an identity belongs to, or nothing.
		[[nodiscard]] COLBY_CORE_API MeshId find_by_id(Id id) const;

		/// files a name against an identity, moving an entry that already has it.
		COLBY_CORE_API MeshId adopt(std::string_view name, Id id);

		/// how many meshes there are, counting the null one.
		[[nodiscard]] std::size_t size() const {
			return entries_.size();
		}

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return entries_.is_empty();
		}

		/// every mesh, in slot order, starting with the null one.
		[[nodiscard]] const_iterator begin() const {
			return entries_.begin();
		}

		/// the end of the meshes.
		[[nodiscard]] const_iterator end() const {
			return entries_.end();
		}

	private:
		Registry<MeshData> entries_;
	};

} // namespace colby::core::abi
