#include "core/abi/strew_layout.hpp"

#include "core/random.hpp"

#include <bit>
#include <cmath>
#include <limits>
#include <numbers>

namespace colby::core::abi {

	namespace {

		struct Face {
			std::uint32_t index = 0;
			std::array<Vec3, 3> corners{};
			Vec3 normal = Vec3(0.0F);
			float area = 0.0F;
		};

		struct Found {
			std::pair<std::int32_t, std::int32_t> patch;
			std::uint32_t rank = 0;
			Piece piece;
		};

		[[nodiscard]] float cosine_of(float degrees) {
			return static_cast<float>(std::cos(static_cast<double>(degrees) * 0.017453292519943295769236907684886));
		}

		[[nodiscard]] Vec3 vec3_of(const std::array<float, 3>& held) {
			return {held[0], held[1], held[2]};
		}

		[[nodiscard]] std::array<float, 3> array_of(const Vec3& held) {
			return {held.x, held.y, held.z};
		}

		[[nodiscard]] Quat quat_of(const std::array<float, 4>& held) {
			return {held[3], held[0], held[1], held[2]};
		}

		[[nodiscard]] std::array<float, 4> array_of(const Quat& held) {
			return {held.x, held.y, held.z, held.w};
		}

		[[nodiscard]] Quat rotation_arc(const Vec3& from, const Vec3& to) {
			constexpr float ONE_MINUS_EPS = 1.0F - (2.0F * FLT_EPSILON);
			const float dot = colby::core::detail::glam_dot(from, to);
			if (dot > ONE_MINUS_EPS) {
				return {1.0F, 0.0F, 0.0F, 0.0F};
			}
			if (dot < -ONE_MINUS_EPS) {
				const Vec3 axis = colby::core::detail::glam_any_orthonormal_vector(from);
				constexpr float PI = std::numbers::pi_v<float>;
				const float half = PI * 0.5F;
				const Vec3 scaled = axis * std::sin(half);
				return {std::cos(half), scaled.x, scaled.y, scaled.z};
			}
			const Vec3 across = colby::core::detail::glam_cross(from, to);
			return colby::core::detail::glam_quat_normalize(Quat(1.0F + dot, across.x, across.y, across.z));
		}

		[[nodiscard]] std::optional<std::array<Vec3, 3>> corners_of(const MeshData& mesh,
																	std::span<const std::uint32_t> triangle) {
			std::array<Vec3, 3> corners{};
			for (std::size_t slot = 0; slot < 3; ++slot) {
				if (triangle[slot] >= mesh.vertices.size()) {
					return std::nullopt;
				}
				corners[slot] = vec3_of(mesh.vertices[triangle[slot]].position);
			}
			return corners;
		}

		[[nodiscard]] std::vector<Face> faces(const MeshData& ground, float slope) {
			const float level = cosine_of(slope);
			std::vector<Face> found;
			found.reserve(ground.indices.size() / 3U);
			for (std::size_t at = 0, index = 0; at + 2 < ground.indices.size(); at += 3, ++index) {
				const std::array triangle{ground.indices[at], ground.indices[at + 1U], ground.indices[at + 2U]};
				const auto corners = corners_of(ground, triangle);
				if (!corners || index > UINT32_MAX) {
					continue;
				}
				const auto [a, b, c] = *corners;
				const Vec3 across = colby::core::detail::glam_cross(b - a, c - a);
				const float length = colby::core::detail::glam_length(across);
				if (across.y <= 0.0F || length <= 0.0F) {
					continue;
				}
				const Vec3 normal = across / length;
				if (normal.y < level) {
					continue;
				}
				found.push_back({
					.index = static_cast<std::uint32_t>(index),
					.corners = *corners,
					.normal = normal,
					.area = across.y * 0.5F,
				});
			}
			return found;
		}

		[[nodiscard]] std::uint64_t stream(std::int32_t seed, std::uint32_t index) {
			const std::uint64_t wide = static_cast<std::uint32_t>(seed);
			std::uint64_t mixed = ((wide << 32U) | index) + 0x9E3779B97F4A7C15ULL;
			mixed = (mixed ^ (mixed >> 30U)) * 0xBF58476D1CE4E5B9ULL;
			mixed = (mixed ^ (mixed >> 27U)) * 0x94D049BB133111EBULL;
			return mixed ^ (mixed >> 31U);
		}

		[[nodiscard]] std::uint64_t count_of(float whole) {
			if (!std::isfinite(whole) || whole <= 0.0F) {
				return 0;
			}
			return whole >= 18446744073709551616.0F ? UINT64_MAX : static_cast<std::uint64_t>(whole);
		}

		[[nodiscard]] std::pair<std::int32_t, std::int32_t> patch_of(const Vec3& at) {
			const auto square = [](float along) {
				const float floored = std::floor(along / PATCH);
				return std::isfinite(floored) ?
						   static_cast<std::int32_t>(colby::core::detail::rust_clamp(floored, -1.0e9F, 1.0e9F)) :
						   0;
			};
			return {square(at.x), square(at.z)};
		}

		[[nodiscard]] float between(float from, float to, float share) {
			return from + ((to - from) * share);
		}

		[[nodiscard]] Vec4 multiply_vec4(const Mat4& matrix, const Vec4& vector) {
			Vec4 held = matrix[0] * vector.x;
			held = held + matrix[1] * vector.y;
			held = held + matrix[2] * vector.z;
			held = held + matrix[3] * vector.w;
			return held;
		}

		[[nodiscard]] Mat4 multiply_mat4(const Mat4& left, const Mat4& right) {
			return {multiply_vec4(left, right[0]), multiply_vec4(left, right[1]), multiply_vec4(left, right[2]),
					multiply_vec4(left, right[3])};
		}

		[[nodiscard]] std::array<std::uint32_t, 9> piece_words(const Piece& piece) {
			std::array<std::uint32_t, 9> words{};
			for (std::size_t index = 0; index < 3; ++index) {
				words[index] = std::bit_cast<std::uint32_t>(piece.at[index]);
			}
			for (std::size_t index = 0; index < 4; ++index) {
				words[3U + index] = std::bit_cast<std::uint32_t>(piece.turn[index]);
			}
			words[7] = std::bit_cast<std::uint32_t>(piece.size);
			words[8] = std::bit_cast<std::uint32_t>(piece.shade);
			return words;
		}

		[[nodiscard]] std::uint64_t digest_pieces(const std::vector<Piece>& pieces) {
			std::uint64_t held = 0xCBF29CE484222325ULL;
			for (const Piece& piece : pieces) {
				for (const std::uint32_t word : piece_words(piece)) {
					for (unsigned shift = 0; shift < 32U; shift += 8U) {
						held = (held ^ ((word >> shift) & 0xFFU)) * 0x0100000001B3ULL;
					}
				}
			}
			return held;
		}

		enum class DrewKind : std::uint8_t {
			Kept,
			Banded,
			Masked,
		};

		struct Drew {
			DrewKind kind = DrewKind::Banded;
			Found found;
		};

		struct Laying {
			Strewing rule;
			Transform local;
			float cosine = 1.0F;
			const Mask* mask = nullptr;
			std::uint64_t drawn = 0;
			std::uint64_t masked = 0;
			std::vector<Found> found;

			[[nodiscard]] Drew copy(const Face& face, Random& random) const {
				float along = random.unit();
				float across = random.unit();
				const Vec2 yaw = random.circle();
				const float lean = random.unit();
				const Vec2 lean_way = random.circle();
				const float grown = random.unit();
				const float sunk = random.unit();
				const float dark = random.unit();
				const auto rank = static_cast<std::uint32_t>(random.draw() >> 32U);
				const float painted = random.unit();

				if (along + across > 1.0F) {
					along = 1.0F - along;
					across = 1.0F - across;
				}

				const auto [first, second, third] = face.corners;
				const Vec3 point = first + (second - first) * along + (third - first) * across;
				if (point.y < rule.band[0] || point.y > rule.band[1]) {
					return {.kind = DrewKind::Banded, .found = {}};
				}
				if (mask != nullptr && painted >= mask->at(point.x, point.z)) {
					return {.kind = DrewKind::Masked, .found = {}};
				}

				const Vec3 up = Vec3(0.0F, 1.0F, 0.0F) * (1.0F - rule.align) + face.normal * rule.align;
				const Quat aligned = rotation_arc(Vec3(0.0F, 1.0F, 0.0F),
												  colby::core::detail::glam_normalize_or(up, Vec3(0.0F, 1.0F, 0.0F)));
				const float height = between(1.0F, cosine, lean);
				const float out = std::sqrt(colby::core::detail::rust_max(1.0F - (height * height), 0.0F));
				const Vec3 leaned_axis(out * lean_way.x, height, out * lean_way.y);
				const Quat leaned =
					rotation_arc(Vec3(0.0F, 1.0F, 0.0F),
								 colby::core::detail::glam_normalize_or(leaned_axis, Vec3(0.0F, 1.0F, 0.0F)));
				const Quat turned = rule.does_turn() ?
										colby::core::detail::glam_quat_normalize(Quat(yaw.x, 0.0F, yaw.y, 0.0F)) :
										Quat(1.0F, 0.0F, 0.0F, 0.0F);
				const Quat standing = colby::core::detail::glam_quat_mul(aligned, leaned);
				const Quat turn = colby::core::detail::glam_quat_mul(
					colby::core::detail::glam_quat_mul(standing, turned), local.rotation);
				const float sink = between(rule.sink[0], rule.sink[1], sunk);
				const Vec3 at =
					point - colby::core::detail::glam_quat_mul_vec3(standing, Vec3(0.0F, 1.0F, 0.0F)) * sink;

				Piece piece;
				piece.at = array_of(at);
				piece.turn = array_of(turn);
				piece.size = between(rule.size[0], rule.size[1], grown);
				piece.shade = between(1.0F, 1.0F - rule.shade, dark);
				return {.kind = DrewKind::Kept, .found = {.patch = patch_of(at), .rank = rank, .piece = piece}};
			}

			void face(const Face& face, float density) {
				Random random(stream(rule.seed, face.index));
				const float expected = density * face.area;
				const float whole = std::floor(expected);
				const bool more = random.chance(colby::core::threshold(expected - whole));
				const std::uint64_t count = count_of(whole) + static_cast<std::uint64_t>(more ? 1 : 0);
				for (std::uint64_t index = 0; index < count; ++index) {
					if (found.size() >= MOST) {
						return;
					}
					drawn = drawn == UINT64_MAX ? UINT64_MAX : drawn + 1U;
					const Drew drew = copy(face, random);
					if (drew.kind == DrewKind::Kept) {
						found.push_back(drew.found);
					} else if (drew.kind == DrewKind::Masked) {
						masked = masked == UINT64_MAX ? UINT64_MAX : masked + 1U;
					}
				}
			}
		};

		[[nodiscard]] std::pair<std::vector<Piece>, std::vector<Patch>>
		patched(std::vector<Found> found, const Vec3& held, std::pair<Vec3, Vec3> bounds) {
			std::ranges::stable_sort(found, [](const Found& one, const Found& two) {
				if (one.patch.second != two.patch.second) {
					return one.patch.second < two.patch.second;
				}
				if (one.patch.first != two.patch.first) {
					return one.patch.first < two.patch.first;
				}
				return one.rank < two.rank;
			});

			std::vector<Piece> pieces;
			std::vector<Patch> patches;
			pieces.reserve(found.size());
			const Vec3 center = (bounds.first + bounds.second) * 0.5F;
			const Vec3 half = (bounds.second - bounds.first) * 0.5F;
			const float widest = colby::core::detail::glam_max_element(colby::core::detail::glam_abs(held));
			std::optional<std::pair<std::int32_t, std::int32_t>> last;

			for (const Found& one : found) {
				if (pieces.size() > UINT32_MAX) {
					break;
				}
				const auto at = static_cast<std::uint32_t>(pieces.size());
				const Transform transform = one.piece.transform(held);
				const Mat3 turned =
					colby::core::detail::glam_mat3_mul(colby::core::detail::glam_mat3_from_quat(transform.rotation),
													   colby::core::detail::glam_mat3_from_diagonal(transform.scale));
				const Vec3 middle = transform.position + colby::core::detail::glam_mat3_mul_vec3(turned, center);
				const Mat3 absolute(colby::core::detail::glam_abs(turned[0]), colby::core::detail::glam_abs(turned[1]),
									colby::core::detail::glam_abs(turned[2]));
				const Vec3 reach =
					colby::core::detail::glam_mat3_mul_vec3(absolute, colby::core::detail::glam_abs(half));
				const Vec3 low = middle - reach;
				const Vec3 high = middle + reach;
				const float largest = std::abs(one.piece.size) * widest;

				if (!patches.empty() && last == one.patch) {
					Patch& patch = patches.back();
					patch.count = patch.count == UINT32_MAX ? UINT32_MAX : patch.count + 1U;
					patch.low = array_of(colby::core::detail::glam_min(vec3_of(patch.low), low));
					patch.high = array_of(colby::core::detail::glam_max(vec3_of(patch.high), high));
					patch.largest = colby::core::detail::rust_max(patch.largest, largest);
				} else {
					patches.push_back(
						{.first = at, .count = 1U, .low = array_of(low), .high = array_of(high), .largest = largest});
				}
				last = one.patch;
				pieces.push_back(one.piece);
			}
			return {pieces, patches};
		}

	} // namespace

	Transform Piece::transform(const Vec3& held) const {
		return {.position = vec3_of(at), .rotation = quat_of(turn), .scale = held * size};
	}

	Laid lay_out(const MeshData& ground, const Strewing& input, const Transform& local, std::pair<Vec3, Vec3> bounds,
				 const Mask* mask) {
		const Strewing rule = input.sane();
		const std::vector<Face> ground_faces = faces(ground, rule.slope);
		double asked = 0.0;
		for (const Face& face : ground_faces) {
			asked += static_cast<double>(face.area) * static_cast<double>(rule.density);
		}
		constexpr auto most = static_cast<double>(MOST);
		const bool thinned = asked > most;
		const float density =
			thinned ? static_cast<float>(static_cast<double>(rule.density) * most * 0.99 / asked) : rule.density;

		Laying laying{.rule = rule, .local = local, .cosine = cosine_of(rule.tilt), .mask = mask, .found = {}};
		for (const Face& face : ground_faces) {
			if (laying.found.size() >= MOST) {
				break;
			}
			laying.face(face, density);
		}

		auto [pieces, patches] = patched(std::move(laying.found), local.scale, bounds);
		const std::uint64_t digest = digest_pieces(pieces);
		return {
			.pieces = std::move(pieces),
			.patches = std::move(patches),
			.drawn = laying.drawn,
			.masked = laying.masked,
			.thinned = thinned,
			.digest = digest,
		};
	}

	MeshData solid(const Laid& laid, const MeshData& mesh, const Transform& local) {
		const Mat4 inverse = colby::core::detail::glam_mat4_inverse(local.matrix());
		if (laid.pieces.empty() || !colby::core::detail::glam_mat4_is_finite(inverse)) {
			return {};
		}

		const std::vector<std::uint32_t>& indices = mesh.levels.empty() ? mesh.indices : mesh.levels.back().indices;
		MeshData out;
		const auto saturated = [](std::size_t one, std::size_t two) {
			return one != 0U && two > SIZE_MAX / one ? SIZE_MAX : one * two;
		};
		out.vertices.reserve(saturated(mesh.vertices.size(), laid.pieces.size()));
		out.indices.reserve(saturated(indices.size(), laid.pieces.size()));
		for (const Piece& piece : laid.pieces) {
			if (out.vertices.size() > UINT32_MAX) {
				break;
			}
			const auto first = static_cast<std::uint32_t>(out.vertices.size());
			const Mat4 placed = multiply_mat4(inverse, piece.transform(local.scale).matrix());
			for (const MeshVertex& vertex : mesh.vertices) {
				const Vec3 at = colby::core::detail::glam_mat4_transform_point3(placed, vec3_of(vertex.position));
				out.vertices.emplace_back(at, Vec3(0.0F, 1.0F, 0.0F), Vec2(0.0F));
			}
			for (const std::uint32_t index : indices) {
				out.indices.push_back(index > UINT32_MAX - first ? UINT32_MAX : first + index);
			}
		}
		return out;
	}

} // namespace colby::core::abi
