#include "engine/scene_capture.hpp"
#include "engine/decal.hpp"

#include "core/half.hpp"

#include "bake/atlas.hpp"

#include "core/abi/terrain.hpp"

#include "engine/gpu.hpp"
#include "engine/vma_raii.hpp"
#include "engine/vulkan_util.hpp"

#include <vk_mem_alloc.h>

#include <array>
#include <cmath>
#include <cstring>
#include <numbers>
#include <vector>

namespace colby::engine {
	namespace {
		using core::Quat;
		using core::Vec2;
		using core::Vec3;
		using core::abi::Blend;
		using core::abi::Bone;
		using core::abi::Material;
		using core::abi::MaterialId;
		using core::abi::MeshData;
		using core::abi::MeshId;
		using core::abi::SkeletonData;
		using core::abi::SkinVertex;
		using core::abi::Texel;
		using core::abi::TextureData;
		using core::abi::Transform;

		/// a 4x4 checkerboard of two colors in srgb, alpha everywhere one.
		[[nodiscard]] TextureData checker_texture() {
			TextureData held;
			held.width = 4;
			held.height = 4;
			held.faces = 1;
			held.texel = Texel::Rgba8Srgb;
			held.levels.clear();
			held.levels.emplace_back();
			held.levels.front().reserve(static_cast<std::size_t>(4) * 4 * 4);
			for (std::uint32_t row = 0; row < 4; ++row) {
				for (std::uint32_t column = 0; column < 4; ++column) {
					const std::array<std::uint8_t, 4> texel = (row + column) % 2 == 0 ?
																  std::array<std::uint8_t, 4>{0xE8, 0xD8, 0xB0, 0xFF} :
																  std::array<std::uint8_t, 4>{0x30, 0x40, 0xA0, 0xFF};
					held.levels.front().insert(held.levels.front().end(), texel.begin(), texel.end());
				}
			}
			return held;
		}

		/// the checkerboard with every other texel fully transparent.
		[[nodiscard]] TextureData cutout_texture() {
			TextureData held = checker_texture();
			for (std::size_t index = 0; index < held.levels[0].size(); ++index) {
				if (index % 4 == 3 && ((index / 4) + ((index / 4) / 4)) % 2 == 1) {
					held.levels[0][index] = 0;
				}
			}
			return held;
		}

		/// a 4x4 striped translucent texture: color and alpha both vary per texel.
		[[nodiscard]] TextureData alpha_texture() {
			TextureData held;
			held.width = 4;
			held.height = 4;
			held.faces = 1;
			held.texel = Texel::Rgba8Srgb;
			held.levels.clear();
			auto& bytes = held.levels.emplace_back();
			for (std::uint32_t row = 0; row < 4; ++row) {
				for (std::uint32_t column = 0; column < 4; ++column) {
					bytes.insert(bytes.end(), {
												  static_cast<std::uint8_t>(0xC0U + ((row * 13U) % 32U)),
												  static_cast<std::uint8_t>(0x50U + ((column * 23U) % 80U)),
												  static_cast<std::uint8_t>(0x30U + (((row + column) * 17U) % 70U)),
												  static_cast<std::uint8_t>((row + column) % 2U == 0U ? 112U : 224U),
											  });
				}
			}
			return held;
		}

		/// the deterministic decal texture of the golden harness, mips independently marked.
		[[nodiscard]] TextureData decal_texture(std::uint32_t width, std::uint32_t height, bool normals) {
			TextureData held;
			held.width = width;
			held.height = height;
			held.faces = 1;
			held.texel = normals ? Texel::Rgba8Unorm : Texel::Rgba8Srgb;
			held.levels.clear();
			for (std::uint32_t level = 0; level < TextureData::full_chain(width, height); ++level) {
				const std::uint32_t across = std::max(1U, width >> level);
				const std::uint32_t down = std::max(1U, height >> level);
				auto& bytes = held.levels.emplace_back();
				for (std::uint32_t y = 0; y < down; ++y) {
					for (std::uint32_t x = 0; x < across; ++x) {
						if (normals) {
							bytes.insert(bytes.end(), {
														  static_cast<std::uint8_t>(128U + ((x + (level * 3U)) % 25U)),
														  static_cast<std::uint8_t>(128U + ((y + (level * 5U)) % 21U)),
														  220,
														  255,
													  });
						} else {
							bytes.insert(bytes.end(),
										 {
											 static_cast<std::uint8_t>(((x * 5U) + (level * 17U)) % 256U),
											 static_cast<std::uint8_t>(((y * 9U) + (level * 29U)) % 256U),
											 static_cast<std::uint8_t>(((x * 3U) + (y * 7U) + (level * 11U)) % 256U),
											 static_cast<std::uint8_t>((x + y) % 5U == 0U ? 160U : 255U),
										 });
						}
					}
				}
			}
			return held;
		}

		[[nodiscard]] Quat multiply(const Quat& one, const Quat& two) {
			return one * two;
		}

		/// glam's `Quat::from_rotation_y`, with glm's w,x,y,z constructor order.
		[[nodiscard]] Quat rotation_y(float angle) {
			const float half = angle * 0.5F;
			return {std::cos(half), 0.0F, std::sin(half), 0.0F};
		}

		/// glam's `Quat::from_rotation_x`, with glm's w,x,y,z constructor order.
		[[nodiscard]] Quat rotation_x(float angle) {
			const float half = angle * 0.5F;
			return {std::cos(half), std::sin(half), 0.0F, 0.0F};
		}

		/// where a shape of this scale rests on the floor, with rust's mul_add rounding.
		[[nodiscard]] float rest(float scale) {
			return std::fma(scale, 0.5F, -0.5F);
		}

		void place(SceneDescription& scene, MeshId mesh, MaterialId material, const Vec3& position, float scale,
				   bool flat, const Vec3& tint, bool rotate = false, float rotation = 0.0F) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.scale = Vec3(scale, flat ? 1.0F : scale, scale);
			if (rotate) {
				transform.rotation = rotation_y(rotation);
			}
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(mesh, material, tint),
				.transform = transform,
				.hidden = false,
			});
		}
		/// the two-cube skinning fixture: left rigid on bone zero, right on bone one.
		[[nodiscard]] MeshData skin_bar() {
			MeshData data;
			const std::array<SkinVertex, 2> pulls{
				SkinVertex::rigid(0),
				SkinVertex{.bones = {0, 5, 0, 0}, .weights = {128, 127, 0, 0}},
			};
			for (std::size_t piece_index = 0; piece_index < 2; ++piece_index) {
				MeshData piece = core::abi::cube();
				const auto base = static_cast<std::uint32_t>(data.vertices.size());
				for (auto& vertex : piece.vertices) {
					vertex.position[0] += piece_index == 0 ? 0.0F : 2.0F;
				}
				for (const std::uint32_t index : piece.indices) {
					data.indices.push_back(index + base);
				}
				data.skin.insert(data.skin.end(), piece.vertices.size(), pulls[piece_index]);
				data.vertices.insert(data.vertices.end(), piece.vertices.begin(), piece.vertices.end());
			}
			return data;
		}

		constexpr std::array<std::uint8_t, 2> HQ{0x00, 0x34};
		constexpr std::array<std::uint8_t, 2> HH{0x00, 0x38};
		constexpr std::array<std::uint8_t, 2> HT{0x00, 0x3A};
		constexpr std::array<std::uint8_t, 2> H1{0x00, 0x3C};

		void half_at(std::vector<std::uint8_t>& bytes, std::size_t at, const std::array<std::uint8_t, 2>& half) {
			bytes[at] = half[0];
			bytes[at + 1] = half[1];
		}

		void paint_lightmap(TextureData& data, const bake::Atlas& atlas,
							const std::vector<std::pair<std::size_t, bake::Rect>>& rects) {
			data.width = atlas.width;
			data.height = atlas.height;
			data.faces = 1;
			data.texel = Texel::Rgba16Float;
			data.levels.clear();
			data.levels.emplace_back(static_cast<std::size_t>(atlas.width) * atlas.height * 8U, 0);
			for (std::size_t index = 0; index < rects.size(); ++index) {
				const bake::Rect rect = rects[index].second;
				for (std::uint32_t y = 0; y < rect.height; ++y) {
					for (std::uint32_t x = 0; x < rect.width; ++x) {
						const std::size_t at =
							((static_cast<std::size_t>(rect.top + y) * atlas.width) + rect.left + x) * 8U;
						half_at(data.levels[0], at, x * 2U >= rect.width ? HT : HQ);
						half_at(data.levels[0], at + 2U, y * 2U >= rect.height ? HT : HQ);
						std::array<std::uint8_t, 2> shade = HQ;
						if (index % 3U == 0U) {
							shade = H1;
						} else if (index % 3U == 1U) {
							shade = HH;
						}
						half_at(data.levels[0], at + 4U, shade);
						half_at(data.levels[0], at + 6U, H1);
					}
				}
			}
		}

		[[nodiscard]] bool bake_scene_shown(const SceneDescription& scene, core::abi::EntityId id) {
			if (id.is_none() || id.slot() >= scene.entities.size()) {
				return false;
			}
			core::abi::EntityId at = id;
			for (std::size_t depth = 0; depth < core::abi::MAX_ENTITIES; ++depth) {
				if (at.is_none()) {
					return true;
				}
				if (at.slot() >= scene.entities.size()) {
					return true;
				}
				if (scene.entities[at.slot()].hidden) {
					return false;
				}
				at = scene.entities[at.slot()].parent;
			}
			return true;
		}

		[[nodiscard]] bool bake_scene_still(const SceneDescription& scene, core::abi::EntityId id) {
			core::abi::EntityId at = id;
			for (std::size_t depth = 0; depth < core::abi::MAX_ENTITIES; ++depth) {
				if (at.is_none()) {
					return true;
				}
				if (at.slot() < scene.entities.size() && scene.entities[at.slot()].moving) {
					return false;
				}
				at = at.slot() < scene.entities.size() ? scene.entities[at.slot()].parent : core::abi::EntityId::NONE;
			}
			return true;
		}

		[[nodiscard]] core::abi::Transform bake_scene_placed(const SceneDescription& scene, std::size_t index) {
			core::abi::Transform placed = scene.entities[index].transform;
			core::abi::EntityId above = scene.entities[index].parent;
			for (std::size_t depth = 0; depth < core::abi::MAX_ENTITIES; ++depth) {
				if (above.is_none() || above.slot() >= scene.entities.size()) {
					break;
				}
				placed = scene.entities[above.slot()].transform.then(placed);
				above = scene.entities[above.slot()].parent;
			}
			return placed;
		}

		bool bake_places(SceneDescription& scene) {
			bake::AtlasScene gathered;
			std::vector<std::size_t> owners;
			for (std::size_t entity_index = 0; entity_index < scene.entities.size(); ++entity_index) {
				const SceneEntity& entity = scene.entities[entity_index];
				const core::abi::EntityId id = entity.id.is_some() ?
												   entity.id :
												   core::abi::EntityId::at(static_cast<std::uint32_t>(entity_index), 1);
				if (!bake_scene_shown(scene, id) || entity.renderable.pose.is_some() || entity.baking.is_skipped() ||
					entity.strewing.does_strew() || !bake_scene_still(scene, id)) {
					continue;
				}
				const auto* mesh_entry = scene.meshes.get(entity.renderable.mesh);
				const MeshData* mesh = mesh_entry == nullptr ? nullptr : &mesh_entry->value();
				if (mesh == nullptr || mesh->indices.empty()) {
					continue;
				}
				const Material* held = scene.materials.get(entity.renderable.material);
				const Material material = held == nullptr ? Material::DEFAULT : *held;
				if (material.blend == Blend::Alpha) {
					continue;
				}
				const auto base = static_cast<std::uint32_t>(gathered.corners.size());
				const auto first = static_cast<std::uint32_t>(gathered.triangles.size());
				const core::Mat4 matrix = bake_scene_placed(scene, entity_index).matrix();
				for (std::size_t vertex = 0; vertex < mesh->vertices.size(); ++vertex) {
					core::Vec2 uv2(0.0F);
					if (vertex < mesh->paint.size()) {
						uv2 = core::Vec2(mesh->paint[vertex].uv2[0], mesh->paint[vertex].uv2[1]);
					}
					const auto position = mesh->vertices[vertex].position;
					gathered.corners.push_back(bake::AtlasCorner{
						.position = core::detail::glam_mat4_transform_point3(
							matrix, Vec3(position[0], position[1], position[2])),
						.uv2 = uv2,
					});
				}
				const core::abi::Transform placed_transform = bake_scene_placed(scene, entity_index);
				const bool mirrored =
					placed_transform.scale.x * placed_transform.scale.y * placed_transform.scale.z < 0.0F;
				for (std::size_t at = 0; at + 2 < mesh->indices.size(); at += 3) {
					const std::uint32_t one = mesh->indices[at];
					const std::uint32_t two = mesh->indices[at + 1];
					const std::uint32_t three = mesh->indices[at + 2];
					if (one < mesh->vertices.size() && two < mesh->vertices.size() && three < mesh->vertices.size()) {
						gathered.triangles.push_back(
							{base + one, base + (mirrored ? three : two), base + (mirrored ? two : three)});
					}
				}
				gathered.pieces.push_back(bake::AtlasPiece{
					.unlit = material.unlit,
					.sheet = mesh->sheet,
					.first = first,
					.count = static_cast<std::uint32_t>(gathered.triangles.size()) - first,
				});
				owners.push_back(entity_index);
			}
			auto atlas = bake::Atlas::of(gathered, core::unwrap::TEXELS);
			if (!atlas) {
				return false;
			}
			std::vector<std::pair<std::size_t, bake::Rect>> rects;
			for (std::uint32_t piece = 0; piece < gathered.pieces.size(); ++piece) {
				if (const auto rect = atlas->place(piece)) {
					SceneEntity& entity = scene.entities[owners[piece]];
					entity.baking.left = static_cast<std::int32_t>(rect->left);
					entity.baking.top = static_cast<std::int32_t>(rect->top);
					entity.baking.width = static_cast<std::int32_t>(rect->width);
					entity.baking.height = static_cast<std::int32_t>(rect->height);
					rects.emplace_back(piece, *rect);
				}
			}
			TextureData picture;
			paint_lightmap(picture, *atlas, rects);
			scene.lightmap = scene.textures.insert("test/lightmap", picture);
			return true;
		}

	} // namespace

	SceneDescription golden_scene_description() {
		SceneDescription scene;
		scene.cover = false;
		scene.light = Vec3(-0.5F, -1.0F, -0.35F);
		scene.ambient = Vec3(0.22F);
		scene.clear = Vec3(0.04F, 0.05F, 0.07F);
		scene.camera.position = Vec3(4.0F, 4.0F, 7.0F);
		scene.camera.target = Vec3(0.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 0.9F;
		scene.camera.near = 0.1F;
		scene.camera.far = 200.0F;

		const auto checker = scene.textures.insert("checker", checker_texture());
		const auto cutout = scene.textures.insert("cutout", cutout_texture());
		std::vector<MaterialId> ids;
		const auto material = [](const Vec3& color, float metallic, float roughness) {
			Material held = Material::DEFAULT;
			held.base_color = color;
			held.metallic = metallic;
			held.roughness = roughness;
			return held;
		};
		ids.push_back(scene.materials.insert("floor", material(Vec3(0.16F, 0.17F, 0.20F), 0.0F, 0.9F)));
		ids.push_back(scene.materials.insert("smooth_red", material(Vec3(0.8F, 0.15F, 0.1F), 0.0F, 0.1F)));
		ids.push_back(scene.materials.insert("mid_green", material(Vec3(0.15F, 0.6F, 0.2F), 0.0F, 0.5F)));
		ids.push_back(scene.materials.insert("rough_blue", material(Vec3(0.2F, 0.3F, 0.8F), 0.0F, 0.9F)));
		ids.push_back(scene.materials.insert("gold", material(Vec3(0.9F, 0.7F, 0.25F), 1.0F, 0.15F)));
		ids.push_back(scene.materials.insert("steel", material(Vec3(0.75F, 0.78F, 0.82F), 1.0F, 0.5F)));
		Material checkered = Material::DEFAULT;
		checkered.roughness = 0.5F;
		checkered.uv_scale = Vec2(2.0F);
		ids.push_back(scene.materials.insert("checker", checkered));
		Material masked = Material::DEFAULT;
		masked.roughness = 0.6F;
		masked.blend = Blend::Mask;
		ids.push_back(scene.materials.insert("cutout", masked));
		Material emissive = Material::DEFAULT;
		emissive.base_color = Vec3(0.05F, 0.05F, 0.06F);
		emissive.roughness = 0.8F;
		emissive.emissive = Vec3(1.0F, 0.6F, 0.2F);
		emissive.emissive_strength = 3.0F;
		ids.push_back(scene.materials.insert("emissive", emissive));
		if (Material* held = scene.materials.get_mut(ids[6])) {
			held->albedo = checker;
		}
		if (Material* held = scene.materials.get_mut(ids[7])) {
			held->albedo = cutout;
		}

		const Vec3 one(1.0F);
		place(scene, MeshId::QUAD, ids[0], Vec3(0.0F, -0.5F, 0.0F), 14.0F, true, one);
		place(scene, MeshId::CUBE, ids[1], Vec3(-2.6F, rest(0.8F), -1.2F), 0.8F, false, one);
		place(scene, MeshId::CUBE, ids[2], Vec3(-0.9F, rest(0.8F), -1.2F), 0.8F, false, one);
		place(scene, MeshId::CUBE, ids[3], Vec3(0.8F, rest(0.8F), -1.2F), 0.8F, false, Vec3(1.0F, 0.9F, 0.85F));
		place(scene, MeshId::SPHERE, ids[4], Vec3(2.5F, rest(0.8F), -1.0F), 0.8F, false, one);
		place(scene, MeshId::SPHERE, ids[5], Vec3(-1.8F, rest(0.7F), 1.0F), 0.7F, false, one);
		place(scene, MeshId::CUBE, ids[6], Vec3(0.2F, rest(0.8F), 1.2F), 0.8F, false, one, true, 0.6F);
		place(scene, MeshId::CUBE, ids[7], Vec3(2.2F, rest(0.8F), 1.4F), 0.8F, false, one);
		place(scene, MeshId::CUBE, ids[8], Vec3(-0.6F, rest(0.35F), 2.6F), 0.35F, false, one, true, 0.4F);
		return scene;
	}

	SceneDescription shadow_scene_description() {
		SceneDescription scene = golden_scene_description();
		scene.shadows = true;
		Transform transform = Transform::IDENTITY;
		transform.position = Vec3(0.0F, 0.4F, 0.15F);
		transform.scale = Vec3(0.35F, 1.8F, 0.35F);
		scene.entities.push_back(SceneEntity{
			.renderable = core::abi::Renderable::of(MeshId::CUBE, scene.materials.find("smooth_red"), Vec3(1.0F)),
			.transform = transform,
			.hidden = false,
		});
		return scene;
	}

	SceneDescription lamp_scene_description() {
		using core::abi::Light;

		SceneDescription scene = golden_scene_description();
		scene.shadows = true;
		scene.light = Vec3(0.0F, 1.0F, 0.0F);
		scene.ambient = Vec3(0.03F);
		scene.clear = Vec3(0.0F);

		Transform point_transform = Transform::IDENTITY;
		point_transform.position = Vec3(0.1F, 1.0F, 0.6F);
		scene.entities.push_back(SceneEntity{
			.renderable = core::abi::Renderable::NOTHING,
			.transform = point_transform,
			.hidden = false,
			.light = Light::point(Vec3(1.0F, 0.72F, 0.42F), 6.0F, 5.0F),
		});

		Transform spot_transform = Transform::IDENTITY;
		spot_transform.position = Vec3(2.8F, 2.8F, 3.4F);
		spot_transform.rotation = rotation_x(-0.75F);
		scene.entities.push_back(SceneEntity{
			.renderable = core::abi::Renderable::NOTHING,
			.transform = spot_transform,
			.hidden = false,
			.light = Light::spot(Vec3(0.35F, 0.62F, 1.0F), 14.0F, 7.0F, 0.18F, 0.55F),
		});

		Transform fill_transform = Transform::IDENTITY;
		fill_transform.position = Vec3(-3.0F, 1.2F, 2.8F);
		Light fill = Light::point(Vec3(0.42F, 0.58F, 1.0F), 2.5F, 4.0F);
		fill.shadow = false;
		scene.entities.push_back(SceneEntity{
			.renderable = core::abi::Renderable::NOTHING,
			.transform = fill_transform,
			.hidden = false,
			.light = fill,
		});
		return scene;
	}

	SceneDescription ssao_scene_description() {
		SceneDescription scene = golden_scene_description();
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		return scene;
	}

	SceneDescription ssr_scene_description() {
		SceneDescription scene;
		scene.reflections = true;
		scene.reflection_strength = 1.0F;
		scene.camera.position = Vec3(0.0F, 1.2F, 4.0F);
		scene.camera.target = Vec3(0.0F, 0.8F, -3.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.light = Vec3(0.0F, 1.0F, 0.0F);
		scene.ambient = Vec3(0.8F);
		scene.clear = Vec3(0.0F);

		Material mirror = Material::DEFAULT;
		mirror.metallic = 1.0F;
		mirror.roughness = 0.045F;
		const auto mirror_id = scene.materials.insert("test/mirror_floor", mirror);
		Material rough = Material::DEFAULT;
		rough.roughness = 0.9F;
		const auto rough_id = scene.materials.insert("test/rough_floor", rough);
		Material wall = Material::DEFAULT;
		wall.roughness = 0.8F;
		const auto wall_id = scene.materials.insert("test/wall", wall);
		const std::array parts{
			std::tuple{mirror_id, Vec3(-10.0F, -0.5F, 0.0F), Vec3(20.0F, 1.0F, 40.0F), Vec3(0.3F)},
			std::tuple{rough_id, Vec3(10.0F, -0.5F, 0.0F), Vec3(20.0F, 1.0F, 40.0F), Vec3(0.3F)},
			std::tuple{wall_id, Vec3(0.0F, 2.5F, -3.25F), Vec3(16.0F, 5.0F, 0.5F), Vec3(0.8F, 0.35F, 0.2F)},
		};
		for (const auto& [material, position, scale, tint] : parts) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.scale = scale;
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(MeshId::CUBE, material, tint),
				.transform = transform,
				.hidden = false,
			});
		}
		return scene;
	}

	SceneDescription decal_scene_description() {
		SceneDescription scene = golden_scene_description();
		scene.camera.position = Vec3(0.0F, 5.2F, 6.4F);
		scene.camera.target = Vec3(0.0F, -0.35F, 0.0F);
		scene.camera.fov_y = 0.8F;
		scene.ambient = Vec3(0.24F);
		scene.clear = Vec3(0.03F, 0.04F, 0.055F);
		if (scene.entities.size() > 1) {
			scene.entities.erase(scene.entities.begin() + 1, scene.entities.end());
		}

		Material receiver_material = Material::DEFAULT;
		receiver_material.base_color = Vec3(0.42F, 0.46F, 0.50F);
		receiver_material.roughness = 0.72F;
		const auto receiver = scene.materials.insert("test/decal_receiver", receiver_material);
		const auto add_mesh = [&](const Vec3& position, const Quat& rotation, float scale, bool takes) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.rotation = rotation;
			transform.scale = Vec3(scale);
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(MeshId::CUBE, receiver, Vec3(1.0F)),
				.transform = transform,
				.hidden = false,
				.takes_decals = takes,
			});
		};
		add_mesh(Vec3(-0.75F, 0.1F, 0.15F), rotation_y(0.2F), 1.2F, true);
		add_mesh(Vec3(2.0F, 0.0F, 0.35F), Quat(1.0F, 0.0F, 0.0F, 0.0F), 1.0F, false);

		const auto color_texture = scene.textures.insert("test/decal_color", decal_texture(64, 32, false));
		const auto normal_texture = scene.textures.insert("test/decal_normal", decal_texture(32, 32, true));
		Material textured = Material::DEFAULT;
		textured.albedo = color_texture;
		textured.normal = normal_texture;
		textured.base_color = Vec3(0.95F, 0.9F, 0.82F);
		textured.opacity = 0.88F;
		textured.metallic = 0.15F;
		textured.roughness = 0.32F;
		const auto textured_id = scene.materials.insert("test/decal_textured", textured);
		Material red = Material::DEFAULT;
		red.base_color = Vec3(1.0F, 0.08F, 0.04F);
		red.opacity = 0.72F;
		red.metallic = 0.7F;
		red.roughness = 0.18F;
		const auto red_id = scene.materials.insert("test/decal_red", red);
		Material blue = Material::DEFAULT;
		blue.base_color = Vec3(0.05F, 0.25F, 1.0F);
		blue.opacity = 0.82F;
		blue.roughness = 0.42F;
		const auto blue_id = scene.materials.insert("test/decal_blue", blue);

		const auto thrown = [&](const Vec3& position, const Quat& rotation, const Vec3& scale, MaterialId material,
								const Vec3& tint, std::uint32_t order, float fade) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.rotation = rotation;
			transform.scale = scale;
			core::abi::Renderable renderable = core::abi::Renderable::NOTHING;
			renderable.material = material;
			renderable.color = tint;
			core::abi::Decal decal = core::abi::Decal::BOX;
			decal.order = static_cast<std::int32_t>(order);
			decal.fade = fade;
			scene.entities.push_back(SceneEntity{
				.renderable = renderable,
				.transform = transform,
				.hidden = false,
				.decal = decal,
			});
		};
		constexpr float pi = std::numbers::pi_v<float>;
		thrown(Vec3(-0.35F, -0.48F, 0.15F), rotation_x((-pi / 2.0F) + 0.16F), Vec3(4.4F, 3.0F, 1.2F), textured_id,
			   Vec3(1.0F, 0.92F, 0.86F), 0, 0.22F);
		thrown(Vec3(-0.15F, -0.44F, 0.25F), rotation_x(-pi / 2.0F), Vec3(2.0F, 1.7F, 1.1F), red_id,
			   Vec3(1.0F, 0.75F, 0.7F), 2, 0.1F);
		thrown(Vec3(1.0F, -0.05F, 0.25F), multiply(rotation_x(-1.05F), rotation_y(-0.35F)), Vec3(2.2F, 2.0F, 1.5F),
			   blue_id, Vec3(0.8F, 0.9F, 1.0F), 1, 0.0F);
		return scene;
	}

	SceneDescription haze_scene_description() {
		SceneDescription scene = lamp_scene_description();
		scene.haze = 0.08F;
		scene.light = Vec3(-0.5F, -1.0F, -0.35F);
		// the shared lamp scene's narrow hard-edged cone is deliberately broadened
		// here: the volumetric average is nonlinear at beam edges, and this harness
		// exercises the same cone/shadow path without depending on a knife-edge.
		for (SceneEntity& entity : scene.entities) {
			if (entity.light.kind == core::abi::LightKind::Spot) {
				entity.transform.position = Vec3(5.477F, 5.477F, 9.583F);
				entity.light.intensity = 4.0F;
				entity.light.range = 12.0F;
				entity.light.inner = 0.55F;
				entity.light.outer = 1.2F;
			}
			if (entity.light.kind == core::abi::LightKind::Point && entity.light.shadow) {
				entity.transform.position = Vec3(5.477F, 5.477F, 9.583F);
				entity.light.intensity = 5.0F;
				entity.light.range = 15.0F;
			}
			if (entity.light.kind == core::abi::LightKind::Point && !entity.light.shadow) {
				entity.transform.position = Vec3(5.8F, 4.7F, 9.0F);
				entity.light.intensity = 0.3F;
				entity.light.range = 10.0F;
			}
		}
		return scene;
	}

	SceneDescription focus_scene_description() {
		SceneDescription scene = golden_scene_description();
		scene.camera.focus = 9.0F;
		scene.camera.focus_range = 1.2F;
		scene.camera.blur = 24.0F;
		return scene;
	}

	SceneDescription skin_scene_description() {
		SceneDescription scene;
		scene.clear = Vec3(0.0F, 0.0F, 0.2F);
		scene.ambient = Vec3(0.0F);
		scene.light = Vec3(0.0F, 0.0F, -1.0F);
		scene.camera.position = Vec3(0.0F, 0.0F, 5.0F);
		scene.camera.target = Vec3(0.0F);
		scene.camera.fov_y = 0.9F;
		const MeshId mesh = scene.meshes.insert("bar", skin_bar());
		SkeletonData elbow;
		Bone root;
		root.name = "root";
		elbow.bones.push_back(root);
		Bone arm;
		arm.name = "arm";
		arm.parent = 0;
		arm.inverse_bind = core::Mat4(core::Vec4(1.0F, 0.0F, 0.0F, 0.0F), core::Vec4(0.0F, 1.0F, 0.0F, 0.0F),
									  core::Vec4(0.0F, 0.0F, 1.0F, 0.0F), core::Vec4(-1.0F, 0.0F, 0.0F, 1.0F));
		arm.rest = Transform::at(Vec3(1.0F, 0.0F, 0.0F));
		elbow.bones.push_back(arm);
		const auto skeleton = scene.skeleton_storage.insert("rig", elbow);
		const auto pose =
			scene.pose_storage.spawn(core::abi::Pose::resting(skeleton, scene.skeleton_storage.bones(skeleton)));
		if (core::abi::Pose* held = scene.pose_storage.get_mut(pose)) {
			Transform bent = Transform::at(Vec3(1.0F, 0.0F, 0.0F));
			const float half = std::numbers::sqrt2_v<float> * 0.5F;
			bent.rotation = Quat(half, 0.0F, 0.0F, half);
			held->set(1, bent);
		}
		scene.pose_tables = true;
		SceneEntity entity;
		entity.transform = Transform::at(Vec3(-1.0F, -0.5F, 0.0F));
		entity.renderable = core::abi::Renderable::create(mesh, Vec3(0.9F, 0.7F, 0.2F)).posed(pose);
		scene.entities.push_back(entity);

		Material masked = Material::DEFAULT;
		masked.blend = Blend::Mask;
		const MaterialId masked_id = scene.materials.insert("skin/masked", masked);
		SceneEntity cutout;
		cutout.transform = Transform::at(Vec3(-1.0F, 1.5F, -0.4F));
		cutout.renderable = core::abi::Renderable::of(mesh, masked_id, Vec3(0.2F, 0.8F, 0.9F)).posed(pose);
		scene.entities.push_back(cutout);
		return scene;
	}

	SceneDescription alpha_scene_description() {
		SceneDescription scene;
		scene.camera.position = Vec3(0.0F, 1.4F, 5.4F);
		scene.camera.target = Vec3(0.0F, 0.9F, -0.6F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 0.82F;
		scene.light = Vec3(-0.45F, -1.0F, -0.25F);
		scene.ambient = Vec3(0.30F);
		scene.clear = Vec3(0.025F, 0.03F, 0.045F);
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		scene.reflections = true;
		scene.reflection_strength = 1.0F;

		const auto striped = scene.textures.insert("test/alpha_stripes", alpha_texture());
		const auto cutout = scene.textures.insert("test/alpha_cutout", cutout_texture());
		const auto material = [](const Vec3& color, float opacity, float metallic, float roughness) {
			Material held = Material::DEFAULT;
			held.base_color = color;
			held.opacity = opacity;
			held.metallic = metallic;
			held.roughness = roughness;
			return held;
		};
		const MaterialId wall =
			scene.materials.insert("test/alpha_wall", material(Vec3(0.48F, 0.52F, 0.58F), 1.0F, 0.0F, 0.82F));
		const MaterialId opaque =
			scene.materials.insert("test/alpha_opaque", material(Vec3(0.85F, 0.55F, 0.16F), 1.0F, 0.0F, 0.55F));
		Material masked_material = material(Vec3(1.0F), 1.0F, 0.0F, 0.6F);
		masked_material.blend = Blend::Mask;
		masked_material.albedo = cutout;
		const MaterialId masked = scene.materials.insert("test/alpha_masked", masked_material);
		const MaterialId red =
			scene.materials.insert("test/alpha_red", material(Vec3(1.0F, 0.04F, 0.02F), 0.42F, 0.65F, 0.08F));
		if (Material* held = scene.materials.get_mut(red)) {
			held->blend = Blend::Alpha;
		}
		const MaterialId cyan =
			scene.materials.insert("test/alpha_cyan", material(Vec3(0.03F, 0.72F, 1.0F), 0.55F, 0.8F, 0.05F));
		if (Material* held = scene.materials.get_mut(cyan)) {
			held->blend = Blend::Alpha;
		}
		Material yellow_material = material(Vec3(1.0F, 0.82F, 0.08F), 0.68F, 0.25F, 0.12F);
		yellow_material.blend = Blend::Alpha;
		yellow_material.albedo = striped;
		const MaterialId yellow = scene.materials.insert("test/alpha_yellow", yellow_material);

		const auto add = [&](MaterialId material_id, const Vec3& position, const Vec3& scale, const Quat& rotation) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.rotation = rotation;
			transform.scale = scale;
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(MeshId::CUBE, material_id, Vec3(1.0F)),
				.transform = transform,
				.hidden = false,
			});
		};
		const Quat identity(1.0F, 0.0F, 0.0F, 0.0F);
		add(wall, Vec3(0.0F, 1.0F, -2.35F), Vec3(6.0F, 3.0F, 0.18F), identity);
		add(opaque, Vec3(-2.15F, 0.25F, -0.35F), Vec3(0.7F), identity);
		add(masked, Vec3(2.15F, 0.35F, -0.15F), Vec3(0.75F), rotation_y(0.35F));
		add(red, Vec3(-0.28F, 1.05F, -0.70F), Vec3(3.4F, 2.15F, 0.045F), rotation_y(0.55F));
		add(cyan, Vec3(0.28F, 1.05F, 0.15F), Vec3(3.4F, 2.15F, 0.045F), rotation_y(-0.55F));
		add(yellow, Vec3(0.85F, 1.15F, -0.15F), Vec3(1.75F, 2.35F, 0.04F), rotation_y(0.12F));
		return scene;
	}

	SceneDescription detail_scene_description() {
		SceneDescription scene;
		scene.camera.position = Vec3(0.0F, 2.4F, 5.5F);
		scene.camera.target = Vec3(0.0F, -0.3F, -8.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 0.85F;
		scene.light = Vec3(-0.5F, -1.0F, -0.35F);
		scene.ambient = Vec3(0.24F);
		scene.clear = Vec3(0.03F, 0.04F, 0.055F);
		scene.shadows = true;
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		scene.detail_threshold = 1.0F;

		MeshData leveled = core::abi::cube();
		leveled.levels.clear();
		leveled.levels.push_back(core::abi::Level{.indices = {24, 25, 26, 24, 26, 27}, .error = 0.012F});
		leveled.levels.push_back(core::abi::Level{.indices = {24, 25, 26}, .error = 0.025F});
		const MeshId mesh = scene.meshes.insert("test/detail_cube", leveled);

		const auto material = [](const Vec3& color) {
			Material held = Material::DEFAULT;
			held.base_color = color;
			held.metallic = 0.0F;
			held.roughness = 0.58F;
			return held;
		};
		const MaterialId near_material = scene.materials.insert("test/detail_near", material(Vec3(0.9F, 0.15F, 0.08F)));
		const MaterialId mid_material = scene.materials.insert("test/detail_mid", material(Vec3(0.1F, 0.75F, 0.2F)));
		const MaterialId far_material = scene.materials.insert("test/detail_far", material(Vec3(0.1F, 0.3F, 0.95F)));
		const MaterialId scaled_material =
			scene.materials.insert("test/detail_scaled", material(Vec3(0.95F, 0.75F, 0.1F)));
		const auto add = [&](MaterialId material_id, const Vec3& position, float scale) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.scale = Vec3(scale);
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(mesh, material_id, Vec3(1.0F)),
				.transform = transform,
				.hidden = false,
			});
		};
		add(near_material, Vec3(-2.2F, 0.0F, 0.0F), 1.0F);
		add(mid_material, Vec3(0.0F, 0.0F, -8.0F), 1.0F);
		add(far_material, Vec3(2.2F, 0.0F, -18.0F), 1.0F);
		add(scaled_material, Vec3(0.0F, 2.0F, -7.0F), 3.0F);
		return scene;
	}

	SceneDescription strew_scene_description() {
		SceneDescription scene;
		scene.shadows = true;
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		scene.reflections = false;
		scene.cover = true;
		scene.detail_threshold = 1.0F;
		scene.camera.position = Vec3(0.0F, 8.0F, 22.0F);
		scene.camera.target = Vec3(0.0F, 0.0F, -2.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 0.85F;
		scene.light = Vec3(-0.45F, -1.0F, -0.25F);
		scene.ambient = Vec3(0.30F);
		scene.clear = Vec3(0.025F, 0.03F, 0.045F);

		core::abi::Terrain ground_shape = core::abi::Terrain::of(17);
		ground_shape.size = 32.0F;
		ground_shape.height = 1.2F;
		ground_shape.side = 33;
		ground_shape.frequency = 2.5F;
		ground_shape.octaves = 3;
		ground_shape.roughness = 0.55F;
		ground_shape.tiling = 4.0F;
		const MeshData ground_data = ground_shape.build();
		Material ground_material = Material::DEFAULT;
		ground_material.base_color = Vec3(0.23F, 0.32F, 0.18F);
		ground_material.roughness = 0.92F;
		const MaterialId ground_id = scene.materials.insert("test/strew_ground", ground_material);
		const MeshId ground_mesh = scene.meshes.insert("test/strew_ground", ground_data);

		MeshData copies = core::abi::cube();
		copies.levels.clear();
		copies.levels.push_back(core::abi::Level{.indices = {24, 25, 26, 24, 26, 27}, .error = 0.012F});
		copies.levels.push_back(core::abi::Level{.indices = {24, 25, 26}, .error = 0.025F});
		const MeshId copy_mesh = scene.meshes.insert("test/strew_cube", copies);
		Material grass_material = Material::DEFAULT;
		grass_material.base_color = Vec3(0.12F, 0.72F, 0.16F);
		grass_material.roughness = 0.78F;
		const MaterialId grass = scene.materials.insert("test/strew_grass", grass_material);
		Material cutout_material = Material::DEFAULT;
		cutout_material.blend = Blend::Mask;
		cutout_material.base_color = Vec3(0.95F, 0.55F, 0.12F);
		cutout_material.roughness = 0.66F;
		cutout_material.albedo = scene.textures.insert("test/strew_cutout", cutout_texture());
		const MaterialId cutout = scene.materials.insert("test/strew_masked", cutout_material);
		Material glass_material = Material::DEFAULT;
		glass_material.blend = Blend::Alpha;
		glass_material.opacity = 0.55F;
		const MaterialId glass = scene.materials.insert("test/strew_glass", glass_material);

		const auto push = [&](core::abi::Renderable renderable, const Transform& transform, core::abi::EntityId parent,
							  const core::abi::Strewing& strewing) {
			const auto index = static_cast<std::uint32_t>(scene.entities.size());
			scene.entities.push_back(SceneEntity{
				.renderable = renderable,
				.transform = transform,
				.id = core::abi::EntityId::at(index, 1),
				.parent = parent,
				.strewing = strewing,
			});
			return scene.entities.back().id;
		};
		Transform ground_transform = Transform::IDENTITY;
		ground_transform.position = Vec3(1.0F, -0.5F, 2.0F);
		ground_transform.rotation = rotation_y(0.35F);
		ground_transform.scale = Vec3(1.2F);
		const core::abi::EntityId ground = push(core::abi::Renderable::of(ground_mesh, ground_id, Vec3(1.0F)),
												ground_transform, core::abi::EntityId::NONE, core::abi::Strewing::NONE);
		const auto lay = [&](std::int32_t seed, float density, float reach, const MaterialId material,
							 const Vec3& tint) {
			core::abi::Strewing rule = core::abi::Strewing::NONE;
			rule.strews = 1;
			rule.seed = seed;
			rule.density = density;
			rule.size = {0.28F, 0.52F};
			rule.align = 0.45F;
			rule.tilt = 8.0F;
			rule.shade = 0.35F;
			rule.reach = reach;
			rule.fade = 0.5F;
			rule.shadows = 1;
			const Transform local = Transform::IDENTITY;
			const core::abi::EntityId id =
				push(core::abi::Renderable::of(copy_mesh, material, tint), local, ground, rule);
			const auto* ground_entry = scene.meshes.get(ground_mesh);
			const auto* copy_entry = scene.meshes.get(copy_mesh);
			const std::uint32_t ground_revision = ground_entry == nullptr ? 0U : ground_entry->revision();
			const std::uint32_t copy_revision = copy_entry == nullptr ? 0U : copy_entry->revision();
			core::abi::Laid laid = core::abi::lay_out(ground_data, rule, local, copies.bounds(), nullptr);
			scene.strewn.put(id.slot(), core::abi::Layout{
											.entity = id,
											.key =
												{
													.rule = rule,
													.ground = {ground_mesh, ground_revision},
													.mesh = {copy_mesh, copy_revision},
													.local = local,
													.mask = 0,
												},
											.laid = std::move(laid),
											.solid = MeshId::NONE,
											.revision = 0,
										});
		};
		lay(11, 0.25F, 38.0F, grass, Vec3(0.9F, 1.0F, 0.8F));
		lay(23, 0.11F, 34.0F, cutout, Vec3(1.0F, 0.9F, 0.7F));
		lay(37, 0.08F, 30.0F, glass, Vec3(1.0F));
		return scene;
	}

	SceneDescription cover_scene_description() {
		SceneDescription scene;
		scene.cover = true;
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		scene.reflections = false;
		scene.shadows = false;
		scene.camera.position = Vec3(0.0F, 1.5F, 6.0F);
		scene.camera.target = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 1.0F;
		scene.light = Vec3(-0.45F, -1.0F, -0.25F);
		scene.ambient = Vec3(0.30F);
		scene.clear = Vec3(0.025F, 0.03F, 0.045F);
		const MaterialId floor = scene.materials.insert("test/cover_floor", Material::DEFAULT);
		const MaterialId grey = scene.materials.insert("test/cover_wall", Material::DEFAULT);
		const MaterialId green = scene.materials.insert("test/cover_boxes", Material::DEFAULT);
		Material glass_material = Material::DEFAULT;
		glass_material.base_color = Vec3(0.05F, 0.65F, 1.0F);
		glass_material.opacity = 0.48F;
		glass_material.metallic = 0.55F;
		glass_material.roughness = 0.10F;
		glass_material.blend = Blend::Alpha;
		const MaterialId glass = scene.materials.insert("test/cover_glass", glass_material);
		const auto add = [&](MaterialId material, const Vec3& position, const Vec3& scale, const Vec3& tint,
							 bool covers = false) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.scale = scale;
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(MeshId::CUBE, material, tint),
				.transform = transform,
				.hidden = false,
				.covers = covers,
			});
		};
		add(floor, Vec3(0.0F, -0.5F, 0.0F), Vec3(40.0F, 1.0F, 40.0F), Vec3(0.35F));
		add(grey, Vec3(0.0F, 0.5F, -8.0F), Vec3(1.0F), Vec3(0.55F), true);
		add(green, Vec3(0.0F, 0.321F, -10.5F), Vec3(0.25F), Vec3(0.1F, 0.8F, 0.15F));
		add(green, Vec3(1.4F, 0.321F, -10.5F), Vec3(0.25F), Vec3(0.1F, 0.8F, 0.15F));
		add(glass, Vec3(-1.5F, 0.55F, -10.0F), Vec3(0.7F, 0.7F, 0.06F), Vec3(1.0F));
		return scene;
	}

	SceneDescription sparks_scene_description(bool empty) {
		SceneDescription scene = golden_scene_description();
		const core::abi::TextureId checker = scene.textures.find("checker");
		const auto add_emitter = [&scene](const core::abi::Emitter& emitter, core::abi::EntityId parent = {},
										  bool hidden = false) {
			const auto index = static_cast<std::uint32_t>(scene.entities.size());
			SceneEntity entity{};
			entity.id = core::abi::EntityId::at(index, 1);
			entity.parent = parent;
			entity.hidden = hidden;
			entity.has_emitter = true;
			entity.emitter = emitter;
			scene.entities.push_back(entity);
			return entity.id;
		};

		core::abi::Emitter additive = core::abi::Emitter::point(10.0F, 1.0F);
		additive.blend = core::abi::SparkBlend::Additive;
		additive.texture = checker;
		additive.size = 0.25F;
		additive.size_end = 0.65F;
		additive.color = Vec3(1.0F, 0.15F, 0.05F);
		additive.color_end = Vec3(0.05F, 0.35F, 1.0F);
		additive.opacity = 0.8F;
		const core::abi::EntityId warm = add_emitter(additive);

		core::abi::Emitter alpha = core::abi::Emitter::cone(10.0F, 1.0F, 0.3F);
		alpha.blend = core::abi::SparkBlend::Alpha;
		alpha.texture = core::abi::TextureId::NONE;
		alpha.size = 0.5F;
		alpha.size_end = 0.1F;
		alpha.color = Vec3(1.0F, 0.85F, 0.15F);
		alpha.color_end = Vec3(0.1F, 0.9F, 1.0F);
		alpha.opacity = 1.2F;
		const core::abi::EntityId cool = add_emitter(alpha);

		core::abi::Emitter hidden_emitter = core::abi::Emitter::point(10.0F, 1.0F);
		hidden_emitter.size = 0.7F;
		hidden_emitter.size_end = 0.7F;
		const core::abi::EntityId parent = add_emitter(core::abi::Emitter::NONE, core::abi::EntityId::NONE, true);
		const core::abi::EntityId hidden = add_emitter(hidden_emitter, parent, false);

		core::abi::Emitter stopped = core::abi::Emitter::NONE;
		stopped.kind = core::abi::EmitterKind::None;
		stopped.blend = core::abi::SparkBlend::Additive;
		stopped.texture = core::abi::TextureId(900);
		stopped.size = -0.2F;
		stopped.size_end = 0.4F;
		stopped.color = Vec3(0.2F, 1.0F, 0.35F);
		stopped.color_end = Vec3(1.0F, 0.25F, 0.8F);
		stopped.opacity = 0.6F;
		const core::abi::EntityId off = add_emitter(stopped);

		if (!empty) {
			const auto push = [&scene](core::abi::EntityId owner, const Vec3& position, float age, float life) {
				core::abi::Spark spark;
				spark.position = position;
				spark.age = age;
				spark.life = life;
				spark.owner = owner;
				static_cast<void>(scene.sparks.push(spark));
			};
			push(cool, Vec3(-0.35F, 1.00F, 0.40F), 0.05F, 1.0F);
			push(warm, Vec3(-0.80F, 1.10F, 0.20F), 0.25F, 1.0F);
			push(hidden, Vec3(0.00F, 2.00F, 0.00F), 0.50F, 1.0F);
			push(cool, Vec3(0.15F, 1.00F, 0.40F), 0.50F, 1.0F);
			push(warm, Vec3(0.75F, 1.15F, 0.10F), 0.80F, 1.0F);
			push(off, Vec3(-0.10F, 1.40F, -0.20F), 0.0F, 1.0F);
			push(off, Vec3(0.45F, 1.35F, -0.30F), 0.5F, 1.0F);
			push(cool, Vec3(0.0F, -0.70F, 0.50F), 0.25F, 1.0F);
		}
		return scene;
	}

	SceneDescription lines_scene_description(bool empty) {
		SceneDescription scene;
		scene.shadows = false;
		scene.occlusion = false;
		scene.reflections = false;
		scene.cover = false;
		scene.camera.position = Vec3(0.0F, 0.15F, 5.0F);
		scene.camera.target = Vec3(0.0F, 0.25F, 0.0F);
		scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
		scene.camera.fov_y = 0.9F;
		scene.camera.near = 0.1F;
		scene.camera.far = 100.0F;
		scene.light = Vec3(0.0F, 0.0F, -1.0F);
		scene.ambient = Vec3(0.22F);
		scene.clear = Vec3(0.015F, 0.02F, 0.04F);

		Material floor_material = Material::DEFAULT;
		floor_material.base_color = Vec3(0.16F, 0.17F, 0.20F);
		floor_material.roughness = 0.85F;
		const MaterialId floor = scene.materials.insert("test/lines_floor", floor_material);
		Material wall_material = Material::DEFAULT;
		wall_material.base_color = Vec3(0.62F, 0.28F, 0.10F);
		wall_material.roughness = 0.7F;
		const MaterialId wall = scene.materials.insert("test/lines_wall", wall_material);
		Material glass_material = Material::DEFAULT;
		glass_material.base_color = Vec3(0.25F, 0.55F, 1.0F);
		glass_material.opacity = 0.48F;
		glass_material.blend = Blend::Alpha;
		glass_material.roughness = 0.2F;
		const MaterialId glass = scene.materials.insert("test/lines_glass", glass_material);

		const auto add = [&scene](MaterialId material, MeshId mesh, const Vec3& position, const Vec3& scale) {
			Transform transform = Transform::IDENTITY;
			transform.position = position;
			transform.scale = scale;
			scene.entities.push_back(SceneEntity{
				.renderable = core::abi::Renderable::of(mesh, material, Vec3(1.0F)),
				.transform = transform,
			});
		};
		add(floor, MeshId::QUAD, Vec3(0.0F, -1.0F, 0.0F), Vec3(7.0F, 1.0F, 7.0F));
		add(wall, MeshId::CUBE, Vec3(-1.35F, 0.0F, 1.7F), Vec3(1.6F, 2.0F, 0.25F));
		add(glass, MeshId::CUBE, Vec3(1.35F, 0.0F, 1.7F), Vec3(2.3F, 2.0F, 0.05F));

		if (!empty) {
			scene.debug.line(Vec3(-0.2F, 1.35F, -0.3F), Vec3(2.7F, 1.1F, -0.8F), core::abi::debug::CYAN);
			scene.debug.on_top().line(Vec3(-2.5F, 0.65F, 0.0F), Vec3(-0.2F, 0.65F, 0.0F), core::abi::debug::MAGENTA);
			scene.debug.line(Vec3(-2.5F, 0.2F, 0.0F), Vec3(-0.2F, 0.2F, 0.0F), core::abi::debug::RED);
			scene.debug.line(Vec3(0.2F, -0.2F, -0.2F), Vec3(2.8F, 0.9F, -0.4F), core::abi::debug::YELLOW);
			scene.debug.arrow(Vec3(-2.4F, -0.65F, 0.6F), Vec3(-1.25F, 0.25F, 0.6F), core::abi::debug::ORANGE);
			scene.debug.point(Vec3(2.3F, -0.15F, 0.8F), 0.18F, core::abi::debug::WHITE);
		}
		return scene;
	}

	namespace {

		/// the deterministic grid every probes harness probe stands on.
		[[nodiscard]] core::abi::ProbeGrid probes_grid() {
			return {.from = Vec3(-4.0F, -1.0F, -4.0F), .step = 2.0F, .counts = {4, 2, 4}};
		}

		/// one baked-probe picture filled through the exact grid texel layout, not hand-packed shader colors.
		[[nodiscard]] TextureData probes_picture(const core::abi::ProbeGrid& grid) {
			const auto size = grid.picture();
			TextureData held;
			if (!size) {
				return held;
			}
			held.width = (*size)[0];
			held.height = (*size)[1];
			held.faces = 1;
			held.texel = Texel::Rgba16Float;
			held.levels.clear();
			held.levels.emplace_back(static_cast<std::size_t>(held.width) * held.height * 8U, 0);
			const std::array<float, 6> face_scale{1.0F, 0.45F, 0.8F, 0.3F, 0.6F, 0.2F};
			const auto write = [&held](std::uint32_t column, std::uint32_t row, float red, float green, float blue) {
				const std::size_t at = ((static_cast<std::size_t>(row) * held.width) + column) * 8U;
				const std::array<float, 4> channels{red, green, blue, 1.0F};
				for (std::size_t channel = 0; channel < channels.size(); ++channel) {
					const std::uint16_t bits = core::half(channels[channel]);
					held.levels[0][at + (channel * 2U)] = static_cast<std::uint8_t>(bits & 0xFFU);
					held.levels[0][at + (channel * 2U) + 1U] = static_cast<std::uint8_t>(bits >> 8U);
				}
			};
			for (std::uint32_t y = 0; y < grid.counts[1]; ++y) {
				for (std::uint32_t z = 0; z < grid.counts[2]; ++z) {
					for (std::uint32_t x = 0; x < grid.counts[0]; ++x) {
						for (std::uint32_t face = 0; face < 6; ++face) {
							const auto [column, row] = grid.texel({x, y, z}, face);
							write(column, row, (0.12F + (0.07F * static_cast<float>(x))) * face_scale[face],
								  (0.18F + (0.05F * static_cast<float>(z))) * face_scale[face],
								  (0.25F + (0.20F * static_cast<float>(y))) * face_scale[face]);
						}
					}
				}
			}
			return held;
		}

		[[nodiscard]] TextureData flat_lightmap_picture() {
			TextureData held;
			held.width = 8;
			held.height = 8;
			held.faces = 1;
			held.texel = Texel::Rgba16Float;
			held.levels.clear();
			held.levels.emplace_back(static_cast<std::size_t>(8) * 8 * 8U, 0);
			for (std::size_t texel = 0; texel < 64; ++texel) {
				const std::array<float, 4> channels{0.8F, 0.25F, 0.1F, 1.0F};
				for (std::size_t channel = 0; channel < channels.size(); ++channel) {
					const std::uint16_t bits = core::half(channels[channel]);
					held.levels[0][(texel * 8U) + (channel * 2U)] = static_cast<std::uint8_t>(bits & 0xFFU);
					held.levels[0][(texel * 8U) + (channel * 2U) + 1U] = static_cast<std::uint8_t>(bits >> 8U);
				}
			}
			return held;
		}

		SceneDescription probes_scene_description_impl() {
			SceneDescription scene;
			scene.shadows = true;
			scene.occlusion = true;
			scene.reflections = true;
			scene.camera.position = Vec3(0.0F, 5.0F, 7.0F);
			scene.camera.target = Vec3(0.0F);
			scene.camera.up = Vec3(0.0F, 1.0F, 0.0F);
			scene.camera.fov_y = 0.9F;
			scene.camera.near = 0.1F;
			scene.camera.far = 200.0F;
			scene.light = Vec3(0.0F, 1.0F, 0.0F);
			scene.ambient = Vec3(0.35F);
			scene.clear = Vec3(0.0F);

			const auto lightmap = scene.textures.insert("test/probes_lightmap", flat_lightmap_picture());
			scene.lightmap = lightmap;
			const core::abi::ProbeGrid grid = probes_grid();
			const auto probe_texture = scene.textures.insert("test/probes", probes_picture(grid));
			scene.probes.picture = probe_texture;
			scene.probes.grid = grid;

			Material plain = Material::DEFAULT;
			plain.base_color = Vec3(0.8F, 0.6F, 0.4F);
			plain.roughness = 0.8F;
			const MaterialId plain_id = scene.materials.insert("test/probe_plain", plain);
			Material masked = Material::DEFAULT;
			masked.blend = Blend::Mask;
			masked.albedo = scene.textures.insert("test/probe_cutout", cutout_texture());
			const MaterialId masked_id = scene.materials.insert("test/probe_masked", masked);
			Material alpha = Material::DEFAULT;
			alpha.blend = Blend::Alpha;
			alpha.base_color = Vec3(0.2F, 0.6F, 1.0F);
			alpha.opacity = 0.55F;
			const MaterialId alpha_id = scene.materials.insert("test/probe_alpha", alpha);
			Material unlit = Material::DEFAULT;
			unlit.unlit = true;
			unlit.base_color = Vec3(0.2F, 0.9F, 0.3F);
			const MaterialId unlit_id = scene.materials.insert("test/probe_unlit", unlit);

			const auto add = [&scene](MaterialId material, const Vec3& position, const Vec3& scale,
									  const Vec3& tint = Vec3(1.0F)) -> SceneEntity& {
				Transform transform = Transform::IDENTITY;
				transform.position = position;
				transform.scale = scale;
				scene.entities.push_back(SceneEntity{
					.renderable = core::abi::Renderable::of(MeshId::CUBE, material, tint),
					.transform = transform,
					.hidden = false,
				});
				return scene.entities.back();
			};
			add(plain_id, Vec3(-1.5F, -0.5F, 0.0F), Vec3(3.0F, 1.0F, 6.0F));
			add(plain_id, Vec3(6.0F, -0.5F, 0.0F), Vec3(2.0F, 1.0F, 6.0F));
			SceneEntity& baked = add(plain_id, Vec3(-1.0F, 0.35F, -1.0F), Vec3(0.7F));
			baked.baking.left = 0;
			baked.baking.top = 0;
			baked.baking.width = 8;
			baked.baking.height = 8;
			add(masked_id, Vec3(1.0F, 0.5F, 1.0F), Vec3(0.6F));
			add(alpha_id, Vec3(0.0F, 1.2F, 0.0F), Vec3(1.5F, 1.0F, 0.1F));
			add(unlit_id, Vec3(2.0F, 0.4F, -1.0F), Vec3(0.5F));
			return scene;
		}

	} // namespace

	SceneDescription lightmap_scene_description() {
		SceneDescription scene = shadow_scene_description();
		scene.occlusion = true;
		scene.occlusion_strength = 1.0F;
		scene.ambient = Vec3(0.04F);
		for (std::size_t index = 0; index < scene.entities.size(); ++index) {
			scene.entities[index].id = core::abi::EntityId::at(static_cast<std::uint32_t>(index), 1);
		}
		scene.entities[3].baking.skip = 1;
		scene.entities[5].moving = true;
		Material glass = Material::DEFAULT;
		glass.blend = Blend::Alpha;
		glass.base_color = Vec3(0.1F, 0.7F, 1.0F);
		glass.opacity = 0.45F;
		const MaterialId glass_id = scene.materials.insert("test/lightmap_glass", glass);
		Transform transform = Transform::IDENTITY;
		transform.position = Vec3(1.2F, 0.45F, 2.2F);
		transform.scale = Vec3(0.5F);
		SceneEntity pane{
			.renderable = core::abi::Renderable::of(MeshId::CUBE, glass_id, Vec3(1.0F)),
			.transform = transform,
		};
		pane.baking.left = 1;
		pane.baking.top = 1;
		pane.baking.width = 2;
		pane.baking.height = 2;
		pane.id = core::abi::EntityId::at(static_cast<std::uint32_t>(scene.entities.size()), 1);
		scene.entities.push_back(pane);
		Transform riding_transform = Transform::IDENTITY;
		riding_transform.position = Vec3(1.4F, 0.0F, 0.0F);
		riding_transform.scale = Vec3(0.25F);
		SceneEntity riding{
			.renderable = core::abi::Renderable::of(MeshId::CUBE, scene.materials.find("smooth_red"), Vec3(1.0F)),
			.transform = riding_transform,
		};
		riding.id = core::abi::EntityId::at(static_cast<std::uint32_t>(scene.entities.size()), 1);
		riding.parent = scene.entities[5].id;
		scene.entities.push_back(riding);
		if (!bake_places(scene)) {
			scene.lightmap = core::abi::TextureId::NONE;
		}
		return scene;
	}

	SceneDescription probes_scene_description() {
		return probes_scene_description_impl();
	}

	struct SceneCapture::Impl {
		Gpu* gpu = nullptr;
		std::uint32_t width = 0;
		std::uint32_t height = 0;
		std::unique_ptr<SceneRenderer> scene;
		std::unique_ptr<PostChain> post;
		VmaImage final;
		detail::UniqueHandle<VkImageView> final_view;
		VmaBuffer readback;
		VkCommandPool command_pool = VK_NULL_HANDLE;
		VkCommandBuffer command = VK_NULL_HANDLE;
		VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;

		Impl() = default;
		Impl(const Impl&) = delete;
		Impl(Impl&&) = delete;
		Impl& operator=(const Impl&) = delete;
		Impl& operator=(Impl&&) = delete;

		~Impl() {
			if (gpu != nullptr && command_pool != VK_NULL_HANDLE) {
				vkDestroyCommandPool(gpu->device(), command_pool, nullptr);
			}
		}
	};

	core::Result<std::unique_ptr<SceneCapture>>
	SceneCapture::create(Gpu& gpu, const std::filesystem::path& scene_shader,
						 const std::filesystem::path& shadow_shader, const std::filesystem::path& occlusion_shader,
						 const std::filesystem::path& reflection_shader, const std::filesystem::path& haze_shader,
						 const std::filesystem::path& focus_shader, const std::filesystem::path& post_shader,
						 std::uint32_t width, std::uint32_t height) {
		auto impl = std::make_unique<Impl>();
		impl->gpu = &gpu;
		impl->width = width;
		impl->height = height;
		auto scene =
			SceneRenderer::create(gpu, scene_shader, shadow_shader, occlusion_shader, reflection_shader, haze_shader,
								  focus_shader, focus_shader.parent_path() / "cover.spv", width, height);
		if (!scene) {
			return std::unexpected(scene.error());
		}
		impl->scene = std::move(*scene);
		auto post = PostChain::create(gpu, post_shader, width, height, VK_FORMAT_R8G8B8A8_SRGB);
		if (!post) {
			return std::unexpected(post.error());
		}
		impl->post = std::move(*post);
		auto final = vma_detail::image(gpu.allocator(), width, height, VK_FORMAT_R8G8B8A8_SRGB,
									   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
										   static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_SRC_BIT),
									   "creating the scene capture target");
		if (!final) {
			return std::unexpected(final.error());
		}
		impl->final = std::move(*final);
		auto final_view =
			vma_detail::view(gpu.device(), impl->final.get(), VK_FORMAT_R8G8B8A8_SRGB, VK_IMAGE_ASPECT_COLOR_BIT);
		if (!final_view) {
			return std::unexpected(final_view.error());
		}
		impl->final_view = std::move(*final_view);
		const std::size_t bytes = static_cast<std::size_t>(width) * height * 4U;
		auto readback = vma_detail::buffer(gpu.allocator(), nullptr, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
										   "creating the scene capture readback");
		if (!readback) {
			return std::unexpected(readback.error());
		}
		impl->readback = std::move(*readback);
		VkCommandPoolCreateInfo pool{};
		pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
		pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
		pool.queueFamilyIndex = gpu.graphics_family();
		if (const VkResult result = vkCreateCommandPool(gpu.device(), &pool, nullptr, &impl->command_pool);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("creating the scene capture command pool", result));
		}
		VkCommandBufferAllocateInfo allocate{};
		allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
		allocate.commandPool = impl->command_pool;
		allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		allocate.commandBufferCount = 1;
		if (const VkResult result = vkAllocateCommandBuffers(gpu.device(), &allocate, &impl->command);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("allocating the scene capture command buffer", result));
		}
		return std::unique_ptr<SceneCapture>(new SceneCapture(std::move(impl)));
	}

	SceneCapture::SceneCapture(std::unique_ptr<Impl> impl): impl_(std::move(impl)) { }
	SceneCapture::~SceneCapture() = default;

	core::Result<SceneNumericBuffers> SceneCapture::numeric_buffers() {
		return impl_->scene->numeric_buffers();
	}

	core::Result<DecalAtlasReadback> SceneCapture::decal_atlas_readback() const {
		return impl_->scene->decal_atlas_readback();
	}

	core::Result<std::vector<core::Mat4>> SceneCapture::joints_readback() const {
		return impl_->scene->joints_readback();
	}

	SceneDrawReadback SceneCapture::draw_readback() const {
		return impl_->scene->draw_readback();
	}

	core::Result<CoverReadback> SceneCapture::cover_readback() const {
		return impl_->scene->cover_readback();
	}

	StrewReadback SceneCapture::strew_readback() const {
		return impl_->scene->strew_readback();
	}

	core::Result<SparkReadback> SceneCapture::sparks_readback() const {
		return impl_->scene->sparks_readback();
	}

	core::Result<LinesReadback> SceneCapture::lines_readback() const {
		return impl_->scene->lines_readback();
	}

	core::Result<LightmapReadback> SceneCapture::lightmap_readback() const {
		return impl_->scene->lightmap_readback();
	}

	ProbesReadback SceneCapture::probes_readback() const {
		return impl_->scene->probes_readback();
	}

	core::Result<CapturedImage> SceneCapture::render(const SceneDescription& scene, const PostSettings& settings,
													 float seconds) {
		Impl& impl = *impl_;
		if (auto drawn = impl.scene->render(scene, *impl.post); !drawn) {
			return std::unexpected(drawn.error());
		}
		if (auto resolved =
				impl.post->resolve(impl.final.get(), impl.final_view.get(), settings, seconds, impl.final_layout);
			!resolved) {
			return std::unexpected(resolved.error());
		}
		impl.final_layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

		if (const VkResult result = vkResetCommandBuffer(impl.command, 0); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("resetting the scene capture copy", result));
		}
		VkCommandBufferBeginInfo begin{};
		begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		if (const VkResult result = vkBeginCommandBuffer(impl.command, &begin); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("beginning the scene capture copy", result));
		}
		vkutil::image_barrier(impl.command, impl.final.get(), VK_IMAGE_ASPECT_COLOR_BIT,
							  VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
							  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
							  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		VkBufferImageCopy copy{};
		copy.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		};
		copy.imageExtent = {.width = impl.width, .height = impl.height, .depth = 1};
		vkCmdCopyImageToBuffer(impl.command, impl.final.get(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
							   impl.readback.get(), 1, &copy);
		if (const VkResult result = vkEndCommandBuffer(impl.command); result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("ending the scene capture copy", result));
		}
		if (auto submitted =
				vkutil::submit_and_wait(impl.gpu->graphics_queue(), impl.command, "submitting the scene capture copy");
			!submitted) {
			return std::unexpected(submitted.error());
		}
		impl.final_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		const std::size_t bytes = static_cast<std::size_t>(impl.width) * impl.height * 4U;
		void* mapped = nullptr;
		if (const VkResult result = vmaMapMemory(impl.gpu->allocator(), impl.readback.allocation(), &mapped);
			result != VK_SUCCESS) {
			return std::unexpected(detail::vk_error("mapping the scene capture readback", result));
		}
		CapturedImage out{.width = impl.width, .height = impl.height, .pixels = std::vector<std::uint8_t>(bytes)};
		std::memcpy(out.pixels.data(), mapped, bytes);
		vmaUnmapMemory(impl.gpu->allocator(), impl.readback.allocation());
		return out;
	}

} // namespace colby::engine
