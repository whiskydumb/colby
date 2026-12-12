#include "core/abi/entity.hpp"
#include "core/abi/ident.hpp"
#include "core/abi/names.hpp"
#include "core/abi/registry.hpp"

#include <doctest/doctest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

namespace colby::core::abi {

	namespace {

		bool close(float one, float two, float tolerance = 1.0e-5F) {
			return std::abs(one - two) <= tolerance;
		}

		bool close(const Vec3& one, const Vec3& two, float tolerance = 1.0e-5F) {
			return close(one.x, two.x, tolerance) && close(one.y, two.y, tolerance) && close(one.z, two.z, tolerance);
		}

		bool close(const Quat& one, const Quat& two, float tolerance = 1.0e-5F) {
			return close(one.x, two.x, tolerance) && close(one.y, two.y, tolerance) && close(one.z, two.z, tolerance) &&
				   close(one.w, two.w, tolerance);
		}

		struct Door {
			std::uint32_t open = 0;
			float speed = 0.25F;
			std::array<float, 3> hinge{0.0F, 1.0F, 0.0F};
			std::uint32_t style = 0;
			std::int32_t turns = 0;
			std::array<float, 3> tint{1.0F, 1.0F, 1.0F};
			std::array<float, 4> lean{0.0F, 0.0F, 0.0F, 1.0F};
			std::array<float, 2> mark{0.5F, 0.5F};

			[[nodiscard]] bool operator==(const Door&) const = default;
		};

		constexpr std::array DOOR_STYLES{
			std::string_view("swing"),
			std::string_view("slide"),
			std::string_view("fold"),
		};

		constexpr Words door_styles() {
			return Words{DOOR_STYLES.data(), DOOR_STYLES.size()};
		}

		constexpr std::array<Row, 8> DOOR_ROWS{
			COLBY_ABI_ROW_BOOL(Door, open, "whether it stands open"),
			COLBY_ABI_ROW_FLOAT(Door, speed, "how far it swings in a second"),
			COLBY_ABI_ROW_VEC3(Door, hinge, "what it swings about"),
			COLBY_ABI_ROW_WORD(door_styles(), Door, style, "how it opens"),
			COLBY_ABI_ROW_INT(Door, turns, "how many times it has"),
			COLBY_ABI_ROW_COLOR(Door, tint, "its paint"),
			COLBY_ABI_ROW_QUAT(Door, lean, "how it hangs"),
			COLBY_ABI_ROW_VEC2(Door, mark, "where its handle is"),
		};

		const Record<Door> DOOR{
			.name = "door",
			.help = "a thing that swings",
			.rows = std::span<const Row>(DOOR_ROWS),
			.default_value = Door(),
		};

	} // namespace

	TEST_CASE("an_id_reads_back_the_way_it_was_written") {
		for (const std::uint64_t bits : {1ULL, 2ULL, 0x123456789ABCDEF0ULL, UINT64_MAX, UINT64_MAX >> 1U}) {
			const Id id = Id::from_bits(bits);
			const std::string written = id.to_string();
			CHECK_EQ(written.size(), 5 + ID_DIGITS);
			CHECK(Id::spelled(written));
			const auto read = Id::parse(written);
			REQUIRE(read.has_value());
			CHECK_EQ(read.value_or(Id::NONE).number(), id.number());
		}
	}

	TEST_CASE("an_id_never_uses_its_top_bit_and_refuses_bad_spellings") {
		CHECK_EQ(Id::from_bits(UINT64_MAX).number(), UINT64_MAX >> 1U);
		CHECK(Id::NONE.is_none());
		for (const std::string_view bad : {
				 "meshes/crystal",
				 "id://",
				 "id://abcdefghijkl",
				 "id://abcdefghijklmn",
				 "id://abcdefghijkl!",
				 "id://abcdefghijkl0",
				 "id://abcdefghijkl9",
				 "id://aaaaaaaaaaaaa",
				 "id://7777777777777",
			 }) {
			CHECK(!Id::parse(bad).has_value());
		}
	}

	TEST_CASE("a_zeroed_handle_is_nothing_and_a_generation_distinguishes_occupants") {
		// zeroed memory spelled as bytes, because the property being pinned is
		// what a zeroed arena holds — not what value-initialization writes.
		alignas(EntityId) std::array<std::byte, sizeof(EntityId)> raw{};
		EntityId zeroed{};
		std::memcpy(&zeroed, raw.data(), sizeof(zeroed));
		CHECK_EQ(zeroed, EntityId::NONE);
		CHECK(!zeroed.is_some());

		const EntityId held = EntityId::at(3, 2);
		CHECK_EQ(held.slot(), 3);
		CHECK_EQ(held.generation(), 2);
		CHECK(held.is_some());
		static_assert(std::is_trivially_copyable_v<EntityId>);
		static_assert(sizeof(EntityId) == 8);
		static_assert(sizeof(MeshId) == 4);
	}

	TEST_CASE("a_name_is_cut_at_the_limit_by_characters") {
		Names names;
		names.push();
		std::string long_name;
		for (std::size_t index = 0; index < MAX_NAME + 20; ++index) {
			long_name += "я";
		}
		names.set(0, long_name);
		const std::string_view held = names.at(0);
		CHECK_EQ(held.size(), MAX_NAME * 2);
		std::size_t characters = 0;
		for (std::size_t at = 0; at < held.size(); at += 2) {
			CHECK_EQ(static_cast<unsigned char>(held[at]), 0xD1U);
			CHECK_EQ(static_cast<unsigned char>(held[at + 1U]), 0x8FU);
			++characters;
		}
		CHECK_EQ(characters, MAX_NAME);
	}

	TEST_CASE("a_registry_replaces_in_place_and_adoption_survives_a_rename") {
		Registry<int> registry(0);
		const std::uint32_t one = registry.insert("grass", 1);
		const std::uint32_t two = registry.insert("stone", 2);
		REQUIRE_NE(one, 0U);
		REQUIRE_NE(two, 0U);
		CHECK_EQ(registry.find("grass"), one);
		CHECK_EQ(registry.entry(one)->revision(), 0);

		CHECK_EQ(registry.insert("grass", 7), one);
		CHECK_EQ(registry.entry(one)->value(), 7);
		CHECK_EQ(registry.entry(one)->revision(), 1);
		registry.entry_mut(one)->value_mut() = 8;
		CHECK_EQ(registry.entry(one)->revision(), 2);

		const Id identity = Id::from_bits(42);
		CHECK_EQ(registry.adopt("grass", identity), one);
		CHECK_EQ(registry.find_by_id(identity), one);
		CHECK_EQ(registry.adopt("lawn", identity), one);
		CHECK_EQ(registry.find("grass"), 0U);
		CHECK_EQ(registry.find("lawn"), one);
		CHECK_EQ(registry.entry(one)->revision(), 2);
		CHECK_EQ(registry.adopt("unknown", Id::from_bits(99)), 0U);
		CHECK_EQ(registry.size(), 3U);
		CHECK_EQ(registry.adopt("lawn", Id::NONE), one);
		CHECK_EQ(registry.find_by_id(identity), 0U);
	}

	TEST_CASE("a_transform_composes_inverts_and_interpolates_like_the_rust_one") {
		const Quat quarter = glm::angleAxis(std::numbers::pi_v<float> / 2.0F, Vec3(0.0F, 0.0F, 1.0F));
		const Transform parent{
			.position = Vec3(1.0F, 2.0F, 3.0F),
			.rotation = quarter,
			.scale = Vec3(2.0F, 2.0F, 2.0F),
		};
		const Transform child = Transform::at(Vec3(1.0F, 0.0F, 0.0F));
		const Transform world = parent.then(child);

		// the child is first scaled, then turned by the parent: +x becomes +y.
		CHECK(close(world.position, Vec3(1.0F, 4.0F, 3.0F)));
		const Transform local = Transform::local_of(world, parent);
		CHECK(close(local.position, child.position));
		CHECK(close(local.rotation, child.rotation));
		CHECK(close(local.scale, child.scale));

		const Transform around = Transform::from_matrix(world.matrix());
		CHECK(close(around.position, world.position));
		CHECK(close(around.scale, world.scale));

		const Transform one = Transform::IDENTITY.lerp(Transform::at(Vec3(10.0F, 0.0F, 0.0F)), 0.25F);
		CHECK(close(one.position, Vec3(2.5F, 0.0F, 0.0F)));
		CHECK(Transform::IDENTITY.lerp(Transform::at(Vec3(4.0F, 0.0F, 0.0F)), 0.0F) == Transform::IDENTITY);
		CHECK(Transform::IDENTITY.lerp(Transform::at(Vec3(4.0F, 0.0F, 0.0F)), 1.0F) ==
			  Transform::at(Vec3(4.0F, 0.0F, 0.0F)));
	}

	TEST_CASE("the_entity_table_recycles_slots_generationally_and_bounds_growth") {
		Entities entities;
		const EntityId first = entities.spawn();
		REQUIRE(first.is_some());
		CHECK(entities.alive(first));
		CHECK_EQ(entities.size(), 1);

		CHECK(entities.despawn(first));
		CHECK(!entities.alive(first));
		const EntityId second = entities.spawn();
		CHECK_EQ(second.slot(), first.slot());
		CHECK_EQ(second.generation(), first.generation() + 1U);
		CHECK(!entities.alive(first));
		CHECK(entities.alive(second));

		for (std::size_t count = entities.size(); count < MAX_ENTITIES; ++count) {
			REQUIRE(entities.spawn().is_some());
		}
		CHECK_EQ(entities.spawn(), EntityId::NONE);
		CHECK_EQ(entities.capacity_left(), 0);
	}

	TEST_CASE("parenting_composes_places_refuses_loops_and_hidden_is_inherited") {
		Entities entities;
		const EntityId parent = entities.spawn_at(Transform::at(Vec3(10.0F, 0.0F, 0.0F)));
		const EntityId child = entities.spawn_at(Transform::at(Vec3(1.0F, 0.0F, 0.0F)));
		const EntityId grandchild = entities.spawn_at(Transform::at(Vec3(0.0F, 2.0F, 0.0F)));

		REQUIRE(entities.set_parent(child, parent));
		REQUIRE(entities.set_parent(grandchild, child));
		CHECK(!entities.set_parent(parent, grandchild));
		CHECK(!entities.set_parent(parent, parent));

		const auto placed = entities.placed(grandchild);
		REQUIRE(placed.has_value());
		CHECK(close(placed.value_or(Transform::at(Vec3(-1000.0F))).position, Vec3(11.0F, 2.0F, 0.0F)));

		REQUIRE(entities.set_placed(grandchild, Transform::at(Vec3(0.0F, 0.0F, 0.0F))));
		const auto again = entities.placed(grandchild);
		REQUIRE(again.has_value());
		CHECK(close(again.value_or(Transform::at(Vec3(-1000.0F))).position, Vec3(0.0F)));

		CHECK(entities.shown(grandchild));
		REQUIRE(entities.set_hidden(parent, true));
		CHECK(!entities.shown(grandchild));
		CHECK(!entities.hidden(grandchild));
		CHECK(entities.takes_decals(grandchild));
		REQUIRE(entities.set_takes_decals(parent, false));
		CHECK(entities.takes_decals(grandchild));
	}

	TEST_CASE("interpolation_uses_previous_transforms_and_snap_marks_a_jump") {
		Entities entities;
		const EntityId id = entities.spawn_at(Transform::at(Vec3(0.0F)));
		entities.advance();
		REQUIRE(entities.transform_mut(id) != nullptr);
		entities.transform_mut(id)->position = Vec3(10.0F, 0.0F, 0.0F);

		auto halfway = entities.interpolated(id, 0.5F);
		REQUIRE(halfway.has_value());
		CHECK(close(halfway.value_or(Transform::at(Vec3(-1000.0F))).position, Vec3(5.0F, 0.0F, 0.0F)));

		CHECK(entities.snap(id));
		entities.transform_mut(id)->position = Vec3(20.0F, 0.0F, 0.0F);
		entities.settle();
		halfway = entities.interpolated(id, 0.5F);
		REQUIRE(halfway.has_value());
		CHECK(close(halfway.value_or(Transform::at(Vec3(-1000.0F))).position, Vec3(20.0F, 0.0F, 0.0F)));
	}

	TEST_CASE("restore_rebuilds_slots_generations_and_the_free_list") {
		Entities entities;
		const std::array<std::uint32_t, 4> generations{3, 4, 0, 9};
		const std::array entries{
			RestoreEntry{
				.slot = 1,
				.transform = Transform::at(Vec3(1.0F, 0.0F, 0.0F)),
				.renderable = Renderable::create(MeshId::CUBE, Vec3(1.0F)),
			},
			RestoreEntry{
				.slot = 3,
				.transform = Transform::at(Vec3(3.0F, 0.0F, 0.0F)),
				.renderable = Renderable::NOTHING,
			},
		};
		const auto handles = entities.restore(generations, entries);
		REQUIRE_EQ(handles.size(), 2);
		CHECK_EQ(handles[0].slot(), 1);
		CHECK_EQ(handles[0].generation(), 4);
		CHECK_EQ(handles[1].generation(), 9);
		CHECK_EQ(entities.slots(), 4);
		CHECK_EQ(entities.size(), 2);

		// the free list is ascending and used as a stack, so slot two is reused
		// before slot zero. generation zero is lifted to one when occupied.
		const EntityId grown = entities.spawn();
		CHECK_EQ(grown.slot(), 2);
		CHECK_EQ(grown.generation(), 1);
		const EntityId grafted = entities.graft(5, 7, Transform::IDENTITY, Renderable::NOTHING);
		CHECK_EQ(grafted.slot(), 5);
		CHECK_EQ(grafted.generation(), 7);
	}

	TEST_CASE("a_record_is_declared_read_written_and_spelled_by_name") {
		Entities entities;
		const EntityId id = entities.spawn();
		const auto declared = entities.declare(DOOR);
		REQUIRE(declared.has_value());

		Door* door = entities.record_mut(DOOR, id);
		REQUIRE(door != nullptr);
		door->open = 1;
		door->speed = 4.0F;
		door->style = 2;

		CHECK_EQ(entities.record(DOOR, id)->open, 1U);

		const auto tables = entities.records().tables();
		REQUIRE_EQ(tables.size(), 1);
		CHECK_EQ(tables[0].name(), "door");
		CHECK_EQ(tables[0].words(), sizeof(Door) / 4);
		const auto& columns = tables[0].columns();
		REQUIRE(!columns.empty());
		CHECK_EQ(columns[0].name(), "open");
		const auto value = entities.field(id, 0, 0);
		REQUIRE(value.has_value());
		CHECK_EQ(value.value_or(Value::Bool(false)), Value::Bool(true));
		CHECK(entities.set_field(id, 0, 0, Value::Bool(false)));
		CHECK_EQ(entities.record(DOOR, id)->open, 0U);
		CHECK(!entities.set_field(id, 0, 0, Value::Float(1.0F)));
		CHECK_EQ(entities.record(DOOR, id)->open, 0U);

		const auto noted = entities.noted(id);
		CHECK_EQ(noted.size(), 2);
		bool saw_speed = false;
		bool saw_style = false;
		for (const Noted& entry : noted) {
			saw_speed = saw_speed || entry.field == "speed";
			saw_style = saw_style || entry.field == "style";
		}
		CHECK(saw_speed);
		CHECK(saw_style);
	}

	TEST_CASE("a_record_redeclared_the_same_moves_no_value_and_a_changed_one_carries_names") {
		struct DoorAgain {
			std::uint32_t open = 0;
			float speed = 0.25F;
			std::uint32_t style = 0;
			[[nodiscard]] bool operator==(const DoorAgain&) const = default;
		};

		constexpr std::array<Row, 3> AGAIN_ROWS{
			COLBY_ABI_ROW_BOOL(DoorAgain, open, "whether it stands open"),
			COLBY_ABI_ROW_FLOAT(DoorAgain, speed, "how far it swings in a second"),
			COLBY_ABI_ROW_WORD(door_styles(), DoorAgain, style, "how it opens"),
		};
		const Record<DoorAgain> DOOR_AGAIN{
			.name = "door",
			.help = "a thing that swings",
			.rows = std::span<const Row>(AGAIN_ROWS),
			.default_value = DoorAgain(),
		};

		Entities entities;
		entities.records_mut().attribute(cvar::Owner::Module);
		const EntityId id = entities.spawn();
		REQUIRE(entities.declare(DOOR).has_value());
		REQUIRE(entities.record_mut(DOOR, id) != nullptr);
		entities.record_mut(DOOR, id)->open = 1;
		entities.record_mut(DOOR, id)->speed = 4.0F;
		entities.record_mut(DOOR, id)->style = 2;

		const auto first = entities.declare(DOOR);
		REQUIRE(first.has_value());
		CHECK_EQ(first->kept, 0);
		CHECK(first->refused.empty());
		CHECK_EQ(entities.record(DOOR, id)->speed, 4.0F);

		entities.records_mut().forget_module();
		const auto second = entities.declare(DOOR_AGAIN);
		REQUIRE(second.has_value());
		CHECK_EQ(second->kept, 3);
		CHECK_EQ(entities.record(DOOR_AGAIN, id)->open, 1U);
		CHECK_EQ(entities.record(DOOR_AGAIN, id)->speed, 4.0F);
		CHECK_EQ(entities.record(DOOR_AGAIN, id)->style, 2U);
	}

} // namespace colby::core::abi
