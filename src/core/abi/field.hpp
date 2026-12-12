#pragma once

// a record's fields, spelled out: what each is called, what kind of value it
// holds, and how to read and write it without knowing the record.
//
// a value is flat and owned. handles are described so that an inspector can
// show them, but deliberately have no text spelling: a file names the thing
// they point at beside the table rather than through it.

#include "core/abi/cvar.hpp"
#include "core/abi/handles.hpp"
#include "core/math.hpp"

#include <cmath>
#include <cstdint>
#include <expected>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace colby::core::abi {

	/// which kind of value a field holds. the payload of a word kind lives in
	/// Kind rather than in this tag, because c++ has no enum associated data.
	enum class KindTag : std::uint8_t {
		Bool,
		Int,
		Float,
		Text,
		Vec2,
		Vec3,
		Quat,
		Color,
		Word,
		Entity,
		Body,
		Joint,
		Pose,
		Mesh,
		Material,
		Texture,
	};

	/// the spellings a word kind may take.
	using Words = std::span<const std::string_view>;

	/// what kind of value a field holds.
	struct Kind {
		KindTag tag = KindTag::Bool;
		Words list{};

		[[nodiscard]] static constexpr Kind Bool() {
			return {KindTag::Bool, {}};
		}
		[[nodiscard]] static constexpr Kind Int() {
			return {KindTag::Int, {}};
		}
		[[nodiscard]] static constexpr Kind Float() {
			return {KindTag::Float, {}};
		}
		[[nodiscard]] static constexpr Kind Text() {
			return {KindTag::Text, {}};
		}
		[[nodiscard]] static constexpr Kind Vec2() {
			return {KindTag::Vec2, {}};
		}
		[[nodiscard]] static constexpr Kind Vec3() {
			return {KindTag::Vec3, {}};
		}
		[[nodiscard]] static constexpr Kind Quat() {
			return {KindTag::Quat, {}};
		}
		[[nodiscard]] static constexpr Kind Color() {
			return {KindTag::Color, {}};
		}
		[[nodiscard]] static constexpr Kind Word(Words words) {
			return {KindTag::Word, words};
		}
		[[nodiscard]] static constexpr Kind Entity() {
			return {KindTag::Entity, {}};
		}
		[[nodiscard]] static constexpr Kind Body() {
			return {KindTag::Body, {}};
		}
		[[nodiscard]] static constexpr Kind Joint() {
			return {KindTag::Joint, {}};
		}
		[[nodiscard]] static constexpr Kind Pose() {
			return {KindTag::Pose, {}};
		}
		[[nodiscard]] static constexpr Kind Mesh() {
			return {KindTag::Mesh, {}};
		}
		[[nodiscard]] static constexpr Kind Material() {
			return {KindTag::Material, {}};
		}
		[[nodiscard]] static constexpr Kind Texture() {
			return {KindTag::Texture, {}};
		}

		/// whether this is a handle into one of the world's tables.
		[[nodiscard]] constexpr bool is_reference() const {
			return tag == KindTag::Entity || tag == KindTag::Body || tag == KindTag::Joint || tag == KindTag::Pose ||
				   tag == KindTag::Mesh || tag == KindTag::Material || tag == KindTag::Texture;
		}

		/// the words a word kind may be, or none for any other kind.
		[[nodiscard]] constexpr Words words() const {
			return tag == KindTag::Word ? list : Words{};
		}

		/// which of a word kind's words this is, if it is one of them.
		[[nodiscard]] constexpr std::optional<std::uint32_t> word(std::string_view word) const {
			const Words spelled = words();
			for (std::size_t index = 0; index < spelled.size(); ++index) {
				if (spelled[index] == word) {
					return static_cast<std::uint32_t>(index);
				}
			}
			return std::nullopt;
		}

		/// what to call a value of this kind in a message.
		[[nodiscard]] constexpr const char* name() const {
			switch (tag) {
			case KindTag::Bool:
				return "true or false";
			case KindTag::Int:
				return "a whole number";
			case KindTag::Float:
				return "a number";
			case KindTag::Text:
				return "text";
			case KindTag::Vec2:
				return "two numbers";
			case KindTag::Vec3:
				return "three numbers";
			case KindTag::Quat:
				return "a rotation, four numbers xyzw";
			case KindTag::Color:
				return "a color, three numbers";
			case KindTag::Word:
				return "one of a few words";
			case KindTag::Entity:
				return "an entity";
			case KindTag::Body:
				return "a body";
			case KindTag::Joint:
				return "a joint";
			case KindTag::Pose:
				return "a pose";
			case KindTag::Mesh:
				return "a mesh";
			case KindTag::Material:
				return "a material";
			case KindTag::Texture:
				return "a texture";
			}
			return "nothing";
		}

		[[nodiscard]] constexpr bool operator==(const Kind& other) const {
			if (tag != other.tag || list.size() != other.list.size()) {
				return false;
			}
			for (std::size_t index = 0; index < list.size(); ++index) {
				if (list[index] != other.list[index]) {
					return false;
				}
			}
			return true;
		}
	};

	namespace detail {

		/// distinct storage wrappers for variants whose payload type would
		/// otherwise repeat. they are implementation details of Value.
		struct ColorHeld {
			Vec3 value{};
			[[nodiscard]] bool operator==(const ColorHeld&) const = default;
		};

		struct WordHeld {
			std::uint32_t value = 0;
			[[nodiscard]] bool operator==(const WordHeld&) const = default;
		};

	} // namespace detail

	/// what a field holds, read out or about to be written in.
	class Value {
	public:
		Value() = default;

		[[nodiscard]] static Value Bool(bool held) {
			return Value(held);
		}
		[[nodiscard]] static Value Int(std::int64_t held) {
			return Value(held);
		}
		[[nodiscard]] static Value Float(float held) {
			return Value(held);
		}
		[[nodiscard]] static Value Text(std::string held) {
			return Value(std::move(held));
		}
		[[nodiscard]] static Value Vec2(core::Vec2 held) {
			return Value(held);
		}
		[[nodiscard]] static Value Vec3(core::Vec3 held) {
			return Value(held);
		}
		[[nodiscard]] static Value Quat(core::Quat held) {
			return Value(held);
		}
		[[nodiscard]] static Value Color(core::Vec3 held) {
			return Value(detail::ColorHeld{held});
		}
		[[nodiscard]] static Value Word(std::uint32_t held) {
			return Value(detail::WordHeld{held});
		}
		[[nodiscard]] static Value Entity(EntityId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Body(BodyId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Joint(JointId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Pose(PoseId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Mesh(MeshId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Material(MaterialId held) {
			return Value(held);
		}
		[[nodiscard]] static Value Texture(TextureId held) {
			return Value(held);
		}

		/// whether this is a value of that kind. a word value is of every word
		/// kind; the field checks the index against its own list when written.
		[[nodiscard]] bool is(Kind kind) const {
			if (kind.tag == KindTag::Word) {
				return std::holds_alternative<detail::WordHeld>(held_);
			}
			return tag() == kind.tag;
		}

		/// which kind this value is.
		[[nodiscard]] KindTag tag() const {
			switch (held_.index()) {
			case 0:
				return KindTag::Bool;
			case 1:
				return KindTag::Int;
			case 2:
				return KindTag::Float;
			case 3:
				return KindTag::Text;
			case 4:
				return KindTag::Vec2;
			case 5:
				return KindTag::Vec3;
			case 6:
				return KindTag::Quat;
			case 7:
				return KindTag::Color;
			case 8:
				return KindTag::Word;
			case 9:
				return KindTag::Entity;
			case 10:
				return KindTag::Body;
			case 11:
				return KindTag::Joint;
			case 12:
				return KindTag::Pose;
			case 13:
				return KindTag::Mesh;
			case 14:
				return KindTag::Material;
			default:
				return KindTag::Texture;
			}
		}

		/// whether every number in it is one that can be written down.
		[[nodiscard]] bool is_finite() const {
			if (const auto* held = std::get_if<float>(&held_)) {
				return std::isfinite(*held);
			}
			if (const auto* held = std::get_if<core::Vec3>(&held_)) {
				return std::isfinite(held->x) && std::isfinite(held->y) && std::isfinite(held->z);
			}
			if (const auto* held = std::get_if<core::Quat>(&held_)) {
				return std::isfinite(held->x) && std::isfinite(held->y) && std::isfinite(held->z) &&
					   std::isfinite(held->w);
			}
			if (const auto* held = std::get_if<detail::ColorHeld>(&held_)) {
				return std::isfinite(held->value.x) && std::isfinite(held->value.y) && std::isfinite(held->value.z);
			}
			return true;
		}

		/// the variant storage. public inspection is deliberate here: record
		/// serialization is the consumer and adding sixteen narrow accessors
		/// would only duplicate what the variant already is.
		[[nodiscard]] const std::variant<bool, std::int64_t, float, std::string, core::Vec2, core::Vec3, core::Quat,
										 detail::ColorHeld, detail::WordHeld, EntityId, BodyId, JointId, PoseId, MeshId,
										 MaterialId, TextureId>&
		storage() const {
			return held_;
		}

		[[nodiscard]] bool operator==(const Value&) const = default;

	private:
		explicit Value(bool held): held_(held) { }
		explicit Value(std::int64_t held): held_(held) { }
		explicit Value(float held): held_(held) { }
		explicit Value(std::string&& held): held_(std::move(held)) { }
		explicit Value(core::Vec2 held): held_(held) { }
		explicit Value(core::Vec3 held): held_(held) { }
		explicit Value(core::Quat held): held_(held) { }
		explicit Value(detail::ColorHeld held): held_(held) { }
		explicit Value(detail::WordHeld held): held_(held) { }
		explicit Value(EntityId held): held_(held) { }
		explicit Value(BodyId held): held_(held) { }
		explicit Value(JointId held): held_(held) { }
		explicit Value(PoseId held): held_(held) { }
		explicit Value(MeshId held): held_(held) { }
		explicit Value(MaterialId held): held_(held) { }
		explicit Value(TextureId held): held_(held) { }

		std::variant<bool, std::int64_t, float, std::string, core::Vec2, core::Vec3, core::Quat, detail::ColorHeld,
					 detail::WordHeld, EntityId, BodyId, JointId, PoseId, MeshId, MaterialId, TextureId>
			held_ = false;
	};

	/// a console value is a field value; the four kinds are the same four.
	[[nodiscard]] inline Value value_from_cvar(const cvar::Value& value) {
		if (const auto* held = std::get_if<bool>(&value.storage())) {
			return Value::Bool(*held);
		}
		if (const auto* held = std::get_if<std::int64_t>(&value.storage())) {
			return Value::Int(*held);
		}
		if (const auto* held = std::get_if<float>(&value.storage())) {
			return Value::Float(*held);
		}
		return Value::Text(std::get<std::string>(value.storage()));
	}

	/// a field value is a console value only when it is one of the console's
	/// four kinds; the error carries the original value so nothing is lost.
	[[nodiscard]] inline std::expected<cvar::Value, Value> cvar_from_value(Value value) {
		if (const auto* held = std::get_if<bool>(&value.storage())) {
			return cvar::Value::boolean(*held);
		}
		if (const auto* held = std::get_if<std::int64_t>(&value.storage())) {
			return cvar::Value::integer(*held);
		}
		if (const auto* held = std::get_if<float>(&value.storage())) {
			return cvar::Value::number(*held);
		}
		if (const auto* held = std::get_if<std::string>(&value.storage())) {
			return cvar::Value::text(*held);
		}
		return std::unexpected(std::move(value));
	}

	/// one field of a record: its name, its kind, and the two functions that
	/// reach it.
	///
	/// plain function pointers rather than captures, because a table of these
	/// is constexpr data and nothing it points at may die with a module.
	template <class T>
	struct Field {
		/// what the field is called: the record's own field name.
		const char* name;

		/// one line saying what it is, for a tooltip or a listing.
		const char* help;

		/// what kind of value it holds.
		Kind kind;

		/// reads it.
		Value (*get)(const T&);

		/// writes it, refusing a value of another kind or a word past the list.
		bool (*set)(T&, Value);
	};

	namespace detail {

		template <class S>
		[[nodiscard]] Value read_field(const S& held) {
			if constexpr (std::is_same_v<S, bool>) {
				return Value::Bool(held);
			} else if constexpr (std::is_same_v<S, std::int64_t>) {
				return Value::Int(held);
			} else if constexpr (std::is_same_v<S, float>) {
				return Value::Float(held);
			} else if constexpr (std::is_same_v<S, std::string>) {
				return Value::Text(held);
			} else if constexpr (std::is_same_v<S, core::Vec2>) {
				return Value::Vec2(held);
			} else if constexpr (std::is_same_v<S, core::Vec3>) {
				return Value::Vec3(held);
			} else if constexpr (std::is_same_v<S, core::Quat>) {
				return Value::Quat(held);
			} else if constexpr (std::is_same_v<S, EntityId>) {
				return Value::Entity(held);
			} else if constexpr (std::is_same_v<S, BodyId>) {
				return Value::Body(held);
			} else if constexpr (std::is_same_v<S, JointId>) {
				return Value::Joint(held);
			} else if constexpr (std::is_same_v<S, PoseId>) {
				return Value::Pose(held);
			} else if constexpr (std::is_same_v<S, MeshId>) {
				return Value::Mesh(held);
			} else if constexpr (std::is_same_v<S, MaterialId>) {
				return Value::Material(held);
			} else if constexpr (std::is_same_v<S, TextureId>) {
				return Value::Texture(held);
			} else {
				static_assert(sizeof(S) == 0, "no field value exists for this member type");
			}
		}

		template <class S>
		[[nodiscard]] Value read_field_value(Kind kind, const S& held) {
			if constexpr (std::is_same_v<S, core::Vec3>) {
				if (kind.tag == KindTag::Color) {
					return Value::Color(held);
				}
			}
			return read_field(held);
		}

		template <class S>
		[[nodiscard]] bool write_field(S& target, const Value& value) {
			if constexpr (std::is_same_v<S, bool>) {
				if (const auto* held = std::get_if<bool>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, std::int64_t>) {
				if (const auto* held = std::get_if<std::int64_t>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, float>) {
				if (const auto* held = std::get_if<float>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, std::string>) {
				if (const auto* held = std::get_if<std::string>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, core::Vec2>) {
				if (const auto* held = std::get_if<core::Vec2>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, core::Vec3>) {
				if (const auto* held = std::get_if<core::Vec3>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, core::Quat>) {
				if (const auto* held = std::get_if<core::Quat>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, EntityId>) {
				if (const auto* held = std::get_if<EntityId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, BodyId>) {
				if (const auto* held = std::get_if<BodyId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, JointId>) {
				if (const auto* held = std::get_if<JointId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, PoseId>) {
				if (const auto* held = std::get_if<PoseId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, MeshId>) {
				if (const auto* held = std::get_if<MeshId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, MaterialId>) {
				if (const auto* held = std::get_if<MaterialId>(&value.storage())) {
					target = *held;
					return true;
				}
			} else if constexpr (std::is_same_v<S, TextureId>) {
				if (const auto* held = std::get_if<TextureId>(&value.storage())) {
					target = *held;
					return true;
				}
			}
			return false;
		}

		template <class S>
		[[nodiscard]] bool write_field_value(Kind kind, S& target, const Value& value) {
			if constexpr (std::is_same_v<S, core::Vec3>) {
				if (kind.tag == KindTag::Color) {
					if (const auto* held = std::get_if<ColorHeld>(&value.storage())) {
						target = held->value;
						return true;
					}
					return false;
				}
			}
			return write_field(target, value);
		}

	} // namespace detail

} // namespace colby::core::abi

/// one row of a field table, for a field whose type is the value's own.
/// @param record_type - the struct the field belongs to
/// @param member - the member access, which may itself be dotted
/// @param kind_expression - the Kind value
/// @param field_name - the spelling the table exposes
/// @param help_text - one line of help
#define COLBY_ABI_FIELD(record_type, member, kind_expression, field_name, help_text)                         \
	::colby::core::abi::Field<record_type> {                                                                 \
		field_name, help_text, kind_expression,                                                              \
			[](const record_type& record) -> ::colby::core::abi::Value {                                     \
				return ::colby::core::abi::detail::read_field_value(kind_expression, record.member);         \
			},                                                                                               \
			[](record_type& record, ::colby::core::abi::Value value) -> bool {                               \
				return ::colby::core::abi::detail::write_field_value(kind_expression, record.member, value); \
			}                                                                                                \
	}

/// one row for a field that is one of a few words. AT turns an index into an
/// optional enum value and INDEX turns the enum value back into its index.
#define COLBY_ABI_WORD_FIELD(record_type, member, words, at, index, field_name, help_text)              \
	::colby::core::abi::Field<record_type> {                                                            \
		field_name, help_text, ::colby::core::abi::Kind::Word(words),                                   \
			[](const record_type& record) -> ::colby::core::abi::Value {                                \
				return ::colby::core::abi::Value::Word(index(record.member));                           \
			},                                                                                          \
			[](record_type& record, ::colby::core::abi::Value value) -> bool {                          \
				const auto* held = std::get_if<::colby::core::abi::detail::WordHeld>(&value.storage()); \
				if (held == nullptr) {                                                                  \
					return false;                                                                       \
				}                                                                                       \
				const auto decoded = at(held->value);                                                   \
				if (!decoded.has_value()) {                                                             \
					return false;                                                                       \
				}                                                                                       \
				record.member = *decoded;                                                               \
				return true;                                                                            \
			}                                                                                           \
	}
