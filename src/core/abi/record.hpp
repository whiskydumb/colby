#pragma once

// what an entity carries that the engine does not have to know the type of.
//
// a row is a name, a kind and an offset, never a function pointer into a
// module. every entity carries every declared record at its default until
// something writes it, and everything written down is carried by name so a
// reload can change a struct around its values.

#include "core/abi/cvar.hpp"
#include "core/abi/field.hpp"
#include "core/abi/names.hpp"
#include "core/api.hpp"
#include "core/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace colby::core::abi {

	/// how many records one world may declare.
	inline constexpr std::size_t MAX_RECORDS = 16;

	/// how many four-byte words one record may be.
	inline constexpr std::size_t MAX_WORDS = 32;

	/// how many fields one record may have.
	inline constexpr std::size_t MAX_ROWS = 32;

	/// how many bytes one word is.
	inline constexpr std::size_t RECORD_WORD = 4;

	/// how the editor draws a field of a record, when it draws one at all.
	enum class Draw : std::uint8_t {
		/// nothing: the field is a number in a panel and that is all.
		None,

		/// how far something reaches, in world units. only a float.
		Radius,

		/// a place in the thing's own space. only a Vec3.
		Point,
	};

	/// the word a draw is named by in a message.
	[[nodiscard]] constexpr const char* draw_word(Draw draw) {
		switch (draw) {
		case Draw::None:
			return "nothing";
		case Draw::Radius:
			return "a radius";
		case Draw::Point:
			return "a place";
		}
		return "nothing";
	}

	/// whether a field of this kind can be drawn this way.
	[[nodiscard]] constexpr bool draw_fits(Draw draw, Kind kind) {
		switch (draw) {
		case Draw::None:
			return true;
		case Draw::Radius:
			return kind.tag == KindTag::Float;
		case Draw::Point:
			return kind.tag == KindTag::Vec3;
		}
		return false;
	}

	/// one field of a record: what it is called, what it holds, where it sits,
	/// and how the editor draws it.
	struct Row {
		/// the struct's own field name: a file's key and an inspector's label.
		const char* name;

		/// one line saying what it is.
		const char* help;

		/// what it holds.
		Kind kind;

		/// where it starts in the struct, in bytes.
		std::size_t offset;

		/// how the editor draws it.
		Draw draw = Draw::None;

		/// the same row drawn another way, for use in constexpr row tables.
		[[nodiscard]] constexpr Row drawn(Draw how) const {
			Row copy = *this;
			copy.draw = how;
			return copy;
		}
	};

	/// one record type: its name, fields and default, still typed.
	template <class T>
	struct Record {
		/// what the record is called: lowercase letters, digits and underscores.
		const char* name;

		/// one line saying what it is.
		const char* help;

		/// its fields, in the order an inspector and a file list them.
		std::span<const Row> rows;

		/// what every entity's copy starts as.
		T default_value;

		static_assert(std::is_trivially_copyable_v<T>, "a record is plain data");
		static_assert(std::is_standard_layout_v<T>, "a record's offsets must mean the same thing everywhere");

		/// its name and its fields, without the type it is declared over.
		[[nodiscard]] constexpr struct RecordShape shape() const;
	};

	/// a record's name and its fields: what a reader that never holds one needs.
	/// named RecordShape rather than rust's record::Shape because the flat abi
	/// namespace also carries physics::Shape.
	struct RecordShape {
		/// what the record is called.
		const char* name;

		/// its fields.
		std::span<const Row> rows;
	};

	template <class T>
	[[nodiscard]] constexpr RecordShape Record<T>::shape() const {
		return RecordShape{name, rows};
	}

	namespace detail {

		/// checks that a row's kind storage matches the struct member type.
		template <class RecordType, class Expected, class Actual>
		[[nodiscard]] consteval std::size_t checked_offset(std::size_t offset, Actual RecordType::* member) {
			(void)member;
			static_assert(std::is_same_v<Expected, Actual>, "a row's kind does not match its member's storage");
			return offset;
		}

	} // namespace detail

	/// a value written down without a kind, the way a file spells one.
	class Spelled {
	public:
		Spelled() = default;

		/// true or false: a flag.
		[[nodiscard]] static Spelled Truth(bool held) {
			return Spelled(held);
		}

		/// one number: a whole number or a number.
		[[nodiscard]] static Spelled Number(double held) {
			return Spelled(held);
		}

		/// two to four numbers.
		[[nodiscard]] static Spelled Numbers(std::vector<float> held) {
			return Spelled(std::move(held));
		}

		/// one of a field's words, by spelling rather than place.
		[[nodiscard]] static Spelled Word(std::string held) {
			return Spelled(std::move(held));
		}

		/// the variant storage.
		[[nodiscard]] const std::variant<bool, double, std::vector<float>, std::string>& storage() const {
			return held_;
		}

		[[nodiscard]] bool operator==(const Spelled&) const = default;

	private:
		explicit Spelled(bool held): held_(held) { }
		explicit Spelled(double held): held_(held) { }
		explicit Spelled(std::vector<float>&& held): held_(std::move(held)) { }
		explicit Spelled(std::string&& held): held_(std::move(held)) { }

		std::variant<bool, double, std::vector<float>, std::string> held_ = false;
	};

	/// one field of one record on one entity, written down by name.
	struct Noted {
		/// which record.
		std::string record;

		/// which of its fields.
		std::string field;

		/// what it holds.
		Spelled value;

		[[nodiscard]] bool operator==(const Noted&) const = default;
	};

	/// why a written value was not taken.
	enum class Why : std::uint8_t {
		/// the record has no field of that name.
		Missing,

		/// it has one, and the value is not something it holds.
		Unfit,
	};

	/// a value written down that no declared record could take.
	struct Refused {
		/// the record it named.
		std::string record;

		/// the field it named.
		std::string field;

		/// why it was not taken.
		Why why = Why::Missing;

		[[nodiscard]] bool operator==(const Refused&) const = default;
	};

	/// what a declaration came to.
	struct Declared {
		/// how many values already in the world it took.
		std::size_t kept = 0;

		/// what it could not take.
		std::vector<Refused> refused;

		[[nodiscard]] bool operator==(const Declared&) const = default;
	};

	/// which kind a declared column holds. word carries its copied spellings.
	enum class ColumnKindTag : std::uint8_t {
		Bool,
		Int,
		Float,
		Vec2,
		Vec3,
		Color,
		Quat,
		Word,
	};

	/// what a declared field holds, as the host keeps it.
	struct ColumnKind {
		ColumnKindTag tag = ColumnKindTag::Bool;
		std::vector<std::string> list;

		[[nodiscard]] static ColumnKind boolean() {
			return {ColumnKindTag::Bool, {}};
		}
		[[nodiscard]] static ColumnKind integer() {
			return {ColumnKindTag::Int, {}};
		}
		[[nodiscard]] static ColumnKind number() {
			return {ColumnKindTag::Float, {}};
		}
		[[nodiscard]] static ColumnKind vector2() {
			return {ColumnKindTag::Vec2, {}};
		}
		[[nodiscard]] static ColumnKind vector3() {
			return {ColumnKindTag::Vec3, {}};
		}
		[[nodiscard]] static ColumnKind color() {
			return {ColumnKindTag::Color, {}};
		}
		[[nodiscard]] static ColumnKind rotation() {
			return {ColumnKindTag::Quat, {}};
		}
		[[nodiscard]] static ColumnKind word(std::vector<std::string> words) {
			return {ColumnKindTag::Word, std::move(words)};
		}

		/// the kind a row declares, or nothing for one a record cannot hold.
		[[nodiscard]] COLBY_CORE_API static std::optional<ColumnKind> of(Kind kind);

		/// how many words a value of this kind takes.
		[[nodiscard]] constexpr std::size_t width() const {
			switch (tag) {
			case ColumnKindTag::Bool:
			case ColumnKindTag::Int:
			case ColumnKindTag::Float:
			case ColumnKindTag::Word:
				return 1;
			case ColumnKindTag::Vec2:
				return 2;
			case ColumnKindTag::Vec3:
			case ColumnKindTag::Color:
				return 3;
			case ColumnKindTag::Quat:
				return 4;
			}
			return 0;
		}

		/// the words a word may be, or none for any other kind.
		[[nodiscard]] const std::vector<std::string>& words() const {
			return list;
		}

		[[nodiscard]] bool operator==(const ColumnKind&) const = default;
	};

	/// whether a spelled value is one a field of this kind could hold.
	[[nodiscard]] COLBY_CORE_API bool fits(Kind kind, const Spelled& value);

	/// one field of a declared record, as the host keeps it.
	class Column {
	public:
		Column(std::string name, std::string help, ColumnKind kind, std::size_t at, Draw draw)
			: name_(std::move(name)), help_(std::move(help)), kind_(std::move(kind)), at_(at), draw_(draw) { }

		/// what it is called.
		[[nodiscard]] const std::string& name() const {
			return name_;
		}

		/// one line saying what it is.
		[[nodiscard]] const std::string& help() const {
			return help_;
		}

		/// what it holds.
		[[nodiscard]] const ColumnKind& kind() const {
			return kind_;
		}

		/// how the editor draws it.
		[[nodiscard]] Draw draw() const {
			return draw_;
		}

		/// which word of one record it starts at.
		[[nodiscard]] std::size_t at() const {
			return at_;
		}

		/// the words its value takes up in one record.
		[[nodiscard]] std::size_t end() const {
			return at_ + kind_.width();
		}

	private:
		friend class Records;

		std::string name_;
		std::string help_;
		ColumnKind kind_;
		std::size_t at_;
		Draw draw_;
	};

	/// one declared record: its fields, its default, and every slot's copy.
	class Table {
	public:
		Table() = default;
		Table(std::string name, std::string help, std::vector<Column> columns, std::size_t words,
			  std::vector<std::uint32_t> default_words, cvar::Owner owner)
			: name_(std::move(name)), help_(std::move(help)), columns_(std::move(columns)), words_(words),
			  default_(std::move(default_words)), owner_(owner) { }

		/// what it is called.
		[[nodiscard]] const std::string& name() const {
			return name_;
		}

		/// one line saying what it is.
		[[nodiscard]] const std::string& help() const {
			return help_;
		}

		/// its fields, in the order they were declared.
		[[nodiscard]] const std::vector<Column>& columns() const {
			return columns_;
		}

		/// who declared it.
		[[nodiscard]] cvar::Owner owner() const {
			return owner_;
		}

		/// how many four-byte words one record is.
		[[nodiscard]] std::size_t words() const {
			return words_;
		}

	private:
		friend class Records;

		[[nodiscard]] COLBY_CORE_API const std::uint32_t* slot(std::size_t slot) const;
		[[nodiscard]] COLBY_CORE_API std::uint32_t* slot_mut(std::size_t slot);
		[[nodiscard]] bool same_shape(const Table& other) const;
		[[nodiscard]] std::vector<Noted> noted(std::size_t slot) const;
		[[nodiscard]] std::optional<Why> take(std::size_t slot, const Noted& noted);

		std::string name_;
		std::string help_;
		std::vector<Column> columns_;
		std::size_t words_ = 0;
		std::vector<std::uint32_t> default_;
		cvar::Owner owner_ = cvar::Owner::Engine;
		bool stale_ = false;
		std::vector<std::uint32_t> values_;
	};

	/// every declared record, and every slot's copy of each.
	class Records {
	public:
		Records() = default;

		/// declares a record, or declares it again.
		///
		/// other fields across a reload take what the old record held by name
		/// onto the new defaults. other fields within one build are refused.
		template <class T>
		[[nodiscard]] core::Result<Declared> declare(const Record<T>& record) {
			static_assert(alignof(T) <= RECORD_WORD, "a record may not be aligned past one word");
			static_assert(sizeof(T) % RECORD_WORD == 0, "a record is a whole number of words");
			return declare_bytes(record.name, record.help, record.rows, sizeof(T), alignof(T), &record.default_value);
		}

		/// marks everything declared from here on as one owner's.
		void attribute(cvar::Owner owner) {
			owner_ = owner;
		}

		/// marks the game module's records, because the module is going.
		COLBY_CORE_API void forget_module();

		/// takes away what the reloaded module did not declare again.
		COLBY_CORE_API void sweep();

		/// every declared record, in the order it was declared.
		[[nodiscard]] const std::vector<Table>& tables() const {
			return tables_;
		}

		/// adds a slot, holding every record's default and nothing waiting.
		COLBY_CORE_API void push();

		/// sizes every record for a restore, each slot at every default.
		COLBY_CORE_API void reset(std::size_t slots);

		/// puts one slot back to every default, with nothing waiting.
		COLBY_CORE_API void clear(std::size_t slot);

		/// one slot's record, as the struct it was declared over.
		template <class T>
		[[nodiscard]] const T* view(const Record<T>& record, std::size_t slot) const {
			const Table* table = table_for(record.name, sizeof(T));
			if (table == nullptr) {
				return nullptr;
			}
			const std::uint32_t* words = table->slot(slot);
			if (words == nullptr) {
				return nullptr;
			}
			return std::launder(reinterpret_cast<const T*>(words));
		}

		/// one slot's record, to change.
		template <class T>
		[[nodiscard]] T* view_mut(const Record<T>& record, std::size_t slot) {
			Table* table = table_for(record.name, sizeof(T));
			if (table == nullptr) {
				return nullptr;
			}
			std::uint32_t* words = table->slot_mut(slot);
			if (words == nullptr) {
				return nullptr;
			}
			return std::launder(reinterpret_cast<T*>(words));
		}

		/// every slot's record, in slot order, as the struct it was declared over.
		template <class T>
		[[nodiscard]] std::span<const T> column(const Record<T>& record) const {
			const Table* table = table_for(record.name, sizeof(T));
			if (table == nullptr) {
				return {};
			}
			const auto* first = std::launder(reinterpret_cast<const T*>(table->values_.data()));
			return {first, table->values_.size() / table->words_};
		}

		/// one field of one slot's record, whatever it holds.
		[[nodiscard]] COLBY_CORE_API std::optional<Value> field(std::size_t table, std::size_t column,
																std::size_t slot) const;

		/// writes one field of one slot's record.
		COLBY_CORE_API bool set_field(std::size_t table, std::size_t column, std::size_t slot, const Value& value);

		/// what one slot holds that is worth writing down, by name.
		[[nodiscard]] COLBY_CORE_API std::vector<Noted> noted(std::size_t slot) const;

		/// what waits in one slot for a record nobody has declared.
		[[nodiscard]] COLBY_CORE_API std::span<const Noted> waiting(std::size_t slot) const;

		/// puts written values into one slot.
		COLBY_CORE_API std::vector<Refused> note(std::size_t slot, std::span<const Noted> noted);

	private:
		[[nodiscard]] COLBY_CORE_API core::Result<Declared> declare_bytes(std::string_view name, std::string_view help,
																		  std::span<const Row> rows, std::size_t size,
																		  std::size_t alignment,
																		  const void* default_value);
		[[nodiscard]] COLBY_CORE_API std::optional<Refused> put(std::size_t slot, const Noted& one);
		[[nodiscard]] COLBY_CORE_API core::Result<Declared> again(std::size_t index, Table table);
		COLBY_CORE_API void claim(std::size_t index, Declared& declared);
		[[nodiscard]] COLBY_CORE_API Table* table_for(std::string_view name, std::size_t size);
		[[nodiscard]] COLBY_CORE_API const Table* table_for(std::string_view name, std::size_t size) const;

		std::vector<Table> tables_;
		std::vector<std::vector<Noted>> waiting_;
		cvar::Owner owner_ = cvar::Owner::Engine;
	};

	/// says once what a load or a declaration could not take.
	COLBY_CORE_API void report(std::span<const Refused> refused, std::string_view during);

	/// whether a record or a field may be called this.
	[[nodiscard]] COLBY_CORE_API bool is_name(std::string_view name);

	using RecordVec2 = std::array<float, 2>;
	using RecordVec3 = std::array<float, 3>;
	using RecordVec4 = std::array<float, 4>;

} // namespace colby::core::abi

#define COLBY_ABI_ROW_STORED(kind_expression, stored_type, record_type, field, help_text)                      \
	::colby::core::abi::Row {                                                                                  \
		#field, help_text, kind_expression,                                                                    \
			::colby::core::abi::detail::checked_offset<record_type, stored_type>(offsetof(record_type, field), \
																				 &record_type::field),         \
			::colby::core::abi::Draw::None                                                                     \
	}

/// one row of a record, out of the struct's own field.
#define COLBY_ABI_ROW_BOOL(record_type, field, help_text) \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Bool(), std::uint32_t, record_type, field, help_text)
#define COLBY_ABI_ROW_INT(record_type, field, help_text) \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Int(), std::int32_t, record_type, field, help_text)
#define COLBY_ABI_ROW_FLOAT(record_type, field, help_text) \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Float(), float, record_type, field, help_text)
#define COLBY_ABI_ROW_VEC2(record_type, field, help_text)                                                      \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Vec2(), ::colby::core::abi::RecordVec2, record_type, field, \
						 help_text)
#define COLBY_ABI_ROW_VEC3(record_type, field, help_text)                                                      \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Vec3(), ::colby::core::abi::RecordVec3, record_type, field, \
						 help_text)
#define COLBY_ABI_ROW_COLOR(record_type, field, help_text)                                                      \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Color(), ::colby::core::abi::RecordVec3, record_type, field, \
						 help_text)
#define COLBY_ABI_ROW_QUAT(record_type, field, help_text)                                                      \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Quat(), ::colby::core::abi::RecordVec4, record_type, field, \
						 help_text)
#define COLBY_ABI_ROW_WORD(words, record_type, field, help_text) \
	COLBY_ABI_ROW_STORED(::colby::core::abi::Kind::Word(words), std::uint32_t, record_type, field, help_text)
