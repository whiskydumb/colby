#include "core/abi/record.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>

namespace colby::core::abi {

	namespace {

		[[nodiscard]] std::optional<std::int32_t> whole(double number) {
			constexpr auto LOWEST = static_cast<double>(std::numeric_limits<std::int32_t>::min());
			constexpr auto HIGHEST = static_cast<double>(std::numeric_limits<std::int32_t>::max());
			if (number < LOWEST || number > HIGHEST || std::trunc(number) != number) {
				return std::nullopt;
			}
			return static_cast<std::int32_t>(number);
		}

		[[nodiscard]] std::optional<float> narrowed(double number) {
			if (!std::isfinite(number) || std::abs(number) > static_cast<double>(std::numeric_limits<float>::max())) {
				return std::nullopt;
			}
			return static_cast<float>(number);
		}

		void put_numbers(std::array<std::uint32_t, 4>& words, std::span<const float> numbers) {
			auto word = words.begin();
			auto number = numbers.begin();
			for (; word != words.end() && number != numbers.end(); ++word, ++number) {
				*word = std::bit_cast<std::uint32_t>(*number);
			}
		}

		[[nodiscard]] bool normalized(std::span<const float> numbers) {
			if (numbers.size() != 4) {
				return false;
			}
			auto at = numbers.begin();
			const float x = *at++;
			const float y = *at++;
			const float z = *at++;
			const float w = *at;
			const float length_squared = (x * x) + (y * y) + (z * z) + (w * w);
			return std::abs(length_squared - 1.0F) <= 2.0e-4F;
		}

		/// a field's words, spelled. a word past the end of its list has no
		/// spelling and is left out, which reads back as the default.
		[[nodiscard]] std::optional<Spelled> spell(const ColumnKind& kind, std::span<const std::uint32_t> words) {
			if (words.empty()) {
				return std::nullopt;
			}

			const std::uint32_t first = words.front();
			switch (kind.tag) {
			case ColumnKindTag::Bool:
				return Spelled::Truth(first != 0);
			case ColumnKindTag::Int:
				return Spelled::Number(static_cast<double>(std::bit_cast<std::int32_t>(first)));
			case ColumnKindTag::Float:
				return Spelled::Number(static_cast<double>(std::bit_cast<float>(first)));
			case ColumnKindTag::Vec2:
			case ColumnKindTag::Vec3:
			case ColumnKindTag::Color:
			case ColumnKindTag::Quat: {
				std::vector<float> numbers;
				numbers.reserve(kind.width());
				for (std::size_t index = 0; index < kind.width() && index < words.size(); ++index) {
					numbers.push_back(std::bit_cast<float>(words[index]));
				}
				return Spelled::Numbers(std::move(numbers));
			}
			case ColumnKindTag::Word:
				if (first >= kind.list.size()) {
					return std::nullopt;
				}
				return Spelled::Word(kind.list[first]);
			}
			return std::nullopt;
		}

		/// a spelled value as a field's words, if the field holds a value like it.
		[[nodiscard]] std::optional<std::array<std::uint32_t, 4>> fit(const ColumnKind& kind, const Spelled& value) {
			std::array<std::uint32_t, 4> words{};

			switch (kind.tag) {
			case ColumnKindTag::Bool:
				if (const auto* truth = std::get_if<bool>(&value.storage())) {
					words[0] = *truth ? 1U : 0U;
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Int:
				if (const auto* number = std::get_if<double>(&value.storage())) {
					if (const auto held = whole(*number)) {
						words[0] = std::bit_cast<std::uint32_t>(*held);
						return words;
					}
				}
				return std::nullopt;
			case ColumnKindTag::Float:
				if (const auto* number = std::get_if<double>(&value.storage())) {
					if (const auto held = narrowed(*number)) {
						words[0] = std::bit_cast<std::uint32_t>(*held);
						return words;
					}
				}
				return std::nullopt;
			case ColumnKindTag::Vec2:
			case ColumnKindTag::Vec3:
			case ColumnKindTag::Color:
			case ColumnKindTag::Quat:
				if (const auto* numbers = std::get_if<std::vector<float>>(&value.storage())) {
					if (numbers->size() != kind.width() ||
						!std::ranges::all_of(*numbers, [](float number) { return std::isfinite(number); })) {
						return std::nullopt;
					}
					if (kind.tag == ColumnKindTag::Quat && !normalized(*numbers)) {
						return std::nullopt;
					}
					put_numbers(words, *numbers);
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Word:
				if (const auto* word = std::get_if<std::string>(&value.storage())) {
					for (std::size_t index = 0; index < kind.list.size(); ++index) {
						if (kind.list[index] == *word) {
							words[0] = static_cast<std::uint32_t>(index);
							return words;
						}
					}
				}
				return std::nullopt;
			}
			return std::nullopt;
		}

		[[nodiscard]] std::optional<float> number_at(std::span<const std::uint32_t> words, std::size_t index) {
			if (index >= words.size()) {
				return std::nullopt;
			}
			return std::bit_cast<float>(words[index]);
		}

		/// a field's words as a value an inspector edits.
		[[nodiscard]] std::optional<Value> value_of(const ColumnKind& kind, std::span<const std::uint32_t> words) {
			if (words.size() < kind.width()) {
				return std::nullopt;
			}

			switch (kind.tag) {
			case ColumnKindTag::Bool:
				return Value::Bool(words.front() != 0);
			case ColumnKindTag::Int:
				return Value::Int(static_cast<std::int64_t>(std::bit_cast<std::int32_t>(words.front())));
			case ColumnKindTag::Float:
				return Value::Float(std::bit_cast<float>(words.front()));
			case ColumnKindTag::Vec2: {
				const auto x = number_at(words, 0);
				const auto y = number_at(words, 1);
				if (!x || !y) {
					return std::nullopt;
				}
				return Value::Vec2(Vec2(*x, *y));
			}
			case ColumnKindTag::Vec3:
			case ColumnKindTag::Color: {
				const auto x = number_at(words, 0);
				const auto y = number_at(words, 1);
				const auto z = number_at(words, 2);
				if (!x || !y || !z) {
					return std::nullopt;
				}
				const Vec3 held(*x, *y, *z);
				return kind.tag == ColumnKindTag::Color ? Value::Color(held) : Value::Vec3(held);
			}
			case ColumnKindTag::Quat: {
				const auto x = number_at(words, 0);
				const auto y = number_at(words, 1);
				const auto z = number_at(words, 2);
				const auto w = number_at(words, 3);
				if (!x || !y || !z || !w) {
					return std::nullopt;
				}
				// record bytes are xyzw, glam's order. glm's constructor is
				// wxyz, so this conversion is deliberately not aggregate order.
				return Value::Quat(Quat(*w, *x, *y, *z));
			}
			case ColumnKindTag::Word:
				return Value::Word(words.front());
			}
			return std::nullopt;
		}

		/// a value an inspector edited, as a field's words.
		[[nodiscard]] std::optional<std::array<std::uint32_t, 4>> words_of(const ColumnKind& kind, const Value& value) {
			std::array<std::uint32_t, 4> words{};

			switch (kind.tag) {
			case ColumnKindTag::Bool:
				if (const auto* held = std::get_if<bool>(&value.storage())) {
					words[0] = *held ? 1U : 0U;
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Int:
				if (const auto* held = std::get_if<std::int64_t>(&value.storage())) {
					if (*held < std::numeric_limits<std::int32_t>::min() ||
						*held > std::numeric_limits<std::int32_t>::max()) {
						return std::nullopt;
					}
					words[0] = std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(*held));
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Float:
				if (const auto* held = std::get_if<float>(&value.storage())) {
					words[0] = std::bit_cast<std::uint32_t>(*held);
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Vec2:
				if (const auto* held = std::get_if<Vec2>(&value.storage())) {
					put_numbers(words, std::array{held->x, held->y});
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Vec3:
				if (const auto* held = std::get_if<Vec3>(&value.storage())) {
					put_numbers(words, std::array{held->x, held->y, held->z});
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Color:
				if (const auto* held = std::get_if<detail::ColorHeld>(&value.storage())) {
					put_numbers(words, std::array{held->value.x, held->value.y, held->value.z});
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Quat:
				if (const auto* held = std::get_if<Quat>(&value.storage())) {
					put_numbers(words, std::array{held->x, held->y, held->z, held->w});
					return words;
				}
				return std::nullopt;
			case ColumnKindTag::Word:
				if (const auto* held = std::get_if<detail::WordHeld>(&value.storage())) {
					if (held->value >= kind.list.size()) {
						return std::nullopt;
					}
					words[0] = held->value;
					return words;
				}
				return std::nullopt;
			}
			return std::nullopt;
		}

		[[nodiscard]] core::Error module_error(std::string message) {
			COLBY_ERROR(message);
			return core::Error::module(std::move(message));
		}

		[[nodiscard]] const char* owner_word(cvar::Owner owner) {
			switch (owner) {
			case cvar::Owner::Engine:
				return "the engine";
			case cvar::Owner::Module:
				return "the game";
			case cvar::Owner::Script:
				return "a program";
			}
			return "nobody";
		}

		/// one row, checked against the record and the rows before it, and copied.
		[[nodiscard]] core::Result<Column> column_of(std::string_view record, const Row& row, std::vector<bool>& taken,
													 const std::vector<Column>& before) {
			const std::string_view field = row.name;
			if (!is_name(field) ||
				std::ranges::any_of(before, [&](const Column& column) { return column.name() == field; })) {
				return std::unexpected(module_error(std::format(
					"the record {} has a field called {}, which is not a name or is there twice", record, field)));
			}

			auto kind = ColumnKind::of(row.kind);
			if (!kind.has_value()) {
				return std::unexpected(module_error(std::format(
					"{}.{} holds {}; a record holds flags, numbers and words", record, field, row.kind.name())));
			}

			const std::vector<std::string>& words = kind->words();
			bool repeated = false;
			for (std::size_t index = 0; index < words.size(); ++index) {
				if (words[index].empty() ||
					std::find(words.begin(), words.begin() + static_cast<std::ptrdiff_t>(index), words[index]) !=
						words.begin() + static_cast<std::ptrdiff_t>(index)) {
					repeated = true;
				}
			}
			if (kind->tag == ColumnKindTag::Word && (words.empty() || repeated)) {
				return std::unexpected(module_error(
					std::format("{}.{} is one of a list of words that is empty, or holds one twice", record, field)));
			}

			const std::size_t at = row.offset / RECORD_WORD;
			const std::size_t width = kind->width();
			const bool aligned = row.offset % RECORD_WORD == 0;
			const bool inside = at <= taken.size() && width <= taken.size() - at;
			const bool overlaps = inside && std::any_of(taken.begin() + static_cast<std::ptrdiff_t>(at),
														taken.begin() + static_cast<std::ptrdiff_t>(at + width),
														[](bool held) { return held; });
			if (!aligned || !inside || overlaps) {
				return std::unexpected(module_error(
					std::format("{}.{} is at byte {}, which is not a whole word of the record or is another field's",
								record, field, row.offset)));
			}

			if (!draw_fits(row.draw, row.kind)) {
				return std::unexpected(module_error(std::format("{}.{} is drawn as {}, which is not what {} holds",
																record, field, draw_word(row.draw), row.kind.name())));
			}

			for (std::size_t index = at; index < at + width; ++index) {
				taken[index] = true;
			}

			return Column(std::string(field), row.help, std::move(*kind), at, row.draw);
		}

		/// a declaration, checked and copied into what the host keeps.
		[[nodiscard]] core::Result<Table> table_of(std::string_view name, std::string_view help,
												   std::span<const Row> rows, std::size_t size, std::size_t alignment,
												   const void* default_value, cvar::Owner owner) {
			if (!is_name(name)) {
				return std::unexpected(module_error(std::format(
					"a record is called {}; a record's name is lowercase letters, digits and underscores", name)));
			}

			if (size == 0 || size % RECORD_WORD != 0 || size > MAX_WORDS * RECORD_WORD || alignment > RECORD_WORD) {
				return std::unexpected(module_error(std::format(
					"the record {} is {} bytes; a record is one to {} four-byte words", name, size, MAX_WORDS)));
			}

			if (rows.empty() || rows.size() > MAX_ROWS) {
				return std::unexpected(module_error(
					std::format("the record {} has {} fields; a record has one to {}", name, rows.size(), MAX_ROWS)));
			}

			std::vector<bool> taken(size / RECORD_WORD, false);
			std::vector<Column> columns;
			columns.reserve(rows.size());
			for (const Row& row : rows) {
				auto column = column_of(name, row, taken, columns);
				if (!column.has_value()) {
					return std::unexpected(std::move(column.error()));
				}
				columns.push_back(std::move(*column));
			}

			std::vector<std::uint32_t> default_words(size / RECORD_WORD);
			std::memcpy(default_words.data(), default_value, size);

			for (const Column& column : columns) {
				const std::vector<std::string>& words = column.kind().words();
				const std::uint32_t index = column.at() < default_words.size() ? default_words[column.at()] : 0U;
				if (!words.empty() && index >= words.size()) {
					return std::unexpected(
						module_error(std::format("the record {} starts {} at word {}, which its list does not have",
												 name, column.name(), index)));
				}
			}

			return Table(std::string(name), std::string(help), std::move(columns), size / RECORD_WORD,
						 std::move(default_words), owner);
		}

	} // namespace

	std::optional<ColumnKind> ColumnKind::of(Kind kind) {
		switch (kind.tag) {
		case KindTag::Bool:
			return boolean();
		case KindTag::Int:
			return integer();
		case KindTag::Float:
			return number();
		case KindTag::Vec2:
			return vector2();
		case KindTag::Vec3:
			return vector3();
		case KindTag::Color:
			return color();
		case KindTag::Quat:
			return rotation();
		case KindTag::Word: {
			std::vector<std::string> copied;
			for (const std::string_view word : kind.words()) {
				copied.emplace_back(word);
			}
			return word(std::move(copied));
		}
		case KindTag::Text:
		case KindTag::Entity:
		case KindTag::Body:
		case KindTag::Joint:
		case KindTag::Pose:
		case KindTag::Mesh:
		case KindTag::Material:
		case KindTag::Texture:
			return std::nullopt;
		}
		return std::nullopt;
	}

	bool fits(Kind kind, const Spelled& value) {
		const auto column = ColumnKind::of(kind);
		return column.has_value() && fit(*column, value).has_value();
	}

	const std::uint32_t* Table::slot(std::size_t slot) const {
		if (words_ == 0 || slot > (values_.size() / words_) || slot == values_.size() / words_) {
			return nullptr;
		}
		return values_.data() + (slot * words_);
	}

	std::uint32_t* Table::slot_mut(std::size_t slot) {
		if (words_ == 0 || slot > (values_.size() / words_) || slot == values_.size() / words_) {
			return nullptr;
		}
		return values_.data() + (slot * words_);
	}

	bool Table::same_shape(const Table& other) const {
		if (words_ != other.words_ || default_ != other.default_ || columns_.size() != other.columns_.size()) {
			return false;
		}
		for (std::size_t index = 0; index < columns_.size(); ++index) {
			if (columns_[index].name() != other.columns_[index].name() ||
				columns_[index].kind() != other.columns_[index].kind() ||
				columns_[index].at() != other.columns_[index].at()) {
				return false;
			}
		}
		return true;
	}

	std::vector<Noted> Table::noted(std::size_t slot) const {
		const std::uint32_t* held = this->slot(slot);
		if (held == nullptr) {
			return {};
		}

		std::vector<Noted> out;
		for (const Column& column : columns_) {
			const std::span record_words(held, words_);
			const auto words = record_words.subspan(column.at(), column.kind().width());
			const std::span default_words(default_.data() + column.at(), column.kind().width());
			if (std::ranges::equal(words, default_words)) {
				continue;
			}

			if (auto spelled = spell(column.kind(), words)) {
				out.push_back(Noted{.record = name_, .field = column.name(), .value = std::move(*spelled)});
			}
		}
		return out;
	}

	std::optional<Why> Table::take(std::size_t slot, const Noted& noted) {
		const Column* found = nullptr;
		for (const Column& column : columns_) {
			if (column.name() == noted.field) {
				found = &column;
				break;
			}
		}
		if (found == nullptr) {
			return Why::Missing;
		}

		const auto words = fit(found->kind(), noted.value);
		if (!words.has_value()) {
			return Why::Unfit;
		}

		// a slot the table does not have is a caller that resolved nothing;
		// the value is still considered taken rather than dropped.
		if (std::uint32_t* record = slot_mut(slot)) {
			std::copy_n(words->begin(), found->kind().width(), record + found->at());
		}
		return std::nullopt;
	}

	core::Result<Declared> Records::declare_bytes(std::string_view name, std::string_view help,
												  std::span<const Row> rows, std::size_t size, std::size_t alignment,
												  const void* default_value) {
		auto built = table_of(name, help, rows, size, alignment, default_value, owner_);
		if (!built.has_value()) {
			return std::unexpected(std::move(built.error()));
		}

		Table table = std::move(*built);
		table.values_.clear();
		for (std::size_t slot = 0; slot < waiting_.size(); ++slot) {
			table.values_.insert(table.values_.end(), table.default_.begin(), table.default_.end());
		}

		for (std::size_t index = 0; index < tables_.size(); ++index) {
			if (tables_[index].name_ == table.name_) {
				return again(index, std::move(table));
			}
		}

		if (tables_.size() >= MAX_RECORDS) {
			return std::unexpected(module_error(
				std::format("the record {} is one more than the {} a world holds", table.name_, MAX_RECORDS)));
		}

		tables_.push_back(std::move(table));
		Declared declared;
		claim(tables_.size() - 1U, declared);
		report(declared.refused, "declaring a record");
		return declared;
	}

	void Records::forget_module() {
		for (Table& table : tables_) {
			if (table.owner_ == cvar::Owner::Module) {
				table.stale_ = true;
			}
		}
	}

	void Records::sweep() {
		std::vector<Table> kept;
		std::vector<Table> gone;
		for (Table& table : tables_) {
			if (table.stale_) {
				gone.push_back(std::move(table));
			} else {
				kept.push_back(std::move(table));
			}
		}
		tables_ = std::move(kept);

		for (const Table& table : gone) {
			std::size_t waiting = 0;
			for (std::size_t slot = 0; slot < waiting_.size(); ++slot) {
				std::vector<Noted> noted = table.noted(slot);
				waiting += noted.size();
				for (Noted& one : noted) {
					waiting_[slot].push_back(std::move(one));
				}
			}

			COLBY_WARN(std::format("a record nobody declares any more; what it held waits for it by name"),
					   core::field("record", table.name_), core::field("waiting", waiting));
		}
	}

	void Records::push() {
		waiting_.emplace_back();
		for (Table& table : tables_) {
			table.values_.insert(table.values_.end(), table.default_.begin(), table.default_.end());
		}
	}

	void Records::reset(std::size_t slots) {
		waiting_.clear();
		waiting_.resize(slots);
		for (Table& table : tables_) {
			table.values_.clear();
			for (std::size_t slot = 0; slot < slots; ++slot) {
				table.values_.insert(table.values_.end(), table.default_.begin(), table.default_.end());
			}
		}
	}

	void Records::clear(std::size_t slot) {
		if (slot < waiting_.size()) {
			waiting_[slot].clear();
		}

		for (Table& table : tables_) {
			if (std::uint32_t* held = table.slot_mut(slot)) {
				std::ranges::copy(table.default_, held);
			}
		}
	}

	std::optional<Value> Records::field(std::size_t table, std::size_t column, std::size_t slot) const {
		if (table >= tables_.size() || column >= tables_[table].columns_.size()) {
			return std::nullopt;
		}
		const Table& held = tables_[table];
		const Column& wanted = held.columns_[column];
		const std::uint32_t* record = held.slot(slot);
		if (record == nullptr) {
			return std::nullopt;
		}
		const std::span words(record + wanted.at(), wanted.kind().width());
		return value_of(wanted.kind(), words);
	}

	bool Records::set_field(std::size_t table, std::size_t column, std::size_t slot, const Value& value) {
		if (table >= tables_.size() || column >= tables_[table].columns_.size()) {
			return false;
		}
		Table& held = tables_[table];
		const Column& wanted = held.columns_[column];
		const auto words = words_of(wanted.kind(), value);
		if (!words.has_value()) {
			return false;
		}
		std::uint32_t* record = held.slot_mut(slot);
		if (record == nullptr) {
			return false;
		}
		std::copy_n(words->begin(), wanted.kind().width(), record + wanted.at());
		return true;
	}

	std::vector<Noted> Records::noted(std::size_t slot) const {
		std::vector<Noted> out;
		for (const Table& table : tables_) {
			std::vector<Noted> one = table.noted(slot);
			for (Noted& noted : one) {
				out.push_back(std::move(noted));
			}
		}
		if (slot < waiting_.size()) {
			out.insert(out.end(), waiting_[slot].begin(), waiting_[slot].end());
		}
		return out;
	}

	std::span<const Noted> Records::waiting(std::size_t slot) const {
		if (slot >= waiting_.size()) {
			return {};
		}
		return waiting_[slot];
	}

	std::vector<Refused> Records::note(std::size_t slot, std::span<const Noted> noted) {
		std::vector<Refused> refused;
		for (const Noted& one : noted) {
			if (auto why = put(slot, one)) {
				refused.push_back(std::move(*why));
			}
		}
		return refused;
	}

	std::optional<Refused> Records::put(std::size_t slot, const Noted& one) {
		Table* table = nullptr;
		for (Table& held : tables_) {
			if (held.name_ == one.record) {
				table = &held;
				break;
			}
		}

		if (table == nullptr) {
			if (slot < waiting_.size()) {
				auto& waiting = waiting_[slot];
				std::erase_if(waiting,
							  [&](const Noted& held) { return held.record == one.record && held.field == one.field; });
				waiting.push_back(one);
			}
			return std::nullopt;
		}

		if (const auto why = table->take(slot, one)) {
			return Refused{.record = one.record, .field = one.field, .why = *why};
		}
		return std::nullopt;
	}

	core::Result<Declared> Records::again(std::size_t index, Table table) {
		const std::size_t slots = waiting_.size();
		if (index >= tables_.size()) {
			return Declared{};
		}

		Table& held = tables_[index];
		if (held.owner_ != table.owner_ && !held.stale_) {
			return std::unexpected(module_error(
				std::format("a record called {} is declared already, by {}", table.name_, owner_word(held.owner_))));
		}

		if (held.same_shape(table)) {
			held.stale_ = false;
			held.owner_ = table.owner_;
			held.help_ = table.help_;
			for (std::size_t column = 0; column < held.columns_.size() && column < table.columns_.size(); ++column) {
				held.columns_[column].help_ = table.columns_[column].help_;
				held.columns_[column].draw_ = table.columns_[column].draw_;
			}
			return Declared{};
		}

		if (!held.stale_) {
			return std::unexpected(module_error(std::format("a record called {} is declared already with other fields; "
															"a record's fields change across a reload and "
															"not within one build",
															table.name_)));
		}

		const Table old = std::move(held);
		held = std::move(table);
		Declared declared;

		for (std::size_t slot = 0; slot < slots; ++slot) {
			for (const Noted& one : old.noted(slot)) {
				if (const auto why = held.take(slot, one)) {
					declared.refused.push_back(Refused{.record = one.record, .field = one.field, .why = *why});
				} else {
					++declared.kept;
				}
			}
		}

		COLBY_INFO(std::format("a record changed its fields; what it held is carried over by name"),
				   core::field("record", old.name_), core::field("kept", declared.kept),
				   core::field("refused", declared.refused.size()));
		report(declared.refused, "reloading a record");
		return declared;
	}

	void Records::claim(std::size_t index, Declared& declared) {
		if (index >= tables_.size()) {
			return;
		}
		Table& table = tables_[index];

		for (std::size_t slot = 0; slot < waiting_.size(); ++slot) {
			std::vector<Noted> mine;
			std::vector<Noted> theirs;
			for (Noted& one : waiting_[slot]) {
				if (one.record == table.name_) {
					mine.push_back(std::move(one));
				} else {
					theirs.push_back(std::move(one));
				}
			}
			waiting_[slot] = std::move(theirs);

			for (const Noted& one : mine) {
				if (const auto why = table.take(slot, one)) {
					declared.refused.push_back(Refused{.record = one.record, .field = one.field, .why = *why});
				} else {
					++declared.kept;
				}
			}
		}
	}

	Table* Records::table_for(std::string_view name, std::size_t size) {
		for (Table& table : tables_) {
			if (table.name_ == name && table.words_ * RECORD_WORD == size) {
				return &table;
			}
		}
		return nullptr;
	}

	const Table* Records::table_for(std::string_view name, std::size_t size) const {
		for (const Table& table : tables_) {
			if (table.name_ == name && table.words_ * RECORD_WORD == size) {
				return &table;
			}
		}
		return nullptr;
	}

	void report(std::span<const Refused> refused, std::string_view during) {
		struct Counted {
			const Refused* one;
			std::size_t count;
		};
		std::vector<Counted> seen;

		for (const Refused& one : refused) {
			bool found = false;
			for (Counted& held : seen) {
				if (*held.one == one) {
					++held.count;
					found = true;
					break;
				}
			}
			if (!found) {
				seen.push_back({.one = &one, .count = 1});
			}
		}

		for (const Counted& held : seen) {
			const char* why = held.one->why == Why::Missing ? "the record has no field of that name" :
															  "the field does not hold a value like it";
			COLBY_WARN(std::format("{} dropped a value: {}", during, why), core::field("record", held.one->record),
					   core::field("field", held.one->field), core::field("count", held.count));
		}
	}

	bool is_name(std::string_view name) {
		return !name.empty() && name.size() <= MAX_NAME && std::ranges::all_of(name, [](unsigned char byte) {
			return (byte >= 'a' && byte <= 'z') || (byte >= '0' && byte <= '9') || byte == '_';
		});
	}

} // namespace colby::core::abi
