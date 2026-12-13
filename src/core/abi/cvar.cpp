#include "core/abi/cvar.hpp"

#include <algorithm>

namespace colby::core::abi::cvar {

	const char* Value::type_name() const {
		switch (held_.index()) {
		case 0:
			return "a boolean";
		case 1:
			return "a whole number";
		case 2:
			return "a number";
		default:
			return "text";
		}
	}

	bool Value::set_text(std::string_view text) {
		if (auto* held = std::get_if<bool>(&held_)) {
			if (text == "true" || text == "1" || text == "on" || text == "yes") {
				*held = true;
				return true;
			}
			if (text == "false" || text == "0" || text == "off" || text == "no") {
				*held = false;
				return true;
			}
			return false;
		}

		if (auto* held = std::get_if<std::int64_t>(&held_)) {
			const auto parsed = number::parse_i64(text);
			if (!parsed) {
				return false;
			}
			*held = *parsed;
			return true;
		}

		if (auto* held = std::get_if<float>(&held_)) {
			const auto parsed = number::parse_f32(text);
			if (!parsed) {
				return false;
			}
			*held = *parsed;
			return true;
		}

		std::get<std::string>(held_) = text;
		return true;
	}

	std::string Value::text() const {
		if (const auto* held = std::get_if<bool>(&held_)) {
			return *held ? "true" : "false";
		}
		if (const auto* held = std::get_if<std::int64_t>(&held_)) {
			return std::to_string(*held);
		}
		if (const auto* held = std::get_if<float>(&held_)) {
			return number::format_f32(*held);
		}
		return std::get<std::string>(held_);
	}

	std::string Value::quoted() const {
		std::string written = text();
		const bool needs_quotes = written.empty() || written.find_first_of(" \t;\"") != std::string::npos;
		if (!needs_quotes) {
			return written;
		}

		std::erase(written, '"');
		return "\"" + written + "\"";
	}

	std::string Args::rest() const {
		std::string out;
		for (const std::string& word : words_) {
			if (!out.empty()) {
				out += ' ';
			}
			out += word;
		}
		return out;
	}

	void Entry::adopt(Kind kind, const Value* fresh, ConsoleFn call, std::string_view help, Owner owner,
					  bool archived) {
		help_ = help;
		owner_ = owner;
		archived_ = archived;
		stale_ = false;

		if (kind_ == Kind::Var && kind == Kind::Var) {
			// the value only follows the code when nobody has moved it, and
			// always when the kind itself changed under it.
			if (!touched_ || !value_.same_kind(*fresh)) {
				value_ = *fresh;
				touched_ = false;
			}
			default_ = *fresh;
			call_ = nullptr;
			return;
		}

		kind_ = kind;
		call_ = kind == Kind::Command ? call : nullptr;
		if (fresh != nullptr) {
			value_ = *fresh;
			default_ = *fresh;
		} else {
			value_ = Value();
			default_ = Value();
		}
		touched_ = false;
	}

	void Cvars::var(std::string_view name, const Value& initial, std::string_view help) {
		insert(name, Kind::Var, &initial, nullptr, help, false);
	}

	void Cvars::saved(std::string_view name, const Value& initial, std::string_view help) {
		insert(name, Kind::Var, &initial, nullptr, help, true);
	}

	void Cvars::command(std::string_view name, ConsoleFn call, std::string_view help) {
		insert(name, Kind::Command, nullptr, call, help, false);
	}

	const Entry* Cvars::get(std::string_view name) const {
		const auto found = std::ranges::find(entries_, name, [](const Entry& entry) { return entry.name(); });
		return found == entries_.end() ? nullptr : &*found;
	}

	Entry* Cvars::find(std::string_view name) {
		const auto found = std::ranges::find(entries_, name, [](const Entry& entry) { return entry.name(); });
		return found == entries_.end() ? nullptr : &*found;
	}

	std::optional<ConsoleFn> Cvars::call_of(std::string_view name) const {
		const Entry* entry = get(name);
		if (entry == nullptr || !entry->is_command()) {
			return std::nullopt;
		}
		return entry->call();
	}

	std::optional<bool> Cvars::boolean(std::string_view name) const {
		const Entry* entry = get(name);
		if (entry == nullptr || entry->value() == nullptr) {
			return std::nullopt;
		}
		if (const auto* held = std::get_if<bool>(&entry->value()->storage())) {
			return *held;
		}
		return std::nullopt;
	}

	std::optional<std::int64_t> Cvars::integer(std::string_view name) const {
		const Entry* entry = get(name);
		if (entry == nullptr || entry->value() == nullptr) {
			return std::nullopt;
		}
		if (const auto* held = std::get_if<std::int64_t>(&entry->value()->storage())) {
			return *held;
		}
		return std::nullopt;
	}

	std::optional<float> Cvars::floating(std::string_view name) const {
		const Entry* entry = get(name);
		if (entry == nullptr || entry->value() == nullptr) {
			return std::nullopt;
		}
		if (const auto* held = std::get_if<float>(&entry->value()->storage())) {
			return *held;
		}
		return std::nullopt;
	}

	std::optional<std::string_view> Cvars::text(std::string_view name) const {
		const Entry* entry = get(name);
		if (entry == nullptr || entry->value() == nullptr) {
			return std::nullopt;
		}
		if (const auto* held = std::get_if<std::string>(&entry->value()->storage())) {
			return *held;
		}
		return std::nullopt;
	}

	bool Cvars::set(std::string_view name, std::string_view text) {
		Entry* entry = find(name);
		if (entry == nullptr || entry->kind_ != Kind::Var) {
			return false;
		}
		if (!entry->value_.set_text(text)) {
			return false;
		}
		entry->touched_ = true;
		return true;
	}

	bool Cvars::unarchive(std::string_view name) {
		Entry* entry = find(name);
		if (entry == nullptr) {
			return false;
		}
		entry->archived_ = false;
		return true;
	}

	bool Cvars::reset(std::string_view name) {
		Entry* entry = find(name);
		if (entry == nullptr || entry->kind_ != Kind::Var) {
			return false;
		}
		entry->value_ = entry->default_;
		entry->touched_ = false;
		return true;
	}

	void Cvars::forget_module() {
		std::erase_if(entries_,
					  [](const Entry& entry) { return entry.owner() == Owner::Module && entry.is_command(); });
		for (Entry& entry : entries_) {
			if (entry.owner() == Owner::Module) {
				entry.stale_ = true;
			}
		}
	}

	bool Cvars::forget_script(std::string_view name) {
		const std::size_t was = entries_.size();
		std::erase_if(entries_,
					  [name](const Entry& entry) { return entry.name() == name && entry.owner() == Owner::Script; });
		return entries_.size() != was;
	}

	void Cvars::sweep() {
		std::erase_if(entries_, [](const Entry& entry) { return entry.is_stale(); });
	}

	void Cvars::insert(std::string_view name, Kind kind, const Value* initial, ConsoleFn call, std::string_view help,
					   bool archived) {
		const Owner owner = owner_;
		if (Entry* entry = find(name)) {
			entry->adopt(kind, initial, call, help, owner, archived);
			return;
		}

		Entry entry;
		entry.name_ = name;
		entry.help_ = help;
		entry.kind_ = kind;
		entry.owner_ = owner;
		entry.archived_ = archived;
		if (initial != nullptr) {
			entry.value_ = *initial;
			entry.default_ = *initial;
		}
		entry.call_ = kind == Kind::Command ? call : nullptr;
		entries_.push_back(std::move(entry));
	}

} // namespace colby::core::abi::cvar
