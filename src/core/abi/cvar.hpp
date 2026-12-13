#pragma once

// every console variable and command in the process. a vector and a linear
// search rather than a map: there are tens of these, lookup is rare, and
// registration order is the order help should list them.

#include "core/api.hpp"
#include "core/number.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace colby::core::abi {

	struct World;

	namespace cvar {

		/// who a registered console variable, command or record belongs to.
		enum class Owner : std::uint8_t {
			/// the engine itself, never unloaded.
			Engine,

			/// the game module, which hot reload replaces.
			Module,

			/// a document's interface program.
			Script,
		};

		/// what a variable holds.
		class Value {
		public:
			Value() = default;

			/// true or false.
			[[nodiscard]] static Value boolean(bool held) {
				return Value(held);
			}

			/// a whole number.
			[[nodiscard]] static Value integer(std::int64_t held) {
				return Value(held);
			}

			/// a number.
			[[nodiscard]] static Value number(float held) {
				return Value(held);
			}

			/// anything at all.
			[[nodiscard]] static Value text(std::string held) {
				return Value(std::move(held));
			}

			/// what to call this kind of value in a message.
			[[nodiscard]] COLBY_CORE_API const char* type_name() const;

			/// whether two values are the same kind, whatever they hold.
			[[nodiscard]] bool same_kind(const Value& other) const {
				return held_.index() == other.held_.index();
			}

			/// replaces the value from text, keeping the kind.
			COLBY_CORE_API bool set_text(std::string_view text);

			/// the value as text, the way it would be typed back in.
			[[nodiscard]] COLBY_CORE_API std::string text() const;

			/// the same, quoted if it would not survive as one word.
			[[nodiscard]] COLBY_CORE_API std::string quoted() const;

			/// the underlying storage, for the conversion functions in field.
			[[nodiscard]] const std::variant<bool, std::int64_t, float, std::string>& storage() const {
				return held_;
			}

			[[nodiscard]] bool operator==(const Value&) const = default;

		private:
			explicit Value(bool held): held_(held) { }
			explicit Value(std::int64_t held): held_(held) { }
			explicit Value(float held): held_(held) { }
			explicit Value(std::string&& held): held_(std::move(held)) { }

			std::variant<bool, std::int64_t, float, std::string> held_ = false;
		};

		/// the words that followed a command's own name.
		class Args {
		public:
			Args() = default;
			Args(std::string name, std::vector<std::string> words): name_(std::move(name)), words_(std::move(words)) { }

			/// the name this command was called under.
			[[nodiscard]] const std::string& name() const {
				return name_;
			}

			/// how many there are.
			[[nodiscard]] std::size_t len() const {
				return words_.size();
			}

			/// whether the command was invoked bare.
			[[nodiscard]] bool is_empty() const {
				return words_.empty();
			}

			/// one word.
			[[nodiscard]] std::optional<std::string_view> word(std::size_t index) const {
				if (index >= words_.size()) {
					return std::nullopt;
				}
				return words_[index];
			}

			/// one word as a finite number.
			[[nodiscard]] std::optional<float> floating(std::size_t index) const {
				const auto held = word(index);
				if (!held) {
					return std::nullopt;
				}
				return number::parse_f32(*held);
			}

			/// one word as a whole number.
			[[nodiscard]] std::optional<std::int64_t> integer(std::size_t index) const {
				const auto held = word(index);
				if (!held) {
					return std::nullopt;
				}
				return number::parse_i64(*held);
			}

			/// every word, in order.
			[[nodiscard]] const std::vector<std::string>& words() const {
				return words_;
			}

			/// everything, joined back together with single spaces.
			[[nodiscard]] COLBY_CORE_API std::string rest() const;

		private:
			std::string name_;
			std::vector<std::string> words_;
		};

		/// the signature every console command has. the C++ host and game are
		/// built together here, so no unwind-safe C ABI spelling is needed yet.
		using ConsoleFn = void (*)(World* world, const Args* args);

		/// a variable with a value, or a command with a function.
		enum class Kind : std::uint8_t {
			Var,
			Command,
		};

		/// one entry in the table.
		class Entry {
		public:
			/// what it is called.
			[[nodiscard]] const std::string& name() const {
				return name_;
			}

			/// one line describing it, for help.
			[[nodiscard]] const std::string& help() const {
				return help_;
			}

			/// a variable's value, or null for a command.
			[[nodiscard]] const Value* value() const {
				return kind_ == Kind::Var ? &value_ : nullptr;
			}

			/// what the code registered a variable with, or null for a command.
			[[nodiscard]] const Value* default_value() const {
				return kind_ == Kind::Var ? &default_ : nullptr;
			}

			/// whether anything has set this since it was registered.
			[[nodiscard]] bool is_touched() const {
				return touched_;
			}

			/// whether this is something to call rather than something to read.
			[[nodiscard]] bool is_command() const {
				return kind_ == Kind::Command;
			}

			/// whether this is written to the config file.
			[[nodiscard]] bool is_archived() const {
				return archived_;
			}

			/// who registered it.
			[[nodiscard]] Owner owner() const {
				return owner_;
			}

			/// whether a reloaded module failed to register this again.
			[[nodiscard]] bool is_stale() const {
				return stale_;
			}

			/// which shape of entry this is.
			[[nodiscard]] Kind kind() const {
				return kind_;
			}

			/// the command pointer, when is_command().
			[[nodiscard]] ConsoleFn call() const {
				return call_;
			}

		private:
			friend class Cvars;

			void adopt(Kind kind, const Value* fresh, ConsoleFn call, std::string_view help, Owner owner,
					   bool archived);

			std::string name_;
			std::string help_;
			Kind kind_ = Kind::Var;
			Owner owner_ = Owner::Engine;
			bool archived_ = false;
			bool touched_ = false;
			bool stale_ = false;
			Value value_;
			Value default_;
			ConsoleFn call_ = nullptr;
		};

		/// every console variable and command in the process.
		class Cvars {
		public:
			Cvars() = default;

			/// registers a variable, or brings an existing one up to date.
			COLBY_CORE_API void var(std::string_view name, const Value& initial, std::string_view help);

			/// the same, and written to the config file when the process stops.
			COLBY_CORE_API void saved(std::string_view name, const Value& initial, std::string_view help);

			/// registers a command, or replaces an existing one.
			COLBY_CORE_API void command(std::string_view name, ConsoleFn call, std::string_view help);

			/// marks everything registered from here on as this owner's.
			void attribute(Owner owner) {
				owner_ = owner;
			}

			/// everything, in the order it was registered.
			[[nodiscard]] const std::vector<Entry>& entries() const {
				return entries_;
			}

			[[nodiscard]] std::vector<Entry>::const_iterator begin() const {
				return entries_.begin();
			}

			[[nodiscard]] std::vector<Entry>::const_iterator end() const {
				return entries_.end();
			}

			/// how many entries there are.
			[[nodiscard]] std::size_t len() const {
				return entries_.size();
			}

			/// whether nothing has been registered.
			[[nodiscard]] bool is_empty() const {
				return entries_.empty();
			}

			/// one entry by name.
			[[nodiscard]] COLBY_CORE_API const Entry* get(std::string_view name) const;

			/// a command's function, if that name is one.
			[[nodiscard]] COLBY_CORE_API std::optional<ConsoleFn> call_of(std::string_view name) const;

			/// a variable's value as a boolean, if it is one.
			[[nodiscard]] COLBY_CORE_API std::optional<bool> boolean(std::string_view name) const;

			/// a variable's value as a whole number, if it is one.
			[[nodiscard]] COLBY_CORE_API std::optional<std::int64_t> integer(std::string_view name) const;

			/// a variable's value as a number, if it is one.
			[[nodiscard]] COLBY_CORE_API std::optional<float> floating(std::string_view name) const;

			/// a variable's value as text, if it is text.
			[[nodiscard]] COLBY_CORE_API std::optional<std::string_view> text(std::string_view name) const;

			/// sets a variable from text, keeping its kind.
			COLBY_CORE_API bool set(std::string_view name, std::string_view text);

			/// stops a variable being written to the config when the process ends.
			COLBY_CORE_API bool unarchive(std::string_view name);

			/// puts a variable back to the value the code registered it with.
			COLBY_CORE_API bool reset(std::string_view name);

			/// drops the game module's commands and marks its variables stale.
			COLBY_CORE_API void forget_module();

			/// drops one command a program published.
			COLBY_CORE_API bool forget_script(std::string_view name);

			/// removes what the reloaded module did not register again.
			COLBY_CORE_API void sweep();

		private:
			[[nodiscard]] Entry* find(std::string_view name);
			void insert(std::string_view name, Kind kind, const Value* initial, ConsoleFn call, std::string_view help,
						bool archived);

			std::vector<Entry> entries_;
			Owner owner_ = Owner::Engine;
		};

	} // namespace cvar

} // namespace colby::core::abi
