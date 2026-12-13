#include "core/abi/console.hpp"

#include "core/abi/world.hpp"
#include "core/log.hpp"
#include "core/unicode.hpp"

#include <format>
#include <utility>

namespace colby::core::abi::console {

	namespace {

		struct Split {
			std::vector<std::vector<std::string>> statements;
			std::vector<std::string> words;
			std::string word;
			bool began = false;
			bool quoted = false;

			void push(std::string_view bytes) {
				word += bytes;
				began = true;
			}

			void quote() {
				quoted = !quoted;
				began = true;
			}

			void end_word() {
				if (!began) {
					return;
				}
				words.push_back(std::move(word));
				word.clear();
				began = false;
			}

			void end_statement() {
				end_word();
				if (words.empty()) {
					return;
				}
				statements.push_back(std::move(words));
				words.clear();
			}

			std::vector<std::vector<std::string>> finish() {
				end_statement();
				return std::move(statements);
			}
		};

		void show(const World& world, std::string_view name) {
			const cvar::Entry* entry = world.cvars.get(name);
			if (entry == nullptr || entry->value() == nullptr) {
				return;
			}
			COLBY_INFO(std::format("{} is {}", name, entry->value()->quoted()));
		}

		void dispatch(World& world, const std::vector<std::string>& words) {
			if (words.empty()) {
				return;
			}
			const std::string& name = words.front();

			// the pointer is copied out before anything else happens: a command
			// is about to be handed the whole world, and nothing may be holding
			// a piece of it at the time.
			if (const auto call = world.cvars.call_of(name)) {
				const cvar::Args args(name, std::vector<std::string>(words.begin() + 1, words.end()));
				(*call)(&world, &args);
				return;
			}

			const cvar::Entry* entry = world.cvars.get(name);
			if (entry == nullptr || entry->value() == nullptr) {
				COLBY_WARN("not a command or a variable; `help` lists what is", core::field("name", name));
				return;
			}

			if (words.size() < 2) {
				show(world, name);
				return;
			}

			if (world.cvars.set(name, words[1])) {
				show(world, name);
			} else {
				COLBY_WARN(std::format("{} takes {}", name, entry->value()->type_name()), core::field("name", name),
						   core::field("value", words[1]));
			}
		}

	} // namespace

	void defer(World* world, const cvar::Args* args) {
		if (world->asked.size() >= MAX_WAITING) {
			COLBY_WARN("refused: too many lines are waiting, so something registered to wait is never answered",
					   core::field("name", args->name()), core::field("waiting", world->asked.size()));
			return;
		}

		world->asked.push_back(Asked{
			.name = args->name(),
			.words = args->words(),
			.peer = world->peer,
			.aim = world->aim,
		});
	}

	void run(World& world, std::string_view input) {
		for (const auto& words : statements(input)) {
			dispatch(world, words);
		}
	}

	std::vector<std::vector<std::string>> statements(std::string_view input) {
		Split split;
		std::size_t at = 0;
		while (at < input.size()) {
			const unicode::Decoded decoded = unicode::decode(input.substr(at));
			const char32_t character = decoded.value;
			const std::string_view bytes = input.substr(at, decoded.size);

			if (character == 0xFEFFU && !split.quoted) {
				at += decoded.size;
				continue;
			}

			if (character == '"' && decoded.valid) {
				split.quote();
				at += decoded.size;
				continue;
			}

			if (character == '/' && !split.quoted && at + decoded.size < input.size() &&
				input[at + decoded.size] == '/') {
				at += decoded.size;
				while (at < input.size() && input[at] != '\n') {
					at += unicode::decode(input.substr(at)).size;
				}
				continue;
			}

			if ((character == ';' || character == '\n') && !split.quoted && decoded.valid) {
				split.end_statement();
				at += decoded.size;
				continue;
			}

			if (decoded.valid && unicode::is_whitespace(character) && !split.quoted) {
				split.end_word();
				at += decoded.size;
				continue;
			}

			split.push(bytes);
			at += decoded.size;
		}

		return split.finish();
	}

} // namespace colby::core::abi::console
