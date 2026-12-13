#pragma once

// reading a line and doing what it says. one entry point serves a terminal,
// a config file and - later - a console widget.

#include "core/abi/cvar.hpp"
#include "core/abi/net.hpp"
#include "core/api.hpp"

#include <string>
#include <vector>

namespace colby::core::abi {

	struct World;

	namespace console {

		/// a line a command put off, waiting for whoever can answer it.
		struct Asked {
			/// the name it was called under.
			std::string name;

			/// the words that followed.
			std::vector<std::string> words;

			/// who asked.
			net::PeerId peer;

			/// where they were pointing, or Aim::NONE.
			net::Aim aim;

			[[nodiscard]] bool operator==(const Asked&) const = default;
		};

		/// how many lines may wait on a world at once.
		inline constexpr std::size_t MAX_WAITING = 256;

		/// the one command every line that has to wait is registered with.
		COLBY_CORE_API void defer(World* world, const cvar::Args* args);

		/// runs every statement in a line, a paste, or a whole file.
		COLBY_CORE_API void run(World& world, std::string_view input);

		/// splits input into statements, and statements into words.
		[[nodiscard]] COLBY_CORE_API std::vector<std::vector<std::string>> statements(std::string_view input);

	} // namespace console

} // namespace colby::core::abi
