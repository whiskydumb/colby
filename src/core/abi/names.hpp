#pragma once

// one optional display name per slot of a generational table.
//
// a name is not an identifier and is not unique. the table clears one only
// when the slot becomes somebody's again, never when it is given back.

#include "core/api.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	/// the longest a name may be, in characters rather than bytes.
	inline constexpr std::size_t MAX_NAME = 64;

	/// cuts text at the character limit without splitting a utf-8 sequence.
	[[nodiscard]] COLBY_CORE_API std::string utf8_prefix(std::string_view text, std::size_t characters);

	/// one name per slot of a table.
	class Names {
	public:
		Names() = default;

		/// what lives in a slot, or the empty string.
		[[nodiscard]] COLBY_CORE_API std::string_view at(std::size_t slot) const;

		/// names a slot, cutting anything past MAX_NAME. empty clears it.
		COLBY_CORE_API void set(std::size_t slot, std::string_view name);

		/// how many slots there is a name for.
		[[nodiscard]] std::size_t slots() const {
			return names_.size();
		}

		/// adds a slot, unnamed.
		void push() {
			names_.emplace_back();
		}

		/// sizes the array for a restore, with everything unnamed.
		COLBY_CORE_API void reset(std::size_t slots);

	private:
		std::vector<std::string> names_;
	};

} // namespace colby::core::abi
