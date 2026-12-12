#pragma once

// an asset identity: sixty-three bits, written as id:// and thirteen base32
// digits. the spelling is fixed width so text order and numeric order agree.

#include "core/api.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace colby::core::abi {

	/// how many digits an id is spelled with.
	inline constexpr std::size_t ID_DIGITS = 13;

	/// an asset's identity.
	///
	/// zero means no asset at all, and the top bit is never used: an id is a
	/// positive number in every language that may one day read the table.
	class Id {
	public:
		/// no asset at all.
		static const Id NONE;

		constexpr Id() = default;

		/// the number behind it.
		[[nodiscard]] constexpr std::uint64_t number() const {
			return bits_;
		}

		/// whether this names nothing.
		[[nodiscard]] constexpr bool is_none() const {
			return bits_ == 0;
		}

		/// whether this names something.
		[[nodiscard]] constexpr bool is_some() const {
			return bits_ != 0;
		}

		/// the identity a run of bits stands for, with the top one dropped.
		[[nodiscard]] static constexpr Id from_bits(std::uint64_t bits) {
			Id held;
			held.bits_ = bits & MASK;
			return held;
		}

		/// whether a written reference is spelled as an id rather than a name.
		[[nodiscard]] static constexpr bool spelled(std::string_view written) {
			return written.starts_with(SCHEME);
		}

		/// reads one back from the way it is written down.
		///
		/// @param written - the whole reference, scheme and all
		/// @return the id, or nothing when it is not one this build can read
		[[nodiscard]] COLBY_CORE_API static std::optional<Id> parse(std::string_view written);

		/// the way an id is written down: the scheme and thirteen digits.
		[[nodiscard]] COLBY_CORE_API std::string to_string() const;

		[[nodiscard]] constexpr auto operator<=>(const Id&) const = default;

	private:
		inline static constexpr std::string_view SCHEME = "id://";
		inline static constexpr std::uint64_t MASK = UINT64_MAX >> 1U;

		std::uint64_t bits_ = 0;
	};

	inline const Id Id::NONE{};

} // namespace colby::core::abi
