#include "core/abi/names.hpp"

namespace colby::core::abi {

	namespace {

		/// how many bytes a sequence starting here occupies, or one for a byte
		/// that cannot start a utf-8 sequence. invalid input is preserved byte
		/// for byte rather than being reinterpreted.
		[[nodiscard]] std::size_t sequence_width(unsigned char first) {
			if (first < 0x80U) {
				return 1;
			}
			if ((first & 0xE0U) == 0xC0U) {
				return 2;
			}
			if ((first & 0xF0U) == 0xE0U) {
				return 3;
			}
			if ((first & 0xF8U) == 0xF0U) {
				return 4;
			}
			return 1;
		}

	} // namespace

	std::string utf8_prefix(std::string_view text, std::size_t characters) {
		std::size_t end = 0;
		std::size_t seen = 0;

		while (end < text.size() && seen < characters) {
			const std::size_t width = sequence_width(static_cast<unsigned char>(text[end]));
			const std::size_t next = end + width;

			// a truncated or malformed sequence is not completed by guessing;
			// treating each byte as one character is lossless for the bytes
			// that are present.
			if (next <= text.size()) {
				end = next;
			} else {
				++end;
			}
			++seen;
		}

		return std::string(text.substr(0, end));
	}

	std::string_view Names::at(std::size_t slot) const {
		if (slot >= names_.size()) {
			return {};
		}
		return names_[slot];
	}

	void Names::set(std::size_t slot, std::string_view name) {
		if (slot >= names_.size()) {
			return;
		}
		names_[slot] = utf8_prefix(name, MAX_NAME);
	}

	void Names::reset(std::size_t slots) {
		names_.clear();
		names_.resize(slots);
	}

} // namespace colby::core::abi
