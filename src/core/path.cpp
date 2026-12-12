#include "core/path.hpp"

#include <vector>

namespace colby::core {

	namespace {

		bool normal_component(const std::filesystem::path& part) {
			return !part.empty() && part != "." && part != ".." && part != part.root_name() &&
				   part != part.root_directory();
		}

	} // namespace

	std::filesystem::path lexical(const std::filesystem::path& path) {
		std::vector<std::filesystem::path> parts;

		for (const std::filesystem::path& part : path) {
			if (part == ".") {
				continue;
			}

			if (part == "..") {
				// over a name it takes the name away; over nothing or over
				// another step up it stays a step up.
				if (!parts.empty() && normal_component(parts.back())) {
					parts.pop_back();
				} else {
					parts.emplace_back("..");
				}
			} else {
				parts.push_back(part);
			}
		}

		std::filesystem::path out;
		for (const std::filesystem::path& part : parts) {
			out /= part;
		}

		return out;
	}

} // namespace colby::core
