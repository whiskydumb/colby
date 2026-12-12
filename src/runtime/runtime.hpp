#pragma once

namespace colby::runtime {

	/// returns zero while this crate is a port scaffold.
	[[nodiscard]] int scaffold_version();

} // namespace colby::runtime
