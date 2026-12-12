#pragma once

namespace colby::bake {

	/// returns zero while this crate is a port scaffold.
	[[nodiscard]] int scaffold_version();

} // namespace colby::bake
