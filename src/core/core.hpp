#pragma once

// foundations shared by every colby crate.
//
// the crate owns the error type and its construction macros, the structured
// logger, deterministic randomness, the fixed-step clock, math types and the
// small utilities everything above it depends on.

#include "core/abi/abi.hpp"
#include "core/api.hpp"
#include "core/error.hpp"
#include "core/log.hpp"
#include "core/math.hpp"
#include "core/random.hpp"
#include "core/time.hpp"
#include "core/unwrap.hpp"
#include "core/utils.hpp"
