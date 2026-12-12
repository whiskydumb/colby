#pragma once

// scope-exit guards for cleanup and temporary state changes.
//
// the guards run as control leaves the surrounding scope, whether that is a
// normal return, an early return, or an exception. that last case is the one
// that matters at a module boundary.

#include <utility>

namespace colby::core::detail {

	/// runs a closure when destroyed. constructed through COLBY_DEFER rather
	/// than named directly.
	template <class F>
	class ScopeExit {
	public:
		explicit ScopeExit(F closure): closure_(std::move(closure)) { }

		ScopeExit(const ScopeExit&) = delete;
		ScopeExit(ScopeExit&&) = delete;
		ScopeExit& operator=(const ScopeExit&) = delete;
		ScopeExit& operator=(ScopeExit&&) = delete;

		~ScopeExit() {
			closure_();
		}

	private:
		F closure_;
	};

	template <class F>
	ScopeExit(F) -> ScopeExit<F>;

	/// restores a slot's previous value when destroyed.
	template <class T>
	class ScopeRestore {
	public:
		template <class Replacement>
		ScopeRestore(T& slot, Replacement&& replacement)
			: slot_(&slot), theirs_(std::exchange(slot, T(std::forward<Replacement>(replacement)))) { }

		ScopeRestore(const ScopeRestore&) = delete;
		ScopeRestore(ScopeRestore&&) = delete;
		ScopeRestore& operator=(const ScopeRestore&) = delete;
		ScopeRestore& operator=(ScopeRestore&&) = delete;

		~ScopeRestore() {
			*slot_ = std::move(theirs_);
		}

	private:
		T* slot_;
		T theirs_;
	};

	template <class T, class Replacement>
	ScopeRestore(T&, Replacement&&) -> ScopeRestore<T>;

} // namespace colby::core::detail

#define COLBY_DETAIL_CONCAT_INNER(one, other) one##other
#define COLBY_DETAIL_CONCAT(one, other) COLBY_DETAIL_CONCAT_INNER(one, other)
#define COLBY_DETAIL_UNIQUE(prefix) COLBY_DETAIL_CONCAT(prefix, __LINE__)

/// runs an action when the surrounding scope exits.
///
/// multiple guards in one scope run in reverse declaration order.
///
/// COLBY_DEFER(ran = true);
#define COLBY_DEFER(...) \
	const auto COLBY_DETAIL_UNIQUE(colby_defer_) = ::colby::core::detail::ScopeExit([&]() { __VA_ARGS__; })

/// temporarily replaces a value and restores the previous one at scope exit.
///
/// the first argument is the slot or mutable reference; the second becomes its
/// value until the scope ends. restoration happens during exception unwinding
/// too.
#define COLBY_SCOPE_RESTORE(value, replacement) \
	const auto COLBY_DETAIL_UNIQUE(colby_restore_) = ::colby::core::detail::ScopeRestore((value), (replacement))
