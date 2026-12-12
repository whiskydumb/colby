#pragma once

// a deliberately thin move-only owner for vulkan handles.
//
// vulkan destroy functions need different owner handles, so the deleter is a
// small type-erased closure rather than a vulkan.hpp-style template empire.
// these objects are created and destroyed during setup/recreation, never in a
// per-frame hot path.

#include <functional>
#include <utility>

namespace colby::engine::detail {

	/// owns one nullable handle and destroys it exactly once.
	template <class T>
	class UniqueHandle {
	public:
		UniqueHandle() = default;

		UniqueHandle(T handle, std::function<void(T)> destroy): handle_(handle), destroy_(std::move(destroy)) { }

		UniqueHandle(const UniqueHandle&) = delete;
		UniqueHandle& operator=(const UniqueHandle&) = delete;

		UniqueHandle(UniqueHandle&& other) noexcept
			: handle_(std::exchange(other.handle_, T{})), destroy_(std::move(other.destroy_)) { }

		UniqueHandle& operator=(UniqueHandle&& other) noexcept {
			if (this != &other) {
				reset();
				handle_ = std::exchange(other.handle_, T{});
				destroy_ = std::move(other.destroy_);
			}

			return *this;
		}

		~UniqueHandle() {
			reset();
		}

		/// the borrowed handle.
		[[nodiscard]] T get() const {
			return handle_;
		}

		/// whether a live handle is held.
		[[nodiscard]] explicit operator bool() const {
			return handle_ != T{};
		}

		/// destroys the held handle, if any.
		void reset() {
			if (handle_ == T{}) {
				return;
			}

			const T handle = std::exchange(handle_, T{});
			if (destroy_) {
				destroy_(handle);
			}
		}

	private:
		T handle_{};
		std::function<void(T)> destroy_;
	};

} // namespace colby::engine::detail
