#pragma once

// the shape every named, reloadable resource table shares.
//
// handles stay valid because reloading replaces an entry in place. slot zero
// always exists and always means nothing, so an unset handle resolves to
// something harmless. entries never move and are never removed.

#include "core/abi/ident.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace colby::core::abi {

	/// one entry: what it is called, what it *is*, what it holds, and how many
	/// times it has changed.
	template <class T>
	class Entry {
	public:
		Entry(std::string name, Id id, T value, std::uint32_t revision)
			: name_(std::move(name)), id_(id), value_(std::move(value)), revision_(revision) { }

		/// the name this entry is registered under.
		[[nodiscard]] const std::string& name() const {
			return name_;
		}

		/// the identity of the asset in it, or Id::NONE.
		[[nodiscard]] Id id() const {
			return id_;
		}

		/// what is in it.
		[[nodiscard]] const T& value() const {
			return value_;
		}

		/// what is in it, to change.
		///
		/// taking this counts as a change: the revision goes up whether or not
		/// anything is written, because an unnecessary re-upload is cheaper
		/// than a missed one.
		[[nodiscard]] T& value_mut() {
			revision_ = revision_ == UINT32_MAX ? revision_ : revision_ + 1U;
			return value_;
		}

		/// how many times the value has been replaced or handed out mutably.
		[[nodiscard]] std::uint32_t revision() const {
			return revision_;
		}

	private:
		friend class RegistryFriendAccess;
		template <class>
		friend class Registry;

		std::string name_;
		Id id_;
		T value_;
		std::uint32_t revision_;
	};

	/// a table of named values, addressed by index, that only ever grows.
	template <class T>
	class Registry {
	public:
		using iterator = typename std::vector<Entry<T>>::iterator;
		using const_iterator = typename std::vector<Entry<T>>::const_iterator;

		/// a table holding nothing but its null entry.
		///
		/// @param nothing - what slot zero holds; whatever "draws nothing"
		/// means for this kind of resource
		explicit Registry(T nothing) {
			entries_.reserve(4);
			push("", std::move(nothing));
		}

		/// looks an entry up by name.
		///
		/// a linear scan. with the number of resources one scene has that
		/// beats a hash map, and callers resolve a name once and keep the
		/// index.
		///
		/// @param name - the name it was registered under
		/// @return its index, or zero if nothing answers to that name
		[[nodiscard]] std::uint32_t find(std::string_view name) const {
			if (name.empty()) {
				return 0;
			}

			for (std::size_t index = 0; index < entries_.size(); ++index) {
				if (entries_[index].name_ == name) {
					return static_cast<std::uint32_t>(index);
				}
			}
			return 0;
		}

		/// registers a value under a name, replacing whatever was there.
		///
		/// @param name - what to register it as
		/// @param value - the value
		/// @return the index, the same one as last time if the name is known
		std::uint32_t insert(std::string_view name, T value) {
			const std::uint32_t existing = find(name);
			if (existing == 0) {
				return push(name, std::move(value));
			}

			Entry<T>* entry = entry_mut(existing);
			if (entry == nullptr) {
				return push(name, std::move(value));
			}

			entry->value_ = std::move(value);
			entry->revision_ = entry->revision_ == UINT32_MAX ? entry->revision_ : entry->revision_ + 1U;
			return existing;
		}

		/// one entry, by index.
		[[nodiscard]] const Entry<T>* entry(std::uint32_t index) const {
			if (index >= entries_.size()) {
				return nullptr;
			}
			return &entries_[index];
		}

		/// one entry, by index, to change.
		[[nodiscard]] Entry<T>* entry_mut(std::uint32_t index) {
			if (index >= entries_.size()) {
				return nullptr;
			}
			return &entries_[index];
		}

		/// how many entries there are, counting the null one.
		[[nodiscard]] std::size_t size() const {
			return entries_.size();
		}

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return entries_.empty();
		}

		/// every entry, in slot order, starting with the null one.
		[[nodiscard]] const_iterator begin() const {
			return entries_.begin();
		}

		/// the end of the entries.
		[[nodiscard]] const_iterator end() const {
			return entries_.end();
		}

		/// looks an entry up by the identity of the asset in it.
		///
		/// @param id - the identity
		/// @return its index, or zero when nothing here carries it
		[[nodiscard]] std::uint32_t find_by_id(Id id) const {
			if (id.is_none()) {
				return 0;
			}

			for (std::size_t index = 0; index < entries_.size(); ++index) {
				if (entries_[index].id_ == id) {
					return static_cast<std::uint32_t>(index);
				}
			}
			return 0;
		}

		/// files a name against an identity, moving an entry that already has it.
		///
		/// an entry that already carries the identity under another name is
		/// renamed in place, so every handle the world holds goes on resolving.
		/// nothing is ever created here: a first load must read as a first
		/// load, not as a replacement that moves a revision.
		///
		/// @param name - the asset name it is known by now
		/// @param id - its identity; Id::NONE strips identity from this name
		/// @return the entry's index, or zero when there was nothing to do
		std::uint32_t adopt(std::string_view name, Id id) {
			if (id.is_none()) {
				const std::uint32_t index = find(name);
				if (index != 0) {
					if (Entry<T>* entry = entry_mut(index)) {
						entry->id_ = Id::NONE;
					}
				}
				return index;
			}

			std::uint32_t index = find_by_id(id);
			if (index == 0) {
				index = find(name);
			}

			// slot zero is the null entry and belongs to nobody: renaming it
			// would give nothing a name and an identity.
			if (index == 0) {
				return 0;
			}

			Entry<T>* entry = entry_mut(index);
			if (entry == nullptr) {
				return 0;
			}

			entry->name_ = name;
			entry->id_ = id;
			return index;
		}

	private:
		/// appends a new entry.
		std::uint32_t push(std::string_view name, T value) {
			if (entries_.size() > UINT32_MAX) {
				return 0;
			}
			const auto index = static_cast<std::uint32_t>(entries_.size());
			entries_.emplace_back(std::string(name), Id::NONE, std::move(value), 0);
			return index;
		}

		std::vector<Entry<T>> entries_;
	};

} // namespace colby::core::abi
