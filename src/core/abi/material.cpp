#include "core/abi/material.hpp"

namespace colby::core::abi {

	Materials::Materials(): entries_(Material::DEFAULT) {
		insert(DEFAULT_NAME, Material::DEFAULT);
		insert(WATER_NAME, Material::WATER);
	}

	MaterialId Materials::find(std::string_view name) const {
		return MaterialId(entries_.find(name));
	}

	MaterialId Materials::insert(std::string_view name, Material material) {
		return MaterialId(entries_.insert(name, material));
	}

	const Material* Materials::get(MaterialId id) const {
		if (const MaterialEntry* held = entries_.entry(id.index())) {
			return &held->value();
		}
		return nullptr;
	}

	Material* Materials::get_mut(MaterialId id) {
		if (MaterialEntry* held = entries_.entry_mut(id.index())) {
			return &held->value_mut();
		}
		return nullptr;
	}

	const MaterialEntry* Materials::entry(MaterialId id) const {
		return entries_.entry(id.index());
	}

	std::string_view Materials::name(MaterialId id) const {
		if (const MaterialEntry* held = entries_.entry(id.index())) {
			return held->name();
		}
		return "";
	}

	MaterialId Materials::find_by_id(Id id) const {
		return MaterialId(entries_.find_by_id(id));
	}

	MaterialId Materials::adopt(std::string_view name, Id id) {
		return MaterialId(entries_.adopt(name, id));
	}

} // namespace colby::core::abi
