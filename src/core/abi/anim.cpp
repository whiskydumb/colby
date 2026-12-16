#include "core/abi/anim.hpp"

#include "core/abi/world.hpp"
#include "core/math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <type_traits>

namespace colby::core::abi {
	namespace {

		using colby::core::detail::glam_lerp;
		using colby::core::detail::glam_quat_inverse;
		using colby::core::detail::glam_quat_mul;
		using colby::core::detail::glam_quat_mul_vec3;
		using detail::quat_slerp;

		constexpr float PI = std::numbers::pi_v<float>;
		constexpr float TAU = 6.2831855F;

		/// rust's truncating remainder on f32.
		[[nodiscard]] float rust_rem(float value, float divisor) {
			return std::fmod(value, divisor);
		}

		/// f32::rem_euclid exactly: the truncating remainder, lifted by the divisor's magnitude.
		[[nodiscard]] float rust_rem_euclid(float value, float divisor) {
			const float rem = rust_rem(value, divisor);
			return rem < 0.0F ? rem + std::fabs(divisor) : rem;
		}

		/// f32::div_euclid exactly as rust specifies it.
		[[nodiscard]] float rust_div_euclid(float value, float divisor) {
			const float quotient = std::trunc(value / divisor);
			if (rust_rem(value, divisor) < 0.0F) {
				return divisor > 0.0F ? quotient - 1.0F : quotient + 1.0F;
			}
			return quotient;
		}

		/// rust's f32::clamp: NaN passes through because neither comparison holds.
		[[nodiscard]] float rust_clamp(float value, float least, float most) {
			if (value < least) {
				return least;
			}
			if (value > most) {
				return most;
			}
			return value;
		}

		[[nodiscard]] Vec3 triple(std::span<const float> key) {
			return {key.empty() ? 0.0F : key[0], key.size() > 1U ? key[1] : 0.0F, key.size() > 2U ? key[2] : 0.0F};
		}

		[[nodiscard]] Quat turn(std::span<const float> key) {
			return {key.size() > 3U ? key[3] : 1.0F, key.empty() ? 0.0F : key[0], key.size() > 1U ? key[1] : 0.0F,
					key.size() > 2U ? key[2] : 0.0F};
		}

		[[nodiscard]] std::size_t partition_at_or_before(std::span<const float> times, float time) {
			std::size_t left = 0;
			std::size_t count = times.size();
			while (count > 0U) {
				const std::size_t step = count / 2U;
				const std::size_t middle = left + step;
				if (times[middle] <= time) {
					left = middle + 1U;
					count -= step + 1U;
				} else {
					count = step;
				}
			}
			return left;
		}

		struct Span {
			std::size_t before = 0;
			std::size_t after = 0;
			float along = 0.0F;
		};

		[[nodiscard]] Span track_span(const Track& track, float time) {
			const std::size_t after = partition_at_or_before(track.times, time);
			if (after == 0U) {
				return {};
			}

			const std::size_t before = after - 1U;
			if (after >= track.times.size()) {
				return {.before = before, .after = before, .along = 0.0F};
			}

			const float earlier = track.times[before];
			const float later = track.times[after];
			const float gap = later - earlier;
			const float along = gap > 0.0F ? (time - earlier) / gap : 0.0F;
			return {.before = before, .after = after, .along = along};
		}

		[[nodiscard]] Quat rotation_y(float angle) {
			const float half = angle * 0.5F;
			return {std::cos(half), 0.0F, std::sin(half), 0.0F};
		}

		[[nodiscard]] Vec3 flat(const Vec3& point) {
			return {point.x, 0.0F, point.z};
		}

		[[nodiscard]] float heading(const Quat& turn) {
			return 2.0F * std::atan2(turn.y, turn.w);
		}

		[[nodiscard]] float wrapped(float angle) {
			return rust_rem_euclid(angle + PI, TAU) - PI;
		}

		[[nodiscard]] float heading_along(const Track& track, const Quat& rest, float moment) {
			if (track.times.empty()) {
				return 0.0F;
			}

			const Quat against = glam_quat_inverse(rest);
			float last = heading(glam_quat_mul(turn(track.key(0)), against));
			float total = last;

			for (std::size_t index = 1; index < track.times.size(); ++index) {
				if (track.times[index] > moment) {
					break;
				}

				const float now = heading(glam_quat_mul(turn(track.key(index)), against));
				total += wrapped(now - last);
				last = now;
			}

			Transform at = Transform::IDENTITY;
			track.apply(moment, at);
			return total + wrapped(heading(glam_quat_mul(at.rotation, against)) - last);
		}

		[[nodiscard]] Travel laps(Travel lap, float count) {
			const Travel step = count < 0.0F ? lap.inverse() : lap;
			float left = std::fabs(count);
			Travel out = Travel::NONE;

			for (std::size_t index = 0; index < MAX_LAPS; ++index) {
				if (left < 0.5F) {
					break;
				}

				out = out.then(step);
				left -= 1.0F;
			}

			return out;
		}

		[[nodiscard]] Transform pinned(const Transform& local, const Transform& rest) {
			const Quat facing = rotation_y(heading(glam_quat_mul(local.rotation, glam_quat_inverse(rest.rotation))));
			return Transform{
				.position = Vec3(rest.position.x, local.position.y, rest.position.z),
				.rotation = glam_quat_mul(glam_quat_inverse(facing), local.rotation),
				.scale = local.scale,
			};
		}

		[[nodiscard]] bool inside(std::span<const Bone> bones, std::size_t bone, std::uint16_t branch) {
			std::size_t at = bone;
			for (std::size_t step = 0; step < bones.size(); ++step) {
				if (at <= UINT16_MAX && static_cast<std::uint16_t>(at) == branch) {
					return true;
				}

				if (at >= bones.size()) {
					return false;
				}

				const std::uint16_t parent = bones[at].parent;
				if (parent == NO_PARENT) {
					return false;
				}
				at = parent;
			}
			return false;
		}

		[[nodiscard]] Transform masked(const Transform& outside, const Transform& within, float weight,
									   bool within_branch) {
			return within_branch ? outside.lerp(within, weight) : outside;
		}

		[[nodiscard]] std::span<const Transform> run(std::span<const Transform> done, std::uint16_t index,
													 std::size_t width) {
			const std::size_t max = std::numeric_limits<std::size_t>::max();
			const std::size_t at = width != 0U && static_cast<std::size_t>(index) > max / width ?
									   max :
									   static_cast<std::size_t>(index) * width;
			const std::size_t end = at > max - width ? max : at + width;
			if (at > done.size() || end > done.size()) {
				return {};
			}
			return done.subspan(at, width);
		}

		[[nodiscard]] Travel carried(std::span<const Travel> done, std::uint16_t index) {
			return index < done.size() ? done[index] : Travel::NONE;
		}

		[[nodiscard]] Travel layered(Travel outside, Travel within, float weight, bool within_branch) {
			return within_branch ? outside.lerp(within, weight) : outside;
		}

	} // namespace

	std::span<const float> Track::key(std::size_t index) const {
		const std::size_t lanes = this->lanes();
		const std::size_t max = std::numeric_limits<std::size_t>::max();
		const std::size_t at = lanes != 0U && index > max / lanes ? max : index * lanes;
		const std::size_t end = at > max - lanes ? max : at + lanes;
		if (at > values.size() || end > values.size()) {
			return {};
		}
		return {values.data() + at, lanes};
	}

	void Track::apply(float time, Transform& into) const {
		const Span span = track_span(*this, time);
		const std::span<const float> earlier = key(span.before);
		if (earlier.empty()) {
			return;
		}

		const std::span<const float> later = key(span.after);
		const float blend = interpolation == Interpolation::Linear ? span.along : 0.0F;

		switch (channel) {
		case Channel::Position:
			into.position = glam_lerp(triple(earlier), triple(later), blend);
			break;
		case Channel::Scale:
			into.scale = glam_lerp(triple(earlier), triple(later), blend);
			break;
		case Channel::Rotation:
			into.rotation = quat_slerp(turn(earlier), turn(later), blend);
			break;
		}
	}

	float ClipData::duration() const {
		float length = 0.0F;
		for (const Track& track : tracks) {
			length = colby::core::detail::rust_max(length, track.end());
		}
		return length;
	}

	std::size_t ClipData::keys() const {
		std::size_t count = 0;
		for (const Track& track : tracks) {
			count += track.keys();
		}
		return count;
	}

	bool ClipData::is_ordered() const {
		return std::ranges::all_of(tracks, [](const Track& track) { return track.is_ordered(); });
	}

	bool ClipData::is_whole() const {
		return std::ranges::all_of(tracks, [](const Track& track) { return track.is_whole(); });
	}

	float ClipData::moment(float time, bool looping) const {
		const float length = duration();
		if (length <= 0.0F) {
			return 0.0F;
		}
		return looping ? rust_rem_euclid(time, length) : rust_clamp(time, 0.0F, length);
	}

	void ClipData::sample(float time, bool looping, std::span<const std::uint16_t> bones,
						  std::span<Transform> into) const {
		const float at = moment(time, looping);
		const std::size_t count = std::min(tracks.size(), bones.size());
		for (std::size_t index = 0; index < count; ++index) {
			const std::uint16_t bone = bones[index];
			if (bone == NO_BONE || bone >= into.size()) {
				continue;
			}
			tracks[index].apply(at, into[bone]);
		}
	}

	namespace {
		[[nodiscard]] Travel footprint(const ClipData& clip, std::string_view bone, const Transform& rest,
									   float moment) {
			Transform local = rest;
			for (const Track& track : clip.tracks) {
				if (track.bone == bone) {
					track.apply(moment, local);
				}
			}

			float turned = 0.0F;
			for (const Track& track : std::views::reverse(clip.tracks)) {
				if (track.bone == bone && track.channel == Channel::Rotation) {
					turned = heading_along(track, rest.rotation, moment);
					break;
				}
			}

			return Travel{
				.moved = flat(local.position) - glam_quat_mul_vec3(rotation_y(turned), flat(rest.position)),
				.turned = turned,
			};
		}
	} // namespace

	Travel ClipData::travel(std::string_view bone, const Transform& rest, float from, float to, bool looping) const {
		const float length = duration();
		if (bone.empty() || length <= 0.0F || !std::isfinite(from) || !std::isfinite(to)) {
			return Travel::NONE;
		}

		if (!looping) {
			return footprint(*this, bone, rest, from).inverse().then(footprint(*this, bone, rest, to));
		}

		const Travel was = footprint(*this, bone, rest, rust_rem_euclid(from, length));
		const Travel now = footprint(*this, bone, rest, rust_rem_euclid(to, length));
		const float crossed = rust_div_euclid(to, length) - rust_div_euclid(from, length);

		if (crossed == 0.0F) {
			return was.inverse().then(now);
		}

		const Travel start = footprint(*this, bone, rest, 0.0F);
		const Travel lap = start.inverse().then(footprint(*this, bone, rest, length));

		return was.inverse().then(start).then(laps(lap, crossed)).then(start.inverse()).then(now);
	}

	Travel Travel::then(const Travel& next) const {
		return Travel{
			.moved = moved + glam_quat_mul_vec3(rotation_y(turned), next.moved),
			.turned = turned + next.turned,
		};
	}

	Travel Travel::inverse() const {
		return Travel{
			.moved = -glam_quat_mul_vec3(rotation_y(-turned), moved),
			.turned = -turned,
		};
	}

	Travel Travel::lerp(const Travel& other, float t) const {
		if (t <= 0.0F || *this == other) {
			return *this;
		}
		if (t >= 1.0F) {
			return other;
		}
		return Travel{
			.moved = glam_lerp(moved, other.moved, t),
			.turned = std::fma(other.turned - turned, t, turned),
		};
	}

	Transform Travel::applied(const Transform& at) const {
		return at.then(Transform{
			.position = moved,
			.rotation = rotation_y(turned),
			.scale = Vec3(1.0F),
		});
	}

	bool Tree::is_ordered() const {
		if (root >= nodes.size()) {
			return false;
		}

		for (std::size_t at = 0; at < nodes.size(); ++at) {
			const bool backwards = std::visit(
				[at](const auto& node) {
					using Held = std::decay_t<decltype(node)>;
					if constexpr (std::is_same_v<Held, ClipNode>) {
						return false;
					} else {
						return node.first >= at || node.second >= at;
					}
				},
				nodes[at]);
			if (backwards) {
				return false;
			}
		}
		return true;
	}

	namespace {
		[[nodiscard]] std::uint32_t revision_of(const Skeletons& skeletons, SkeletonId skeleton) {
			const Skeleton* entry = skeletons.get(skeleton);
			return entry == nullptr ? 0U : entry->revision();
		}
	} // namespace

	Clips::Clips(): entries_(ClipData{}) { }

	ClipId Clips::find(std::string_view name) const {
		return ClipId(entries_.find(name));
	}

	ClipId Clips::insert(std::string_view name, ClipData data) {
		return ClipId(entries_.insert(name, std::move(data)));
	}

	const Clip* Clips::get(ClipId clip) const {
		return entries_.entry(clip.index());
	}

	const ClipData& Clips::data(ClipId clip) const {
		static const ClipData NOTHING;
		const Clip* entry = get(clip);
		return entry == nullptr ? NOTHING : entry->value();
	}

	std::size_t Clips::len() const {
		return entries_.size();
	}

	Clips::const_iterator Clips::begin() const {
		return entries_.begin();
	}

	Clips::const_iterator Clips::end() const {
		return entries_.end();
	}

	void Clips::bind(ClipId clip, SkeletonId skeleton, const Skeletons& skeletons) {
		if (const std::optional<std::size_t> index = slot_of(clip, skeleton)) {
			refresh(*index, skeletons);
			return;
		}

		const Skeleton* entry = skeletons.get(skeleton);
		const SkeletonData* data = entry == nullptr ? nullptr : &entry->value();
		std::vector<std::uint16_t> bones;
		bones.reserve(this->data(clip).tracks.size());
		for (const Track& track : this->data(clip).tracks) {
			std::uint16_t bone = NO_BONE;
			if (data != nullptr) {
				if (const std::optional<std::uint16_t> found = data->find(track.bone)) {
					bone = *found;
				}
			}
			bones.push_back(bone);
		}

		bindings_.push_back(Binding{
			.clip = clip,
			.skeleton = skeleton,
			.clip_revision = revision(clip),
			.skeleton_revision = revision_of(skeletons, skeleton),
			.bones = std::move(bones),
		});
	}

	std::span<const std::uint16_t> Clips::bones(ClipId clip, SkeletonId skeleton) const {
		const std::optional<std::size_t> index = slot_of(clip, skeleton);
		if (!index.has_value()) {
			return {};
		}
		const std::vector<std::uint16_t>& bones = bindings_[*index].bones;
		return {bones.data(), bones.size()};
	}

	void Clips::relink(const Skeletons& skeletons) {
		for (std::size_t index = 0; index < bindings_.size(); ++index) {
			refresh(index, skeletons);
		}
	}

	std::optional<std::size_t> Clips::slot_of(ClipId clip, SkeletonId skeleton) const {
		for (std::size_t index = 0; index < bindings_.size(); ++index) {
			if (bindings_[index].clip == clip && bindings_[index].skeleton == skeleton) {
				return index;
			}
		}
		return std::nullopt;
	}

	std::uint32_t Clips::revision(ClipId clip) const {
		const Clip* entry = get(clip);
		return entry == nullptr ? 0U : entry->revision();
	}

	void Clips::refresh(std::size_t index, const Skeletons& skeletons) {
		if (index >= bindings_.size()) {
			return;
		}

		const ClipId clip = bindings_[index].clip;
		const SkeletonId skeleton = bindings_[index].skeleton;
		const std::uint32_t clip_revision = revision(clip);
		const std::uint32_t skeleton_revision = revision_of(skeletons, skeleton);
		if (bindings_[index].clip_revision == clip_revision &&
			bindings_[index].skeleton_revision == skeleton_revision) {
			return;
		}

		const Skeleton* entry = skeletons.get(skeleton);
		const SkeletonData* data = entry == nullptr ? nullptr : &entry->value();
		std::vector<std::uint16_t> bones;
		bones.reserve(this->data(clip).tracks.size());
		for (const Track& track : this->data(clip).tracks) {
			std::uint16_t bone = NO_BONE;
			if (data != nullptr) {
				if (const std::optional<std::uint16_t> found = data->find(track.bone)) {
					bone = *found;
				}
			}
			bones.push_back(bone);
		}

		bindings_[index].bones = std::move(bones);
		bindings_[index].clip_revision = clip_revision;
		bindings_[index].skeleton_revision = skeleton_revision;
	}

	bool evaluate(const Tree& tree, const Clips& clips, SkeletonId skeleton, std::span<const Bone> bones,
				  std::vector<Transform>& scratch, std::vector<Transform>& out) {
		out.clear();
		out.reserve(bones.size());
		for (const Bone& bone : bones) {
			out.push_back(bone.rest);
		}

		if (tree.len() > MAX_NODES || !tree.is_ordered() || bones.empty()) {
			return false;
		}

		const std::size_t width = bones.size();
		scratch.clear();
		scratch.resize(tree.len() * width, Transform::IDENTITY);

		for (std::size_t at = 0; at < tree.nodes.size(); ++at) {
			Transform* base = scratch.data();
			const std::size_t offset = at * width;
			const std::span<const Transform> done(base, offset);
			const std::span<Transform> here(base + offset, width);
			const Node& node = tree.nodes[at];

			if (const auto* clip = std::get_if<ClipNode>(&node)) {
				for (std::size_t index = 0; index < width; ++index) {
					here[index] = bones[index].rest;
				}
				clips.data(clip->clip).sample(clip->time, clip->looping, clips.bones(clip->clip, skeleton), here);
			} else if (const auto* blend = std::get_if<BlendNode>(&node)) {
				const std::span<const Transform> one = run(done, blend->first, width);
				const std::span<const Transform> two = run(done, blend->second, width);
				const std::size_t count = std::min({width, one.size(), two.size()});
				for (std::size_t index = 0; index < count; ++index) {
					here[index] = one[index].lerp(two[index], blend->weight);
				}
			} else if (const auto* mask = std::get_if<MaskNode>(&node)) {
				const std::span<const Transform> one = run(done, mask->first, width);
				const std::span<const Transform> two = run(done, mask->second, width);
				const std::size_t count = std::min({width, one.size(), two.size()});
				for (std::size_t index = 0; index < count; ++index) {
					here[index] = masked(one[index], two[index], mask->weight, inside(bones, index, mask->branch));
				}
			}
		}

		const std::size_t answer = static_cast<std::size_t>(tree.root) * width;
		if (answer + width > scratch.size()) {
			return false;
		}

		out.assign(scratch.begin() + static_cast<std::ptrdiff_t>(answer),
				   scratch.begin() + static_cast<std::ptrdiff_t>(answer + width));

		const std::size_t motion = tree.motion;
		if (motion < bones.size() && motion < out.size()) {
			out[motion] = pinned(out[motion], bones[motion].rest);
		}

		return true;
	}

	Travel travel(const Tree& tree, const Clips& clips, std::span<const Bone> bones) {
		const std::size_t motion = tree.motion;
		if (motion >= bones.size()) {
			return Travel::NONE;
		}

		const Bone& bone = bones[motion];
		std::optional<std::size_t> named;
		for (std::size_t index = 0; index < bones.size(); ++index) {
			if (bones[index].name == bone.name) {
				named = index;
				break;
			}
		}

		if (named != motion || tree.len() > MAX_NODES || !tree.is_ordered()) {
			return Travel::NONE;
		}

		std::array<Travel, MAX_NODES> done{};
		for (std::size_t at = 0; at < tree.nodes.size(); ++at) {
			Travel here = Travel::NONE;
			const Node& node = tree.nodes[at];
			if (const auto* clip = std::get_if<ClipNode>(&node)) {
				here = clips.data(clip->clip).travel(bone.name, bone.rest, clip->from, clip->time, clip->looping);
			} else if (const auto* blend = std::get_if<BlendNode>(&node)) {
				here = carried(done, blend->first).lerp(carried(done, blend->second), blend->weight);
			} else if (const auto* mask = std::get_if<MaskNode>(&node)) {
				here = layered(carried(done, mask->first), carried(done, mask->second), mask->weight,
							   inside(bones, motion, mask->branch));
			}

			if (at < done.size()) {
				done[at] = here;
			}
		}

		return carried(done, tree.root);
	}

} // namespace colby::core::abi
