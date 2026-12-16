#pragma once

// animation clips and the trees that blend them.
//
// a clip is plain data: named bone tracks, each a list of times and a tightly
// packed list of vector or quaternion lanes. clips live in a grow-only
// registry so handles survive reloading, and bindings are refreshed only when
// either side says it changed.

#include "core/abi/entity.hpp"
#include "core/abi/handles.hpp"
#include "core/abi/pose.hpp"
#include "core/abi/registry.hpp"
#include "core/abi/skeleton.hpp"
#include "core/api.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace colby::core::abi {

	/// how many tracks one clip may carry.
	inline constexpr std::size_t MAX_TRACKS = 1024;

	/// how many keys, over every channel, one clip may carry.
	inline constexpr std::size_t MAX_KEYS = std::size_t{1} << 20;

	/// a track bound to no bone.
	inline constexpr std::uint16_t NO_BONE = UINT16_MAX;

	/// how many nodes one animation tree may carry.
	inline constexpr std::size_t MAX_NODES = 64;

	/// how many whole laps of travel are reconstructed, at most.
	inline constexpr std::size_t MAX_LAPS = 64;

	/// which part of a bone a track moves. declaration order is file order.
	enum class Channel : std::uint8_t {
		/// where the bone is.
		Position = 0,
		/// which way it is turned.
		Rotation = 1,
		/// how large it is.
		Scale = 2,
	};

	/// how a track moves between two keys. declaration order is file order.
	enum class Interpolation : std::uint8_t {
		/// moves smoothly between them.
		Linear = 0,
		/// holds the earlier one until the later arrives.
		Step = 1,
	};

	/// how many floats one key of a channel holds.
	[[nodiscard]] constexpr std::size_t channel_lanes(Channel channel) {
		return channel == Channel::Rotation ? 4U : 3U;
	}

	/// where this channel is in the word list.
	[[nodiscard]] constexpr std::uint8_t channel_code(Channel channel) {
		return static_cast<std::uint8_t>(channel);
	}

	/// the channel at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<Channel> channel_from_code(std::uint8_t code) {
		switch (code) {
		case 0:
			return Channel::Position;
		case 1:
			return Channel::Rotation;
		case 2:
			return Channel::Scale;
		default:
			return std::nullopt;
		}
	}

	/// where this interpolation is in the word list.
	[[nodiscard]] constexpr std::uint8_t interpolation_code(Interpolation interpolation) {
		return static_cast<std::uint8_t>(interpolation);
	}

	/// the interpolation at a place in the word list, if there is one.
	[[nodiscard]] constexpr std::optional<Interpolation> interpolation_from_code(std::uint8_t code) {
		switch (code) {
		case 0:
			return Interpolation::Linear;
		case 1:
			return Interpolation::Step;
		default:
			return std::nullopt;
		}
	}

	/// one animated channel of one bone.
	struct Track {
		/// the bone this moves, by name.
		std::string bone;
		/// which part of it this moves.
		Channel channel = Channel::Position;
		/// how it moves between keys.
		Interpolation interpolation = Interpolation::Linear;
		/// when each key happens, in seconds.
		std::vector<float> times;
		/// every key's lanes, tightly packed.
		std::vector<float> values;

		/// how many keys this holds, counting only whole ones.
		[[nodiscard]] std::size_t keys() const {
			return times.size();
		}

		/// how many lanes every key has.
		[[nodiscard]] constexpr std::size_t lanes() const {
			return channel_lanes(channel);
		}

		/// when the last key happens; an empty track ends at zero.
		[[nodiscard]] float end() const {
			return times.empty() ? 0.0F : times.back();
		}

		/// whether times and whole keys agree in number.
		[[nodiscard]] bool is_ordered() const {
			for (const float time : times) {
				if (!std::isfinite(time)) {
					return false;
				}
			}
			for (std::size_t index = 1; index < times.size(); ++index) {
				if (!(times[index - 1U] < times[index])) {
					return false;
				}
			}
			return true;
		}

		/// whether values hold only whole keys.
		[[nodiscard]] bool is_whole() const {
			return !times.empty() && values.size() == keys() * lanes();
		}

		/// one key's lanes, or none if they are not all there.
		[[nodiscard]] COLBY_CORE_API std::span<const float> key(std::size_t index) const;

		/// puts this channel where it belongs at one moment.
		COLBY_CORE_API void apply(float time, Transform& at) const;

		[[nodiscard]] bool operator==(const Track&) const = default;
	};

	/// one animation clip, as plain data.
	struct ClipData {
		/// every track, in the order the file wrote them.
		std::vector<Track> tracks;

		/// when the clip ends: the latest end of any track.
		[[nodiscard]] COLBY_CORE_API float duration() const;

		/// how many tracks there are.
		[[nodiscard]] std::size_t len() const {
			return tracks.size();
		}

		/// whether there are none.
		[[nodiscard]] bool is_empty() const {
			return tracks.empty();
		}

		/// how many keys there are over every track.
		[[nodiscard]] COLBY_CORE_API std::size_t keys() const;

		/// whether every track has one time per whole key.
		[[nodiscard]] COLBY_CORE_API bool is_ordered() const;

		/// whether every track holds whole keys only.
		[[nodiscard]] COLBY_CORE_API bool is_whole() const;

		/// a time inside the clip, wrapping when it loops.
		[[nodiscard]] COLBY_CORE_API float moment(float time, bool looping) const;

		/// samples the clip into one pose through a binding.
		COLBY_CORE_API void sample(float time, bool looping, std::span<const std::uint16_t> bones,
								   std::span<Transform> into) const;

		/// how the motion bone carries the pose between two normalized times.
		[[nodiscard]] COLBY_CORE_API struct Travel travel(std::string_view bone, const Transform& rest, float from,
														  float to, bool looping) const;

		[[nodiscard]] bool operator==(const ClipData&) const = default;
	};

	/// flat movement and turning about the vertical, nothing else.
	struct Travel {
		/// how far it moved on the ground plane.
		Vec3 moved = Vec3(0.0F);
		/// how far it turned about the vertical.
		float turned = 0.0F;

		/// no motion at all.
		static const Travel NONE;

		/// this motion followed by another.
		[[nodiscard]] COLBY_CORE_API Travel then(const Travel& next) const;

		/// the motion that undoes this one.
		[[nodiscard]] COLBY_CORE_API Travel inverse() const;

		/// part way between two motions; endpoint weights collapse exactly.
		[[nodiscard]] COLBY_CORE_API Travel lerp(const Travel& other, float t) const;

		/// carries one transform by this much.
		[[nodiscard]] COLBY_CORE_API Transform applied(const Transform& at) const;

		[[nodiscard]] bool operator==(const Travel&) const = default;
	};

	inline const Travel Travel::NONE{};

	/// one clip leaf of an animation tree.
	struct ClipNode {
		/// which clip to play.
		ClipId clip;
		/// where in it, normalized.
		float time = 0.0F;
		/// when the current motion bone carry began.
		float from = 0.0F;
		/// whether time wraps at the end.
		bool looping = false;

		[[nodiscard]] bool operator==(const ClipNode&) const = default;
	};

	/// one blend node of an animation tree.
	struct BlendNode {
		/// the first child node.
		std::uint16_t first = 0;
		/// the second child node.
		std::uint16_t second = 0;
		/// how much of the second to take.
		float weight = 0.0F;

		[[nodiscard]] bool operator==(const BlendNode&) const = default;
	};

	/// one mask node of an animation tree.
	struct MaskNode {
		/// where the pose outside the branch comes from.
		std::uint16_t first = 0;
		/// where the pose inside the branch is blended towards.
		std::uint16_t second = 0;
		/// the bone the branch starts at.
		std::uint16_t branch = 0;
		/// how far towards the second input inside the branch.
		float weight = 0.0F;

		[[nodiscard]] bool operator==(const MaskNode&) const = default;
	};

	/// one node of an animation tree.
	using Node = std::variant<ClipNode, BlendNode, MaskNode>;

	/// a tree of clips, blends and masks, parents before children.
	struct Tree {
		/// every node, in evaluation order.
		std::vector<Node> nodes;
		/// which of them is the answer.
		std::uint16_t root = 0;
		/// the bone that carries the character, or NO_BONE.
		std::uint16_t motion = NO_BONE;

		/// adds one node, makes it the answer, and returns where it went.
		std::uint16_t push(const Node& node) {
			const std::uint16_t at = nodes.size() > UINT16_MAX ? UINT16_MAX : static_cast<std::uint16_t>(nodes.size());
			nodes.push_back(node);
			root = at;
			return at;
		}

		/// how many nodes there are.
		[[nodiscard]] std::size_t len() const {
			return nodes.size();
		}

		/// whether there are none.
		[[nodiscard]] bool is_empty() const {
			return nodes.empty();
		}

		/// whether every child reference points backwards.
		[[nodiscard]] COLBY_CORE_API bool is_ordered() const;

		[[nodiscard]] bool operator==(const Tree&) const = default;
	};

	/// one registered animation clip.
	using Clip = Entry<ClipData>;

	/// a registry of clips plus what each of them means on each skeleton.
	class Clips {
	public:
		using const_iterator = Registry<ClipData>::const_iterator;

		/// a registry holding the null clip and nothing else.
		COLBY_CORE_API Clips();

		/// looks a clip up by name.
		[[nodiscard]] COLBY_CORE_API ClipId find(std::string_view name) const;

		/// registers a clip under a name, replacing whatever was there.
		COLBY_CORE_API ClipId insert(std::string_view name, ClipData data);

		/// one entry, by handle.
		[[nodiscard]] COLBY_CORE_API const Clip* get(ClipId clip) const;

		/// the tracks of one clip, by handle; unknown handles read as empty.
		[[nodiscard]] COLBY_CORE_API const ClipData& data(ClipId clip) const;

		/// how many clips there are, counting the null one.
		[[nodiscard]] COLBY_CORE_API std::size_t len() const;

		/// always false: slot zero always exists.
		[[nodiscard]] bool is_empty() const {
			return false;
		}

		/// every clip, in slot order, starting with the null one.
		[[nodiscard]] COLBY_CORE_API const_iterator begin() const;

		/// the end of the clips.
		[[nodiscard]] COLBY_CORE_API const_iterator end() const;

		/// works out which bone of a skeleton each of a clip's tracks moves, once.
		COLBY_CORE_API void bind(ClipId clip, SkeletonId skeleton, const Skeletons& skeletons);

		/// one bone index per track, or nothing if the pair was never bound.
		[[nodiscard]] COLBY_CORE_API std::span<const std::uint16_t> bones(ClipId clip, SkeletonId skeleton) const;

		/// works every binding out again whose clip or skeleton has been rewritten.
		COLBY_CORE_API void relink(const Skeletons& skeletons);

		/// how many clip-and-skeleton pairs have been worked out.
		[[nodiscard]] std::size_t bindings() const {
			return bindings_.size();
		}

	private:
		struct Binding {
			ClipId clip;
			SkeletonId skeleton;
			std::uint32_t clip_revision = 0;
			std::uint32_t skeleton_revision = 0;
			std::vector<std::uint16_t> bones;
		};

		Registry<ClipData> entries_;
		std::vector<Binding> bindings_;

		[[nodiscard]] std::optional<std::size_t> slot_of(ClipId clip, SkeletonId skeleton) const;
		[[nodiscard]] std::uint32_t revision(ClipId clip) const;
		void refresh(std::size_t index, const Skeletons& skeletons);
	};

	/// evaluates one animation tree into a run of local transforms.
	[[nodiscard]] COLBY_CORE_API bool evaluate(const Tree& tree, const Clips& clips, SkeletonId skeleton,
											   std::span<const Bone> bones, std::vector<Transform>& scratch,
											   std::vector<Transform>& out);

	/// how one animation tree carries its motion bone.
	[[nodiscard]] COLBY_CORE_API Travel travel(const Tree& tree, const Clips& clips, std::span<const Bone> bones);

} // namespace colby::core::abi
