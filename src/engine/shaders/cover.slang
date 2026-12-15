// the gpu cover test: a transliteration of rust/engine/cover.wgsl.
// six compute entries fold the prepass depth into a farthest-depth pyramid,
// test every oriented box against it, prefix-count the survivors in chunks and
// compact their placements batch-by-batch for indirect indexed draws.

struct Tuning {
	column_major float4x4 view_projection;
	float4 rect;
	uint4 counts;
};

struct Level {
	uint index;
	uint spare_a;
	uint spare_b;
	uint spare_c;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;
[[vk::binding(1, 0)]]
ConstantBuffer<Level> level;
[[vk::binding(2, 0)]]
Texture2D<float> depth;
[[vk::binding(3, 0)]]
Texture2D<float> below;
[[vk::binding(4, 0)]]
RWTexture2D<float> written;
[[vk::binding(5, 0)]]
Texture2D<float> pyramid;
[[vk::binding(6, 0)]]
StructuredBuffer<uint> reaches_words;
[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> kept;
[[vk::binding(8, 0)]]
StructuredBuffer<uint> placements;
[[vk::binding(9, 0)]]
RWStructuredBuffer<uint> compacted;
[[vk::binding(10, 0)]]
RWStructuredBuffer<uint> commands;
[[vk::binding(11, 0)]]
RWStructuredBuffer<uint> tally_words;
[[vk::binding(12, 0)]]
RWStructuredBuffer<uint> chunks;

static const uint PLACEMENT_WORDS = 32u;
static const uint COMMAND_WORDS = 5u;
static const uint INSTANCE_COUNT = 1u;
static const uint CHUNK = 16u;
static const uint CHUNKS = 64u;
static const float DEPTH_SLACK = 1.0e-6;

// one reach exactly as the host's 16-word c layout stores it.
struct Reach {
	float3 center;
	uint batch;
	float3 x;
	uint first;
	float3 y;
	uint triangles;
	float3 z;
	uint spare;
};

Reach reach_at(uint index) {
	const uint at = index * 16u;
	Reach out;
	out.center = float3(asfloat(reaches_words[at + 0u]), asfloat(reaches_words[at + 1u]), asfloat(reaches_words[at + 2u]));
	out.batch = reaches_words[at + 3u];
	out.x = float3(asfloat(reaches_words[at + 4u]), asfloat(reaches_words[at + 5u]), asfloat(reaches_words[at + 6u]));
	out.first = reaches_words[at + 7u];
	out.y = float3(asfloat(reaches_words[at + 8u]), asfloat(reaches_words[at + 9u]), asfloat(reaches_words[at + 10u]));
	out.triangles = reaches_words[at + 11u];
	out.z = float3(asfloat(reaches_words[at + 12u]), asfloat(reaches_words[at + 13u]), asfloat(reaches_words[at + 14u]));
	out.spare = reaches_words[at + 15u];
	return out;
}

uint2 level_size(uint index, uint2 rect) {
	uint shift = index + 1u;
	uint up = (1u << shift) - 1u;
	return max((rect + uint2(up, up)) >> uint2(shift, shift), uint2(1u, 1u));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void pyramid_first(uint3 id : SV_DispatchThreadID) {
	uint2 rect = uint2(tuning.rect.zw);
	uint2 size = level_size(0u, rect);
	if (any(id.xy >= size)) {
		return;
	}
	int2 origin = int2(tuning.rect.xy);
	int2 last = int2(rect) - 1;
	int2 at = int2(id.xy) * 2;
	float farthest = 0.0;
	for (int down = 0; down < 2; down += 1) {
		for (int across = 0; across < 2; across += 1) {
			int2 pixel = origin + min(at + int2(across, down), last);
			farthest = max(farthest, depth.Load(int3(pixel, 0)));
		}
	}
	written[int2(id.xy)] = farthest;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void pyramid_next(uint3 id : SV_DispatchThreadID) {
	uint2 rect = uint2(tuning.rect.zw);
	uint2 size = level_size(level.index, rect);
	if (any(id.xy >= size)) {
		return;
	}
	int2 last = int2(level_size(level.index - 1u, rect)) - 1;
	int2 at = int2(id.xy) * 2;
	float farthest = 0.0;
	for (int down = 0; down < 2; down += 1) {
		for (int across = 0; across < 2; across += 1) {
			int2 texel = min(at + int2(across, down), last);
			farthest = max(farthest, below.Load(int3(texel, 0)));
		}
	}
	written[int2(id.xy)] = farthest;
}

bool behind(Reach reach) {
	float2 low = float2(3.0e38, 3.0e38);
	float2 high = float2(-3.0e38, -3.0e38);
	float nearest = 1.0;
	for (uint corner = 0u; corner < 8u; corner += 1u) {
		float3 way = float3((corner & 1u) != 0u ? 1.0 : -1.0,
							(corner & 2u) != 0u ? 1.0 : -1.0,
							(corner & 4u) != 0u ? 1.0 : -1.0);
		float3 at = reach.center + reach.x * way.x + reach.y * way.y + reach.z * way.z;
		float4 clip = mul(tuning.view_projection, float4(at, 1.0));
		if (!(clip.w > 0.0) || !(clip.z >= 0.0)) {
			return false;
		}
		float3 ndc = clip.xyz / clip.w;
		float2 pixel = tuning.rect.xy + (ndc.xy * float2(0.5, -0.5) + 0.5) * tuning.rect.zw;
		nearest = min(nearest, ndc.z);
		low = min(low, pixel);
		high = max(high, pixel);
	}

	float2 span = tuning.rect.zw;
	float2 lowest = low - tuning.rect.xy;
	float2 highest = high - tuning.rect.xy;
	if (!all(highest >= float2(0.0, 0.0)) || !all(lowest < span)) {
		return false;
	}

	uint2 first = uint2(clamp(floor(lowest) - 1.0, float2(0.0, 0.0), span - 1.0));
	uint2 last = uint2(clamp(floor(highest) + 1.0, float2(0.0, 0.0), span - 1.0));
	uint side = max(last.x - first.x, last.y - first.y) + 1u;
	uint fits = uint(int(firstbithigh(side - 1u)) + 1);
	uint index = min(max(fits, 3u) - 3u, tuning.counts.y - 1u);
	uint2 size = level_size(index, uint2(span));
	uint2 start = first >> uint2(index + 1u, index + 1u);
	uint2 end = min(last >> uint2(index + 1u, index + 1u), size - 1u);
	float farthest = 0.0;
	for (uint down = start.y; down <= end.y; down += 1u) {
		for (uint across = start.x; across <= end.x; across += 1u) {
			farthest = max(farthest, pyramid.Load(int3(int2(across, down), int(index))));
		}
	}
	return nearest > farthest + DEPTH_SLACK;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void test(uint3 id : SV_DispatchThreadID) {
	uint index = id.x;
	if (index >= tuning.counts.x) {
		return;
	}
	Reach reach = reach_at(index);
	bool hidden = behind(reach);
	kept[index] = hidden ? 0u : 1u;
	if (hidden) {
		InterlockedAdd(tally_words[0], 1u);
		InterlockedAdd(tally_words[1], reach.triangles);
	}
}

[shader("compute")]
[numthreads(64, 1, 1)]
void count(uint3 id : SV_DispatchThreadID) {
	uint chunk = id.x;
	uint things = tuning.counts.x;
	uint start = chunk * CHUNK;
	if (start >= things) {
		return;
	}
	uint counted = 0u;
	for (uint index = start; index < min(start + CHUNK, things); index += 1u) {
		counted += kept[index];
	}
	chunks[chunk] = counted;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void gather(uint3 id : SV_DispatchThreadID) {
	uint chunk = id.x;
	if (chunk * CHUNK >= tuning.counts.x) {
		return;
	}
	uint counted = 0u;
	for (uint earlier = 0u; earlier < chunk; earlier += 1u) {
		counted += chunks[earlier];
	}
	chunks[CHUNKS + chunk] = counted;
}

uint kept_before(uint at) {
	uint chunk = at / CHUNK;
	uint counted = chunks[CHUNKS + chunk];
	for (uint index = chunk * CHUNK; index < at; index += 1u) {
		counted += kept[index];
	}
	return counted;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void compact(uint3 id : SV_DispatchThreadID) {
	uint index = id.x;
	uint count = tuning.counts.x;
	if (index >= count) {
		return;
	}
	Reach reach = reach_at(index);
	uint place = kept_before(index) - kept_before(reach.first);
	uint here = kept[index];
	if (here != 0u) {
		uint source = index * PLACEMENT_WORDS;
		uint into = (reach.first + place) * PLACEMENT_WORDS;
		for (uint word = 0u; word < PLACEMENT_WORDS; word += 1u) {
			compacted[into + word] = placements[source + word];
		}
	}
	bool closes = index + 1u == count || reach_at(min(index + 1u, count - 1u)).batch != reach.batch;
	if (closes) {
		commands[reach.batch * COMMAND_WORDS + INSTANCE_COUNT] = place + here;
	}
}
