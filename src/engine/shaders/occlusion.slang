// the step-7c sky-visibility estimate: a transliteration of
// rust/engine/occlusion.wgsl. two half-size passes integrate the open share of
// a cosine-weighted hemisphere in closed form from horizon slices, then average
// the rotations of a three-by-three tile over texels of the same surface.
// the wgsl-to-slang notes of scene.slang apply here as well.

struct Tuning {
	float4 view_x;
	float4 view_y;
	float4 view_z;
	float4 lens;
	float4 size;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;

[[vk::binding(0, 1)]]
Texture2D<float> prepass_depth;
[[vk::binding(1, 1)]]
Texture2D surfaces;

[[vk::binding(0, 2)]]
Texture2D raw;

static const uint SLICES = 3u;
static const uint STEPS = 8u;
static const uint TILE = 3u;
static const float RISE = 0.02;
static const float WIDEST = 0.5;
static const float PLANE = 0.02;
static const float PI = 3.14159265;
static const float HALF_PI = 1.57079633;

struct ScreenOutput {
	float4 clip_position : SV_Position;
};

[shader("vertex")]
ScreenOutput vertex_screen(uint index : SV_VertexID) {
	float x = float(int(index) / 2) * 4.0 - 1.0;
	float y = float(int(index) & 1) * 4.0 - 1.0;

	ScreenOutput output;
	output.clip_position = float4(x, y, 0.0, 1.0);

	return output;
}

// how far along the view a stored depth is.
float distance_of(float stored) {
	return tuning.lens.w / (stored + tuning.lens.z);
}

// where the middle of a pixel of the full picture is in view space, at a
// distance along the view.
float3 placed(int2 texel, float distance) {
	float2 share = (float2(texel) + 0.5) / tuning.size.xy;
	float across = share.x * 2.0 - 1.0;
	float up = 1.0 - share.y * 2.0;

	return float3(across * distance / tuning.lens.x, up * distance / tuning.lens.y, -distance);
}

// a direction in the world, turned into view space.
float3 into_view(float3 way) {
	return float3(dot(tuning.view_x.xyz, way), dot(tuning.view_y.xyz, way), dot(tuning.view_z.xyz, way));
}

// the cosine between the eye and one tap, or `low` for a tap that hides
// nothing.
float horizon(int2 texel, float3 here, float3 normal, float3 towards_eye, float low) {
	int2 size = int2(tuning.size.xy);

	if (any(texel < int2(0, 0)) || any(texel >= size)) {
		return low;
	}

	float stored = prepass_depth.Load(int3(texel, 0));

	if (stored >= 1.0) {
		return low;
	}

	float3 away = placed(texel, distance_of(stored)) - here;
	float reach = length(away);

	if (reach > tuning.size.z || reach < 1.0e-5) {
		return low;
	}

	if (dot(away, normal) <= RISE * reach) {
		return low;
	}

	return dot(away, towards_eye) / reach;
}

// the cosine-weighted share of a slice between the eye and a horizon at an
// angle `h`, for a normal at an angle `n` in that slice.
float arc(float h, float n, float cos_n, float sin_n) {
	return (cos_n + 2.0 * h * sin_n - cos(2.0 * h - n)) * 0.25;
}

// wgsl's round ties to even, while slang's own round ties away from nought.
// the taps' angles make exact halves often enough that the difference reads as
// a few last bits of the estimate, so spell the tie rule out here.
float round_even(float value) {
	float down = floor(value);
	float fraction = value - down;
	float up = down + 1.0;
	float half_down = down * 0.5;
	bool down_even = half_down == floor(half_down);

	if (fraction < 0.5) {
		return down;
	}
	if (fraction > 0.5) {
		return up;
	}
	return down_even ? down : up;
}

float2 round_even(float2 value) {
	return float2(round_even(value.x), round_even(value.y));
}

// where a texel is in the tile, as a rotation from nought to eight.
uint cell(int2 texel) {
	static const uint order[9] = {0u, 5u, 7u, 6u, 1u, 3u, 4u, 8u, 2u};
	uint2 at = uint2(texel) % uint2(TILE, TILE);

	return order[at.y * TILE + at.x];
}

[shader("fragment")]
float4 fragment_estimate(ScreenOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	int2 center = texel * 2;
	float stored = prepass_depth.Load(int3(center, 0));
	float4 held = surfaces.Load(int3(center, 0));

	if (stored >= 1.0 || held.w <= 0.0) {
		return float4(1.0, 0.0, 0.0, 0.0);
	}

	float along_view = distance_of(stored);
	float3 here = placed(center, along_view);
	float3 normal = normalize(into_view(held.xyz));
	float3 towards_eye = normalize(-here);

	// a pixel of the full picture per unit at a distance of one along the view
	float focal = tuning.lens.y * tuning.size.y * 0.5;

	uint rotation = cell(texel);
	float turn = (float(rotation) + 0.5) / 9.0;

	float hidden = 0.0;
	float whole = 0.0;

	for (uint slice = 0u; slice < SLICES; slice++) {
		float angle = (float(slice) + turn) * PI / float(SLICES);
		// a line through the pixel on the screen, and the plane through the eye
		// it lies in: a screen's y runs down where a view's runs up
		float2 way = float2(cos(angle), sin(angle));
		float3 flat = float3(way.x, -way.y, 0.0);
		float3 along = normalize(flat - towards_eye * dot(flat, towards_eye));

		// how far the reach is on the screen along this slice, in pixels
		float2 stretch = float2(
			along.x * -here.z + here.x * along.z,
			along.y * -here.z + here.y * along.z,
		);
		float widest = min(
			tuning.size.z * focal * length(stretch) / (here.z * here.z),
			tuning.size.y * WIDEST,
		);

		float3 axis = normalize(cross(along, towards_eye));
		float3 projected = normal - axis * dot(normal, axis);
		float weight = length(projected);

		if (weight < 1.0e-6) {
			continue;
		}

		float cos_n = clamp(dot(projected, towards_eye) / weight, 0.0, 1.0);
		float n = sign(dot(projected, along)) * acos(cos_n);
		float sin_n = sin(n);
		float low_ahead = cos(n + HALF_PI);
		float low_behind = cos(n - HALF_PI);

		float high_ahead = low_ahead;
		float high_behind = low_behind;

		for (uint tap = 0u; tap < STEPS; tap++) {
			float reach = max((float(tap) + 0.5) / float(STEPS) * widest, 1.0);
			int2 offset = int2(round_even(way * reach));

			high_ahead = max(high_ahead, horizon(center + offset, here, normal, towards_eye, low_ahead));
			high_behind = max(high_behind, horizon(center - offset, here, normal, towards_eye, low_behind));
		}

		float ahead = acos(clamp(high_ahead, -1.0, 1.0));
		float behind = -acos(clamp(high_behind, -1.0, 1.0));
		float open_ahead = acos(clamp(low_ahead, -1.0, 1.0));
		float open_behind = -acos(clamp(low_behind, -1.0, 1.0));
		float open_ahead_arc = arc(open_ahead, n, cos_n, sin_n);
		float open_behind_arc = arc(open_behind, n, cos_n, sin_n);

		// what each side hides, and nought to the last bit on a side no tap rose on
		float hid_ahead = high_ahead > low_ahead ? open_ahead_arc - arc(ahead, n, cos_n, sin_n) : 0.0;
		float hid_behind = high_behind > low_behind ? open_behind_arc - arc(behind, n, cos_n, sin_n) : 0.0;

		hidden += weight * (hid_ahead + hid_behind);
		whole += weight * (open_ahead_arc + open_behind_arc);
	}

	// divided by what the same slices add up to with nothing in the way
	float share = whole > 0.0 ? clamp(1.0 - hidden / whole, 0.0, 1.0) : 1.0;

	return float4(share, along_view, 0.0, 0.0);
}

[shader("fragment")]
float4 fragment_blur(ScreenOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	float4 here = raw.Load(int3(texel, 0));

	if (here.g <= 0.0) {
		return float4(1.0, 0.0, 0.0, 0.0);
	}

	float4 held = surfaces.Load(int3(texel * 2, 0));
	float3 normal = normalize(into_view(held.xyz));
	float3 middle = placed(texel * 2, here.g);
	uint2 raw_dimensions;
	raw.GetDimensions(raw_dimensions.x, raw_dimensions.y);
	int2 last = int2(raw_dimensions) - int2(1, 1);

	// what is hidden rather than what is seen, so that an average of nine
	// noughts is nought rather than a bit off one
	float short = 0.0;
	float count = 0.0;

	for (int down = -1; down <= 1; down++) {
		for (int across = -1; across <= 1; across++) {
			int2 at = texel + int2(across, down);

			if (any(at < int2(0, 0)) || any(at > last)) {
				continue;
			}

			float4 other = raw.Load(int3(at, 0));
			float off = abs(dot(placed(at * 2, other.g) - middle, normal));

			if (other.g <= 0.0 || off > PLANE * here.g) {
				continue;
			}

			short += 1.0 - other.r;
			count += 1.0;
		}
	}

	float lit = 1.0 - short / max(count, 1.0) * tuning.size.w;

	return float4(lit, here.g, 0.0, 0.0);
}
