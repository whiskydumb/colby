// the step-7d reflection filtering passes: a transliteration of
// rust/engine/reflection.wgsl. the trace itself is in scene.slang because it
// lights what it meets with the scene's own arithmetic; these two passes only
// average light already multiplied by its share and bring it back to full size.

struct Tuning {
	float4 view_x;
	float4 view_y;
	float4 view_z;
	float4 lens;
	float4 size;
	float4 rect;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;

[[vk::binding(0, 1)]]
Texture2D<float> prepass_depth;
[[vk::binding(1, 1)]]
Texture2D surfaces;

[[vk::binding(0, 2)]]
Texture2D source;

static const float SHARP = 0.1;
static const float SPREAD = 0.3;
static const float PLANE = 0.02;
static const float TURN = 0.9;
static const float CUTOFF = 0.6;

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

// where the middle of a pixel of the target is in view space, measured across
// the rectangle the picture is drawn into.
float3 placed(int2 pixel, float distance) {
	float2 share = (float2(pixel) + 0.5 - tuning.rect.xy) / tuning.rect.zw;
	float across = share.x * 2.0 - 1.0;
	float up = 1.0 - share.y * 2.0;

	return float3(across * distance / tuning.lens.x, up * distance / tuning.lens.y, -distance);
}

// a direction in the world, turned into view space.
float3 into_view(float3 way) {
	return float3(dot(tuning.view_x.xyz, way), dot(tuning.view_y.xyz, way), dot(tuning.view_z.xyz, way));
}

// the first texel of the half-sized buffers the rectangle covers.
int2 first_texel() {
	return int2(tuning.rect.xy) / 2;
}

// and the last, which a neighbor past the rectangle's edge is read as.
int2 last_texel() {
	return (int2(tuning.rect.xy + tuning.rect.zw) + 1) / 2 - 1;
}

// whether the pixel at `other` is part of the surface through `middle`.
bool on_plane(int2 other, float3 middle, float3 normal, float along) {
	float stored = prepass_depth.Load(int3(other, 0));

	if (stored >= 1.0) {
		return false;
	}

	float4 held = surfaces.Load(int3(other, 0));
	float off = abs(dot(placed(other, distance_of(stored)) - middle, normal));
	float facing = dot(normalize(into_view(held.xyz)), normal);

	return off <= PLANE * along && facing >= TURN && held.w < CUTOFF;
}

// each texel averaged with the eight around it that lie on its surface, by as
// much of each as its roughness says.
[shader("fragment")]
float4 fragment_average(ScreenOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	float4 own = source.Load(int3(texel, 0));
	int2 pixel = texel * 2;
	float stored = prepass_depth.Load(int3(pixel, 0));
	float4 held = surfaces.Load(int3(pixel, 0));
	float spread = clamp((held.w - SHARP) / (SPREAD - SHARP), 0.0, 1.0);

	if (stored >= 1.0 || held.w <= 0.0 || held.w >= CUTOFF || spread <= 0.0) {
		return own;
	}

	float along = distance_of(stored);
	float3 middle = placed(pixel, along);
	float3 normal = normalize(into_view(held.xyz));
	int2 first = first_texel();
	int2 last = last_texel();
	float4 total = own;
	float weight = 1.0;

	for (int down = -1; down <= 1; down++) {
		for (int across = -1; across <= 1; across++) {
			int2 at = texel + int2(across, down);

			if ((across == 0 && down == 0) || any(at < first) || any(at > last)) {
				continue;
			}

			if (!on_plane(at * 2, middle, normal, along)) {
				continue;
			}

			total += source.Load(int3(at, 0)) * spread;
			weight += spread;
		}
	}

	return total / weight;
}

// the half-sized buffer at the whole picture's size, blended only across the
// pixel's own surface.
[shader("fragment")]
float4 fragment_upsample(ScreenOutput input) : SV_Target {
	int2 pixel = int2(input.clip_position.xy);
	float stored = prepass_depth.Load(int3(pixel, 0));
	float4 held = surfaces.Load(int3(pixel, 0));

	if (stored >= 1.0 || held.w <= 0.0 || held.w >= CUTOFF) {
		return float4(0.0, 0.0, 0.0, 0.0);
	}

	int2 first = first_texel();
	int2 last = last_texel();
	int2 base = pixel / 2;
	float2 t = float2(pixel - base * 2) * 0.5;
	int2 places[4] = {
		clamp(base, first, last),
		clamp(base + int2(1, 0), first, last),
		clamp(base + int2(0, 1), first, last),
		clamp(base + int2(1, 1), first, last),
	};

	float4 texels[4] = {
		source.Load(int3(places[0], 0)),
		source.Load(int3(places[1], 0)),
		source.Load(int3(places[2], 0)),
		source.Load(int3(places[3], 0)),
	};

	if (texels[0].a <= 0.0 && texels[1].a <= 0.0 && texels[2].a <= 0.0 && texels[3].a <= 0.0) {
		return float4(0.0, 0.0, 0.0, 0.0);
	}

	float along = distance_of(stored);
	float3 here = placed(pixel, along);
	float3 normal = normalize(into_view(held.xyz));

	bool own[4];
	uint nearest = 0u;
	float closest = 3.4e38;
	uint nearest_own = 4u;
	float closest_own = 3.4e38;

	for (uint index = 0u; index < 4u; index++) {
		int2 at = places[index];
		float other = prepass_depth.Load(int3(at * 2, 0));
		float gap = abs(distance_of(other) - along);

		own[index] = on_plane(at * 2, here, normal, along);

		if (gap < closest) {
			closest = gap;
			nearest = index;
		}

		if (own[index] && gap < closest_own) {
			closest_own = gap;
			nearest_own = index;
		}
	}

	uint stand_in = nearest_own < 4u ? nearest_own : nearest;

	for (uint index = 0u; index < 4u; index++) {
		if (!own[index]) {
			texels[index] = texels[stand_in];
		}
	}

	float4 upper = texels[0] + (texels[1] - texels[0]) * t.x;
	float4 lower = texels[2] + (texels[3] - texels[2]) * t.x;

	return upper + (lower - upper) * t.y;
}
