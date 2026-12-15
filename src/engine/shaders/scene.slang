// the step-7a mesh/pbr pass: a transliteration of rust/engine/shader.wgsl's
// in-scope slice - the static vertex stage and the opaque and masked fragment
// entry points, with everything they call. decals, skinning, baked and probed
// light and the sky itself are bound but inert in this slice: the uniforms say
// so and the arithmetic folds
// to the same lines the rust shader folds to, transliterated expression for
// expression so the rounding matches.
//
// wgsl-to-slang notes, for the reader checking one against the other:
// `textureSample(t, s, uv)` is `t.Sample(s, uv)`, `textureLoad` is `t.Load`,
// `mix` is `lerp`, `inverseSqrt` is `rsqrt`, `dpdx/dpdy` are `ddx/ddy`, and a
// matrix built from its columns is written as the transpose of the row-wise
// constructor, which is a relabeling rather than an arithmetic step. matrices
// in constant buffers are column_major so the cpu's bytes land exactly where
// glam put them.

struct Globals {
	column_major float4x4 view_projection;
	column_major float4x4 inverse_view_projection;
	float4 light;
	float4 ambient;
	float4 eye;
	float4 forward;
	column_major float4x4 light_view_projection[4];
	float4 splits;
	float4 cascade_texels;
	float4 shadow;
	Tile cascade_tiles[4];
	Tile lamp_tiles[16];
	column_major float4x4 lamp_views[16];
	float4 fog;
	float4 sky_zenith;
	float4 sky_horizon;
	float4 sky_ground;
	uint4 counts;
	float4 probe_grid;
	uint4 probe_counts;
	Lamp lamps[32];
	Paint decals[32];
};

struct Tile {
	float4 bounds;
	float4 place;
};

struct Lamp {
	float4 position_range;
	float4 color;
	float4 direction;
	float4 shadow;
};

struct Paint {
	float4 rows[3];
	float4 color;
	float4 normal;
	float4 tint;
	float4 surface;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Globals> globals;

// the decals' atlas, the environment, the split-sum table, the share of the
// sky, what reflections found, the lightmap and the probes: all of them stand
// ins in this slice, bound because the pipeline layout names them.
[[vk::binding(1, 0)]]
Texture2D decal_colors;
[[vk::binding(2, 0)]]
Texture2D decal_numbers;
[[vk::binding(3, 0)]]
SamplerState decal_sampler;
[[vk::binding(4, 0)]]
TextureCube environment;
[[vk::binding(5, 0)]]
SamplerState environment_sampler;
[[vk::binding(6, 0)]]
Texture2D split_sum;
[[vk::binding(7, 0)]]
SamplerState split_sampler;
[[vk::binding(8, 0)]]
Texture2D occlusion;
[[vk::binding(9, 0)]]
Texture2D reflections;
[[vk::binding(10, 0)]]
Texture2D lightmap;
[[vk::binding(11, 0)]]
SamplerState lightmap_sampler;
[[vk::binding(12, 0)]]
StructuredBuffer<float4> places;
[[vk::binding(13, 0)]]
Texture2D probe_light;

static const float SPLIT_SIDE = 64.0;

[[vk::binding(0, 1)]]
Texture2D albedo;
[[vk::binding(1, 1)]]
SamplerState surface_sampler;
[[vk::binding(2, 1)]]
Texture2D normal_map;

struct Finish {
	float4 glow;
	float4 turn;
	float4 shift;
	uint4 flags;
};

[[vk::binding(10, 1)]]
ConstantBuffer<Finish> finish;
[[vk::binding(11, 1)]]
Texture2D finish_map;
[[vk::binding(12, 1)]]
Texture2D occlusion_map;
[[vk::binding(13, 1)]]
Texture2D glow_map;

[[vk::binding(0, 2)]]
Texture2DArray shadow_maps;
[[vk::binding(1, 2)]]
SamplerComparisonState shadow_sampler;

[[vk::binding(0, 3)]]
StructuredBuffer<float4x4> joints;

static const uint MAX_LAMPS = 32u;
static const uint MAX_DECALS = 32u;
static const uint MAX_LOCAL_TILES = 16u;
static const uint UNDECALED = 1u;
static const uint UNLIT = 1u;
static const uint OCCLUSION_UV2 = 2u;
static const uint GLOW_UV2 = 4u;
static const float MASK_CUTOFF = 0.5;
static const float MIN_ROUGHNESS = 0.045;
static const float HDR_CEILING = 32768.0;

// the geometry and the instance in one struct, because the alternative does
// not work: slang honors vk::location on the fields of one input struct and
// quietly renumbers the fields of a second. vulkan binds attributes by
// location across every buffer at once, so nothing here decides which buffer
// a field arrives from - the pipeline's own tables do.
struct VertexInput {
	[[vk::location(0)]] float3 position;
	[[vk::location(1)]] float3 normal;
	[[vk::location(2)]] float2 uv;
	[[vk::location(3)]] float4 tangent;
	[[vk::location(4)]] float4 model_0;
	[[vk::location(5)]] float4 model_1;
	[[vk::location(6)]] float4 model_2;
	[[vk::location(7)]] float4 model_3;
	[[vk::location(8)]] float4 tint;
	[[vk::location(9)]] float4 surface;
	[[vk::location(10)]] float4 normal_scale;
	[[vk::location(11)]] uint4 skin;
	[[vk::location(14)]] float4 paint;
	[[vk::location(15)]] float2 uv2;
};

struct SkinnedVertexInput {
	[[vk::location(0)]] float3 position;
	[[vk::location(1)]] float3 normal;
	[[vk::location(2)]] float2 uv;
	[[vk::location(3)]] float4 tangent;
	[[vk::location(4)]] float4 model_0;
	[[vk::location(5)]] float4 model_1;
	[[vk::location(6)]] float4 model_2;
	[[vk::location(7)]] float4 model_3;
	[[vk::location(8)]] float4 tint;
	[[vk::location(9)]] float4 surface;
	[[vk::location(10)]] float4 normal_scale;
	[[vk::location(11)]] uint4 skin;
	[[vk::location(12)]] uint4 bones;
	[[vk::location(13)]] float4 weights;
	[[vk::location(14)]] float4 paint;
	[[vk::location(15)]] float2 uv2;
};

struct VertexOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float3 normal;
	[[vk::location(1)]] float4 tint;
	[[vk::location(2)]] float2 uv;
	[[vk::location(3)]] float3 world_position;
	[[vk::location(4)]] float2 surface;
	[[vk::location(5)]] float4 tangent;
	[[vk::location(6)]] nointerpolation uint flags;
	[[vk::location(7)]] float paint_alpha;
	[[vk::location(8)]] float2 uv2;
	[[vk::location(9)]] centroid float2 lightmap;
};

// an instance's four columns, put back together. the row-wise constructor is
// transposed, which relabels rather than rounds.
float4x4 model_of(VertexInput instance) {
	return transpose(float4x4(
		instance.model_0,
		instance.model_1,
		instance.model_2,
		instance.model_3,
	));
}

float2 turned(float2 uv, float4 turn) {
	return float2(turn.x * uv.x + turn.y * uv.y, turn.z * uv.x + turn.w * uv.y);
}

// everything both entry points do once the model matrix is settled.
VertexOutput place(VertexInput vertex, VertexInput instance, float4x4 model) {
	float4 world_position = mul(model, float4(vertex.position, 1.0));

	VertexOutput output;
	output.clip_position = mul(globals.view_projection, world_position);
	float3 normal = vertex.normal * instance.normal_scale.xyz;
	output.normal = mul(model, float4(normal, 0.0)).xyz;
	output.tangent = float4(
		mul(model, float4(vertex.tangent.xyz, 0.0)).xyz,
		vertex.tangent.w,
	);
	output.tint = float4(instance.tint.rgb * vertex.paint.rgb, instance.tint.a);
	output.paint_alpha = vertex.paint.a;
	output.uv = finish.shift.xy + turned(vertex.uv * instance.surface.zw, finish.turn);
	output.uv2 = vertex.uv2;
	float4 kept = places[instance.skin.w];
	output.lightmap = kept.zw + vertex.uv2 * kept.xy;
	output.world_position = world_position.xyz;
	output.surface = instance.surface.xy;
	output.flags = instance.skin.z;

	return output;
}

// rust shader.wgsl skinning(): a zero-count run is identity, and every bone
// index past the end of its run reads the run's last matrix instead.
float4x4 skinning(SkinnedVertexInput vertex) {
	uint count = vertex.skin.y;
	if (count == 0u) {
		return float4x4(
			1.0, 0.0, 0.0, 0.0,
			0.0, 1.0, 0.0, 0.0,
			0.0, 0.0, 1.0, 0.0,
			0.0, 0.0, 0.0, 1.0,
		);
	}
	uint at = vertex.skin.x;
	uint last = count - 1u;
	return joints[at + min(vertex.bones.x, last)] * vertex.weights.x +
		joints[at + min(vertex.bones.y, last)] * vertex.weights.y +
		joints[at + min(vertex.bones.z, last)] * vertex.weights.z +
		joints[at + min(vertex.bones.w, last)] * vertex.weights.w;
}

[shader("vertex")]
VertexOutput vertex_main(VertexInput vertex) {
	return place(vertex, vertex, model_of(vertex));
}

VertexInput unskin(SkinnedVertexInput vertex) {
	VertexInput out;
	out.position = vertex.position;
	out.normal = vertex.normal;
	out.uv = vertex.uv;
	out.tangent = vertex.tangent;
	out.model_0 = vertex.model_0;
	out.model_1 = vertex.model_1;
	out.model_2 = vertex.model_2;
	out.model_3 = vertex.model_3;
	out.tint = vertex.tint;
	out.surface = vertex.surface;
	out.normal_scale = vertex.normal_scale;
	out.skin = vertex.skin;
	out.paint = vertex.paint;
	out.uv2 = vertex.uv2;
	return out;
}

float4x4 skinned_model(SkinnedVertexInput vertex) {
	return mul(model_of(unskin(vertex)), skinning(vertex));
}

[shader("vertex")]
VertexOutput vertex_skinned(SkinnedVertexInput vertex) {
	VertexInput plain = unskin(vertex);
	return place(plain, plain, skinned_model(vertex));
}

// the shading normal: the geometry's, turned by the map.
float3 shading_normal(VertexOutput input) {
	float3 normal = normalize(input.normal);
	float3 leaning = input.tangent.xyz;
	float3 tangent = leaning - normal * dot(normal, leaning);

	if (dot(tangent, tangent) < 1.0e-12) {
		return normal;
	}

	float3 along_u = normalize(tangent);
	float3 along_v = cross(normal, along_u) * input.tangent.w;
	float3 sampled = normal_map.Sample(surface_sampler, input.uv).xyz * 2.0 - 1.0;

	return normalize(
		along_u * sampled.x + along_v * sampled.y + normal * sampled.z,
	);
}

// how much of the sky a pixel's surface sees: one texel in this slice, which
// says all of it. transliterated whole, because the day the estimate arrives
// this is its arithmetic.
float occlusion_at(float2 pixel, float along_view, float slope) {
	uint2 dimensions;
	occlusion.GetDimensions(dimensions.x, dimensions.y);
	int2 last = int2(dimensions) - int2(1, 1);
	int2 at = int2(pixel);
	int2 base = at / 2;
	float2 t = float2(at - base * 2) * 0.5;

	float4 texels[4];
	texels[0] = occlusion.Load(int3(min(base, last), 0));
	texels[1] = occlusion.Load(int3(min(base + int2(1, 0), last), 0));
	texels[2] = occlusion.Load(int3(min(base + int2(0, 1), last), 0));
	texels[3] = occlusion.Load(int3(min(base + int2(1, 1), last), 0));
	float within = slope * 1.5 + along_view * 1.0e-3;

	float nearest = texels[0].r;
	float closest = abs(texels[0].g - along_view);

	for (uint index = 1u; index < 4u; index++) {
		float off = abs(texels[index].g - along_view);

		if (off < closest) {
			closest = off;
			nearest = texels[index].r;
		}
	}

	float shares[4];

	for (uint index = 0u; index < 4u; index++) {
		bool own = abs(texels[index].g - along_view) <= within;

		shares[index] = own ? texels[index].r : nearest;
	}

	float upper = shares[0] + (shares[1] - shares[0]) * t.x;
	float lower = shares[2] + (shares[3] - shares[2]) * t.x;

	return upper + (lower - upper) * t.y;
}

// how much of the sky the point a fragment shades can see: the distance is the
// w the view's own matrix gives the point.
float seen(VertexOutput input) {
	float along_view = mul(globals.view_projection, float4(input.world_position, 1.0)).w;

	return occlusion_at(input.clip_position.xy, along_view, fwidth(along_view));
}

// what a fragment's reflection found on the picture, or the one texel of
// nought bound when the reflection passes did not run.
float4 found_at(float2 pixel) {
	uint2 dimensions;
	reflections.GetDimensions(dimensions.x, dimensions.y);
	int2 last = int2(dimensions) - int2(1, 1);

	return reflections.Load(int3(min(int2(pixel), last), 0));
}

// how much of the surface's microfacets point along the half vector.
float distribution_ggx(float normal_dot_half, float roughness) {
	float a = roughness * roughness;
	float aside = 1.0 - normal_dot_half * normal_dot_half;
	float along = normal_dot_half * a;
	float k = a / (aside + along * along);

	return k * k / 3.14159265;
}

// how much of them shadow each other, already divided by 4 n.l n.v.
float visibility_smith(float normal_dot_view, float normal_dot_light, float roughness) {
	float a = roughness * roughness;
	float a2 = a * a;
	float view = normal_dot_light * sqrt(normal_dot_view * normal_dot_view * (1.0 - a2) + a2);
	float light = normal_dot_view * sqrt(normal_dot_light * normal_dot_light * (1.0 - a2) + a2);

	return 0.5 / (view + light);
}

// schlick's approximation.
float3 fresnel_schlick(float view_dot_half, float3 f0) {
	return f0 + (float3(1.0, 1.0, 1.0) - f0) * pow(clamp(1.0 - view_dot_half, 0.0, 1.0), 5.0);
}

// what the environment sends back along one direction, at one roughness.
// level nought is the cube itself and the last level is the hemisphere averaged.
float3 reflected_radiance(float3 way, float roughness) {
	float last = max(globals.sky_horizon.w - 1.0, 0.0);
	return environment.SampleLevel(environment_sampler, way, clamp(roughness, 0.0, 1.0) * last).rgb;
}

// the diffuse half of that answer, along the normal.
float3 ambient_radiance(float3 way) {
	return reflected_radiance(way, 1.0);
}

// the lobe integrated over the hemisphere, read out of the split-sum table.
float3 ambient_brdf(float normal_dot_view, float3 f0, float roughness) {
	float2 asked = float2(clamp(normal_dot_view, 0.0, 1.0), clamp(roughness, 0.0, 1.0));
	float2 place = (asked * (SPLIT_SIDE - 1.0) + 0.5) / SPLIT_SIDE;
	float2 table = split_sum.SampleLevel(split_sampler, place, 0.0).rg;
	float3 once = f0 * table.x + float3(table.y, table.y, table.y);
	float kept = max(table.x + table.y, 1.0e-4);

	return once * (float3(1.0, 1.0, 1.0) + f0 * (1.0 / kept - 1.0));
}

// what the body of a material gets once the reflection off its face has taken
// its share.
float3 ambient_diffuse(float3 diffuse_color, float3 reflected) {
	return diffuse_color * max(float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0) - reflected);
}

// what one light of any kind does to a surface.
float3 lit_by(
	float3 normal,
	float3 towards_eye,
	float3 towards_light,
	float3 f0,
	float3 diffuse_color,
	float roughness,
	float normal_dot_view,
) {
	float3 half_vector = normalize(towards_light + towards_eye);
	float normal_dot_light = max(dot(normal, towards_light), 0.0);
	float normal_dot_half = clamp(dot(normal, half_vector), 0.0, 1.0);
	float view_dot_half = max(dot(towards_eye, half_vector), 0.0);

	float3 fresnel = fresnel_schlick(view_dot_half, f0);
	float3 specular = fresnel
		* distribution_ggx(normal_dot_half, roughness)
		* visibility_smith(normal_dot_view, normal_dot_light, roughness);
	float3 diffuse = (float3(1.0, 1.0, 1.0) - fresnel) * diffuse_color / 3.14159265;

	return (diffuse + specular) * normal_dot_light * 3.14159265;
}

// how much of a lamp survives the distance to a point.
float lamp_falloff(float distance_square, float range_square) {
	float factor = distance_square / max(range_square, 0.0001);
	float smoothed = clamp(1.0 - factor * factor, 0.0, 1.0);

	return smoothed * smoothed / max(distance_square, 0.0001);
}

// where a point lands in one shadow map, and how far along its depth. one
// shape serves the sun's cascades and a lamp's tiles, as it does in the wgsl.
struct Landing {
	uint tile;
	float2 uv;
	float depth;
	bool inside;
};

// which of a lamp's maps a point falls in, and where. a cone uses its one map;
// a point picks the face the largest component of the direction names, in
// +x -x +y -y +z -z order.
Landing lamp_landing(Lamp lamp, float3 at) {
	uint count = uint(max(lamp.shadow.y, 0.0));
	uint first = uint(max(lamp.shadow.x, 0.0));
	Landing outside = {0u, float2(0.0, 0.0), 0.0, false};

	uint face = 0u;
	if (count > 1u) {
		float3 away = at - lamp.position_range.xyz;
		float3 size = abs(away);

		if (size.x >= size.y && size.x >= size.z) {
			face = away.x > 0.0 ? 0u : 1u;
		} else if (size.y >= size.z) {
			face = away.y > 0.0 ? 2u : 3u;
		} else {
			face = away.z > 0.0 ? 4u : 5u;
		}
	}

	uint index = min(first + face, MAX_LOCAL_TILES - 1u);
	float4 clip = mul(globals.lamp_views[index], float4(at, 1.0));

	if (clip.w <= 0.0) {
		return outside;
	}

	float3 ndc = clip.xyz / clip.w;
	if (ndc.z <= 0.0 || ndc.z >= 1.0) {
		return outside;
	}

	// clip space counts y upwards and a texture counts it down.
	float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
	Landing landed = {index, uv, ndc.z, true};
	return landed;
}

// how much of one lamp's light reaches a point: one is lit, zero is in shadow.
// the pushed point, not the plain one, picks the face, exactly as the wgsl.
float lamp_shadowing(Lamp lamp, float3 world_position, float3 normal, float lean) {
	uint count = uint(max(lamp.shadow.y, 0.0));
	if (globals.shadow.z < 0.5 || count == 0u) {
		return 1.0;
	}

	float reach = length(world_position - lamp.position_range.xyz);
	float push = lamp.shadow.z * reach * lerp(2.0, 4.0, clamp(lean, 0.0, 1.0));
	Landing landed = lamp_landing(lamp, world_position + normal * push);

	if (!landed.inside) {
		return 1.0;
	}

	return gather(globals.lamp_tiles[landed.tile], landed.uv, landed.depth);
}

// everything the local lights add at one point. the array is walked whole and
// the ones past counts.x are not there.
float3 lamps_at(
	float3 world_position,
	float3 normal,
	float3 towards_eye,
	float3 f0,
	float3 diffuse_color,
	float roughness,
	float normal_dot_view,
) {
	float3 total = float3(0.0, 0.0, 0.0);
	uint count = min(globals.counts.x, MAX_LAMPS);

	for (uint index = 0u; index < count; index++) {
		Lamp lamp = globals.lamps[index];
		float3 towards = lamp.position_range.xyz - world_position;
		float distance_square = dot(towards, towards);
		float range_square = lamp.position_range.w * lamp.position_range.w;

		if (distance_square >= range_square) {
			continue;
		}

		float3 towards_light = towards * rsqrt(max(distance_square, 1.0e-8));
		float along = dot(-lamp.direction.xyz, towards_light);
		float cone = clamp(along * lamp.color.w + lamp.direction.w, 0.0, 1.0);
		float lean = 1.0 - clamp(dot(normal, towards_light), 0.0, 1.0);

		total += lit_by(
			normal,
			towards_eye,
			towards_light,
			f0,
			diffuse_color,
			roughness,
			normal_dot_view,
		)
			* lamp.color.rgb
			* lamp_falloff(distance_square, range_square)
			* cone
			* cone
			* lamp_shadowing(lamp, world_position, normal, lean);
	}

	return total;
}

float cascade_texel(int slice) {
	if (slice == 3) { return globals.cascade_texels.w; }
	if (slice == 2) { return globals.cascade_texels.z; }
	if (slice == 1) { return globals.cascade_texels.y; }

	return globals.cascade_texels.x;
}

// where a point lands in one cascade's map, and how far along its depth.
Landing cascade_landing(float3 at, int slice) {
	float4 clip = mul(globals.light_view_projection[slice], float4(at, 1.0));
	float3 ndc = clip.xyz / clip.w;

	if (ndc.z <= 0.0 || ndc.z >= 1.0) {
		Landing empty = {0u, float2(0.0, 0.0), 0.0, false};
		return empty;
	}

	// clip space counts y upwards and a texture counts it down.
	float2 uv = float2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
	Landing landed = {uint(slice), uv, ndc.z, true};
	return landed;
}

// how much of one map's light reaches a point already projected into it.
float gather(Tile tile, float2 at, float depth) {
	float step = globals.shadow.x;
	int layer = int(tile.place.w);
	float lit = 0.0;

	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			float2 offset = float2(float(x), float(y)) * step;
			float2 uv = clamp(tile.place.xy + at * tile.place.z + offset, tile.bounds.xy, tile.bounds.zw);
			lit += shadow_maps.SampleCmpLevelZero(shadow_sampler, float3(uv, float(layer)), depth);
		}
	}

	return lit / 9.0;
}

// how much of the sun's light reaches a point.
float shadowing(float3 world_position, float3 normal, float lean, int slice) {
	if (globals.shadow.z < 0.5 || slice >= 4) {
		return 1.0;
	}

	float push = cascade_texel(slice) * lerp(2.0, 4.0, clamp(lean, 0.0, 1.0));
	float3 at = world_position + normal * push;
	Landing landed = cascade_landing(at, slice);

	if (!landed.inside) {
		return 1.0;
	}

	return gather(globals.cascade_tiles[landed.tile], landed.uv, landed.depth);
}

int cascade_of(float view_depth) {
	if (view_depth > globals.splits.w) {
		return 4;
	}

	int slice = 3;
	if (view_depth <= globals.splits.z) { slice = 2; }
	if (view_depth <= globals.splits.y) { slice = 1; }
	if (view_depth <= globals.splits.x) { slice = 0; }

	return slice;
}

float3 cascade_color(int slice) {
	if (slice <= 0) { return float3(1.0, 0.55, 0.55); }
	if (slice == 1) { return float3(0.55, 1.0, 0.55); }
	if (slice == 2) { return float3(0.55, 0.7, 1.0); }
	if (slice == 3) { return float3(1.0, 0.95, 0.55); }

	return float3(1.0, 1.0, 1.0);
}

// a surface faded towards the fog by how far away it is. a density of nought
// makes exp(0), which is one, which is the surface untouched.
float3 fogged(float3 color, float3 world_position) {
	float away = length(world_position - globals.eye.xyz) * globals.fog.w;

	return lerp(globals.fog.rgb, color, exp(-away * away));
}

// what one point of a surface is made of, before it is lit.
struct Surface {
	float3 color;
	float metallic;
	float roughness;
	float3 normal;
	float occlusion;
	float3 emission;
};

// which of the two sets of coordinates a picture is read at.
float2 set_of(VertexOutput input, uint bit) {
	return (finish.flags.x & bit) != 0u ? input.uv2 : input.uv;
}

// a normal map's direction, laid on a surface along a decal's own axes.
float3 bent_normal(float3 normal, float3 right, float3 numbers) {
	float3 flat = right - normal * dot(normal, right);
	if (dot(flat, flat) < 1.0e-12) {
		return normal;
	}

	float3 along_u = normalize(flat);
	float3 along_v = -cross(normal, along_u);

	return normalize(along_u * numbers.x + along_v * numbers.y + normal * numbers.z);
}

// one decal painted onto a surface, and every decal over the point. translit-
// erated whole; the host fills the same flat array the rust pass fills.
Surface painted_by(Surface start, Paint decal, float3 local, float3 facing, float3 across, float3 down) {
	Surface surface = start;

	float2 uv = float2(local.x + 0.5, 0.5 - local.y);
	float2 along_x = float2(dot(decal.rows[0].xyz, across), -dot(decal.rows[1].xyz, across));
	float2 along_y = float2(dot(decal.rows[0].xyz, down), -dot(decal.rows[1].xyz, down));

	float4 picture = decal.tint;
	if (any(decal.color.xy > float2(0.0, 0.0))) {
		picture *= decal_colors.SampleGrad(
			decal_sampler,
			decal.color.xy + uv * decal.color.zw,
			along_x * decal.color.zw,
			along_y * decal.color.zw,
		);
	}

	float depth = abs(local.z) * 2.0;
	float square = depth * depth;
	float edge = 1.0 - square * square * square * square;
	float turned = dot(facing, normalize(decal.rows[2].xyz)) * 0.5 + 0.5;
	float fade = decal.surface.z;
	float facing_fade = fade > 0.0 ? smoothstep(fade, 1.0, turned) : 1.0;
	float amount = clamp(picture.a * edge * facing_fade, 0.0, 1.0);

	surface.color = lerp(surface.color, picture.rgb, amount);
	surface.metallic = lerp(surface.metallic, decal.surface.x, amount);
	surface.roughness = lerp(surface.roughness, decal.surface.y, amount);

	if (any(decal.normal.xy > float2(0.0, 0.0))) {
		float3 numbers = decal_numbers.SampleGrad(
			decal_sampler,
			decal.normal.xy + uv * decal.normal.zw,
			along_x * decal.normal.zw,
			along_y * decal.normal.zw,
		).xyz * 2.0 - 1.0;
		float3 right = normalize(decal.rows[0].xyz);
		float3 bent = bent_normal(surface.normal, right, numbers);

		surface.normal = normalize(lerp(surface.normal, bent, amount));
	}

	return surface;
}

Surface painted(Surface start, float3 world_position, float3 facing, float3 across, float3 down) {
	Surface surface = start;
	uint count = min(globals.counts.y, MAX_DECALS);

	for (uint index = 0u; index < count; index++) {
		Paint decal = globals.decals[index];
		float3 local = float3(
			dot(decal.rows[0].xyz, world_position) + decal.rows[0].w,
			dot(decal.rows[1].xyz, world_position) + decal.rows[1].w,
			dot(decal.rows[2].xyz, world_position) + decal.rows[2].w,
		);

		if (any(abs(local) > float3(0.5, 0.5, 0.5))) {
			continue;
		}

		surface = painted_by(surface, decal, local, facing, across, down);
	}

	return surface;
}

// what one point of a surface is once its own picture and every decal over it
// have had their say.
Surface surface_at(VertexOutput input, float4 sampled) {
	float3 across = ddx(input.world_position);
	float3 down = ddy(input.world_position);
	float4 numbers = finish_map.Sample(surface_sampler, input.uv);
	float occluded = occlusion_map.Sample(surface_sampler, set_of(input, OCCLUSION_UV2)).r;
	float3 glowing = glow_map.Sample(surface_sampler, set_of(input, GLOW_UV2)).rgb;

	Surface surface;
	surface.color = input.tint.rgb * sampled.rgb;
	surface.metallic = input.surface.x * numbers.b;
	surface.roughness = input.surface.y * numbers.g;
	surface.normal = shading_normal(input);
	surface.occlusion = 1.0 + finish.glow.a * (occluded - 1.0);
	surface.emission = finish.glow.rgb * glowing;

	if ((input.flags & UNDECALED) == 0u) {
		surface = painted(surface, input.world_position, normalize(input.normal), across, down);
	}

	return surface;
}

// one face of the probes round a point, between the two grid layers it stands
// between. coordinates are texel middles divided by the flat picture's size.
float3 probe_face(float3 held, float face, float2 layers, float up) {
	float3 counts = float3(globals.probe_counts.xyz);
	float2 size = float2(6.0 * counts.x, counts.y * counts.z);
	float column = face * counts.x + held.x + 0.5;
	float2 below = float2(column, layers.x * counts.z + held.z + 0.5) / size;
	float2 above = float2(column, layers.y * counts.z + held.z + 0.5) / size;
	float3 low = probe_light.SampleLevel(lightmap_sampler, below, 0.0).rgb;
	float3 high = probe_light.SampleLevel(lightmap_sampler, above, 0.0).rgb;
	return low + (high - low) * up;
}

// what the probes round a point send it along a normal: the three half-spaces
// the normal leans into, weighted by the squares of the normal's parts.
float3 probed_radiance(float3 at, float3 normal) {
	float3 counts = float3(globals.probe_counts.xyz);
	float3 cells = (at - globals.probe_grid.xyz) / globals.probe_grid.w;
	if (any(cells < float3(0.0, 0.0, 0.0)) || any(cells > counts)) {
		if (globals.sky_horizon.w > 0.5) {
			return ambient_radiance(normal);
		}
		return globals.ambient.rgb;
	}
	float3 held = clamp(cells - 0.5, float3(0.0, 0.0, 0.0), counts - 1.0);
	float lower = floor(held.y);
	float2 layers = float2(lower, min(lower + 1.0, counts.y - 1.0));
	float up = held.y - lower;
	float3 squared = normal * normal;
	float3 across = probe_face(held, normal.x < 0.0 ? 1.0 : 0.0, layers, up);
	float3 along = probe_face(held, normal.y < 0.0 ? 3.0 : 2.0, layers, up);
	float3 deep = probe_face(held, normal.z < 0.0 ? 5.0 : 4.0, layers, up);
	return across * squared.x + along * squared.y + deep * squared.z;
}

// how much light one point of a surface sends one way.
float3 lit_at(
	Surface surface,
	float3 world_position,
	float3 towards_eye,
	int slice,
	float lit,
	float4 found,
	float4 baked,
) {
	float3 base_color = surface.color;

	float metallic = clamp(surface.metallic, 0.0, 1.0);
	float roughness = clamp(surface.roughness, MIN_ROUGHNESS, 1.0);

	float3 normal = surface.normal;
	float3 towards_light = normalize(-globals.light.xyz);

	float normal_dot_light = max(dot(normal, towards_light), 0.0);
	float normal_dot_view = max(dot(normal, towards_eye), 0.0001);

	float3 f0 = lerp(float3(0.04, 0.04, 0.04), base_color, float3(metallic, metallic, metallic));
	float3 diffuse_color = base_color * (1.0 - metallic);

	float reaching = shadowing(world_position, normal, 1.0 - normal_dot_light, slice);

	float3 direct = lit_by(
		normal,
		towards_eye,
		towards_light,
		f0,
		diffuse_color,
		roughness,
		normal_dot_view,
	) * reaching
		+ lamps_at(
			world_position,
			normal,
			towards_eye,
			f0,
			diffuse_color,
			roughness,
			normal_dot_view,
		);

	float3 ambient_specular = ambient_brdf(normal_dot_view, f0, roughness);
	float3 indirect_diffuse = ambient_diffuse(diffuse_color, ambient_specular);
	float3 indirect;
	float3 stand_in;

	if (globals.sky_horizon.w > 0.5) {
		float3 reflected = reflect(-towards_eye, normal);

		indirect = ambient_radiance(normal) * indirect_diffuse
			+ reflected_radiance(reflected, roughness) * ambient_specular;
		stand_in = reflected_radiance(reflected, roughness);
	} else {
		indirect = globals.ambient.rgb * (indirect_diffuse + ambient_specular);
		stand_in = globals.ambient.rgb;
	}

	if (baked.a > 0.5) {
		indirect = baked.rgb * indirect_diffuse + stand_in * ambient_specular;
	}
	if (baked.a > 1.5) {
		indirect = probed_radiance(world_position, normal) * indirect_diffuse + stand_in * ambient_specular;
	}

	float open = min(lit, surface.occlusion);

	indirect *= open;

	float3 mixed = (found.rgb - stand_in * (found.a * open)) * ambient_specular;

	return min(direct + indirect + mixed, float3(HDR_CEILING, HDR_CEILING, HDR_CEILING));
}

// what both solid entry points do once the albedo has been sampled.
float3 shaded(
	VertexOutput input,
	float4 sampled,
	float lit,
	float4 found,
	float4 baked,
) {
	Surface surface = surface_at(input, sampled);

	if ((finish.flags.x & UNLIT) != 0u) {
		return fogged(surface.color, input.world_position);
	}

	float3 towards_eye = normalize(globals.eye.xyz - input.world_position);
	float view_depth = dot(input.world_position - globals.eye.xyz, globals.forward.xyz);
	int slice = cascade_of(view_depth);
	float3 color = min(
		lit_at(surface, input.world_position, towards_eye, slice, lit, found, baked)
			+ surface.emission,
		float3(HDR_CEILING, HDR_CEILING, HDR_CEILING),
	);
	if (globals.shadow.w >= 0.5) {
		color *= cascade_color(slice);
	}

	return fogged(color, input.world_position);
}

float3 shade(VertexOutput input, float4 sampled, float lit, float4 found) {
	return shaded(input, sampled, lit, found, float4(0.0, 0.0, 0.0, 0.0));
}

// rust shader.wgsl baked_at: level zero exactly, with the picture's alpha
// replaced by one because the baked-place path has no unlit marker.
float4 baked_at(VertexOutput input) {
	return float4(lightmap.SampleLevel(lightmap_sampler, input.lightmap, 0.0).rgb, 1.0);
}

float3 shade_baked(VertexOutput input, float4 sampled, float lit, float4 found) {
	return shaded(input, sampled, lit, found, baked_at(input));
}

static const float4 PROBED = float4(0.0, 0.0, 0.0, 2.0);

float3 shade_probed(VertexOutput input, float4 sampled, float lit, float4 found) {
	return shaded(input, sampled, lit, found, PROBED);
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);

	return float4(shade(input, sampled, seen(input), found_at(input.clip_position.xy)), 1.0);
}

[shader("fragment")]
float4 fragment_masked(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	float lit = seen(input);
	if (sampled.a * input.paint_alpha < MASK_CUTOFF) {
		discard;
	}

	return float4(shade(input, sampled, lit, found_at(input.clip_position.xy)), 1.0);
}

// the same surface, composited by the hardware rather than cut out. rust's
// `seen` is one here because the blended pass neither has nor wants a
// prepass occlusion texture; the color is its lit rgb and the alpha is the
// albedo's alpha times vertex paint and material opacity.
[shader("fragment")]
float4 fragment_baked(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);

	return float4(shade_baked(input, sampled, seen(input), found_at(input.clip_position.xy)), 1.0);
}

[shader("fragment")]
float4 fragment_masked_baked(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	float lit = seen(input);
	if (sampled.a * input.paint_alpha < MASK_CUTOFF) {
		discard;
	}

	return float4(shade_baked(input, sampled, lit, found_at(input.clip_position.xy)), 1.0);
}

[shader("fragment")]
float4 fragment_probed(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);

	return float4(shade_probed(input, sampled, seen(input), found_at(input.clip_position.xy)), 1.0);
}

[shader("fragment")]
float4 fragment_masked_probed(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	float lit = seen(input);
	if (sampled.a * input.paint_alpha < MASK_CUTOFF) {
		discard;
	}

	return float4(shade_probed(input, sampled, lit, found_at(input.clip_position.xy)), 1.0);
}

[shader("fragment")]
float4 fragment_blended_probed(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	float3 color = shade_probed(input, sampled, 1.0, float4(0.0, 0.0, 0.0, 0.0));
	float alpha = sampled.a * input.paint_alpha * input.tint.a;
	return float4(color, alpha);
}

[shader("fragment")]
float4 fragment_blended(VertexOutput input) : SV_Target {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	float3 color = shade(input, sampled, 1.0, float4(0.0, 0.0, 0.0, 0.0));
	float alpha = sampled.a * input.paint_alpha * input.tint.a;
	return float4(color, alpha);
}

// what the pass before the scene writes for one pixel, into its two targets.
struct Prepared {
	[[vk::location(0)]] float4 surface : SV_Target0;
	[[vk::location(1)]] float4 material : SV_Target1;
};

// a surface as the pass stores it: xyz the world normal, w the roughness the
// lobe is evaluated at; rgb the color it is lit with, a how metal it is.
Prepared prepared(Surface surface) {
	Prepared output;
	output.surface = float4(surface.normal, clamp(surface.roughness, MIN_ROUGHNESS, 1.0));
	output.material = float4(surface.color, clamp(surface.metallic, 0.0, 1.0));
	return output;
}

[shader("fragment")]
Prepared fragment_prepass(VertexOutput input) {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);

	return prepared(surface_at(input, sampled));
}

[shader("fragment")]
Prepared fragment_prepass_masked(VertexOutput input) {
	float4 sampled = albedo.Sample(surface_sampler, input.uv);
	if (sampled.a * input.paint_alpha < MASK_CUTOFF) {
		discard;
	}

	return prepared(surface_at(input, sampled));
}


// the numbers the reflection trace reads, laid out exactly as the tuning
// block of reflection.slang.
struct Mirror {
	float4 view_x;
	float4 view_y;
	float4 view_z;
	float4 lens;
	float4 size;
	float4 rect;
};

[[vk::binding(3, 1)]]
ConstantBuffer<Mirror> mirror;
[[vk::binding(4, 1)]]
Texture2D<float> prepared_depth;
[[vk::binding(5, 1)]]
Texture2D prepared_surfaces;
[[vk::binding(6, 1)]]
Texture2D prepared_material;

static const float MIRROR_CUTOFF = 0.6;
static const float MIRROR_FADE = 0.5;
static const uint MIRROR_STEPS = 64u;
static const uint MIRROR_HALVINGS = 5u;
static const float MIRROR_THICKNESS = 0.05;
static const float MIRROR_REACH = 1000.0;

// which way one texel's reflection leaves, drawn from the surface's own lobe.
float3 lobe_way(float3 normal, float3 towards_eye, float roughness, uint cell) {
	float turn = (float(cell % 3u) + 0.5) / 3.0;
	float band = (float(cell / 3u) + 0.5) / 3.0;
	float a = roughness * roughness;
	float cosine = sqrt((1.0 - band) / (1.0 + (a * a - 1.0) * band));
	float sine = sqrt(max(1.0 - cosine * cosine, 0.0));
	float angle = turn * 6.28318531;

	float3 helper = abs(normal.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
	float3 right = normalize(cross(helper, normal));
	float3 up = cross(normal, right);
	float3 facet = normalize(right * (cos(angle) * sine) + up * (sin(angle) * sine) + normal * cosine);
	float3 way = reflect(-towards_eye, facet);

	if (dot(way, normal) <= 0.0) {
		return reflect(-towards_eye, normal);
	}

	return way;
}

// where a texel is in the three by three tile, counted from the rectangle's corner.
uint tile_at(int2 texel, float4 rect) {
	static const uint order[9] = {0u, 5u, 7u, 6u, 1u, 3u, 4u, 8u, 2u};
	int2 corner = int2(rect.xy) / 2;
	uint2 at = uint2(max(texel - corner, int2(0, 0))) % uint2(3u, 3u);

	return order[at.y * 3u + at.x];
}

uint tile_of(int2 texel) {
	return tile_at(texel, mirror.rect);
}

// how far along the view a stored depth is.
float mirror_distance(float stored) {
	return mirror.lens.w / (stored + mirror.lens.z);
}

// a point of the view, laid out on the picture: in pixels of the target.
float2 on_picture(float2 ndc) {
	return mirror.rect.xy + (ndc * float2(0.5, -0.5) + 0.5) * mirror.rect.zw;
}

// where the surface at a pixel of the target is in the world.
float3 unprojected(int2 pixel, float stored) {
	float2 share = (float2(pixel) + 0.5 - mirror.rect.xy) / mirror.rect.zw;
	float2 ndc = float2(share.x * 2.0 - 1.0, 1.0 - share.y * 2.0);
	float4 point = mul(globals.inverse_view_projection, float4(ndc, stored, 1.0));

	return point.xyz / point.w;
}

// how much of a segment of the picture lies inside the rectangle drawn into.
float inside_share(float2 origin, float2 across) {
	float2 low = mirror.rect.xy + 0.5;
	float2 high = mirror.rect.xy + mirror.rect.zw - 0.5;
	float share = 1.0;

	if (across.x > 0.0) {
		share = min(share, (high.x - origin.x) / across.x);
	} else if (across.x < 0.0) {
		share = min(share, (low.x - origin.x) / across.x);
	}

	if (across.y > 0.0) {
		share = min(share, (high.y - origin.y) / across.y);
	} else if (across.y < 0.0) {
		share = min(share, (low.y - origin.y) / across.y);
	}

	return max(share, 0.0);
}

// whether a point of a ray lies behind something facing it.
bool gone_behind(float3 origin, float3 finish, float share, float3 way) {
	float3 at = lerp(origin, finish, share);
	int2 place = int2(floor(on_picture(at.xy)));
	float stored = prepared_depth.Load(int3(place, 0));

	return stored < 1.0 && at.z > stored && dot(prepared_surfaces.Load(int3(place, 0)).xyz, way) < 0.0;
}

struct Found {
	int2 place;
	bool met;
};

// follows a ray evenly across the picture until it meets something it shows.
Found marched(float3 here, float3 way) {
	Found missed;
	missed.place = int2(0, 0);
	missed.met = false;
	float4 start = mul(globals.view_projection, float4(here, 1.0));
	float4 end = mul(globals.view_projection, float4(here + way * MIRROR_REACH, 1.0));

	if (end.z < 0.0) {
		end = lerp(start, end, start.z / (start.z - end.z) * 0.999);
	}

	float3 origin = start.xyz / start.w;
	float3 finish = end.xyz / end.w;
	float2 start_pixel = on_picture(origin.xy);
	float2 across = on_picture(finish.xy) - start_pixel;
	float whole = length(across);
	float limit = inside_share(start_pixel, across);
	float length_inside = whole * limit;

	if (length_inside < 2.0) {
		return missed;
	}

	float first = 1.5 / whole;
	uint steps = min(MIRROR_STEPS, uint(length_inside));
	float before = first;
	bool was_behind = false;

	for (uint step = 1u; step <= steps; step++) {
		float share = first + (limit - first) * float(step) / float(steps);
		bool behind = gone_behind(origin, finish, share, way);

		if (behind && !was_behind) {
			float low = before;
			float high = share;

			for (uint halving = 0u; halving < MIRROR_HALVINGS; halving++) {
				float middle = (low + high) * 0.5;

				if (gone_behind(origin, finish, middle, way)) {
					high = middle;
				} else {
					low = middle;
				}
			}

			float3 at = lerp(origin, finish, high);
			int2 place = int2(floor(on_picture(at.xy)));
			float stored = prepared_depth.Load(int3(place, 0));
			float4 held = prepared_surfaces.Load(int3(place, 0));
			float how_far = mirror_distance(stored);
			float gap = mirror_distance(at.z) - how_far;

			if (held.w > 0.0 && gap <= MIRROR_THICKNESS * how_far) {
				Found found;
				found.place = place;
				found.met = true;
				return found;
			}
		}

		was_behind = behind;
		before = share;
	}

	return missed;
}

struct SkyOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float2 ndc;
};

[shader("vertex")]
SkyOutput vertex_sky(uint index : SV_VertexID) {
	float x = float(int(index) / 2) * 4.0 - 1.0;
	float y = float(int(index) & 1) * 4.0 - 1.0;

	SkyOutput output;
	output.clip_position = float4(x, y, 1.0, 1.0);
	output.ndc = float2(x, y);

	return output;
}

// what one texel of the picture's reflection finds on the picture: rgb light
// already multiplied by alpha, and alpha how much of the reflection it stands for.
[shader("fragment")]
float4 fragment_reflections(SkyOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	int2 pixel = texel * 2;
	float stored = prepared_depth.Load(int3(pixel, 0));
	float4 held = prepared_surfaces.Load(int3(pixel, 0));
	float roughness = held.w;

	if (stored >= 1.0 || roughness <= 0.0 || roughness >= MIRROR_CUTOFF) {
		return float4(0.0, 0.0, 0.0, 0.0);
	}

	float3 here = unprojected(pixel, stored);
	float3 way = lobe_way(held.xyz, normalize(globals.eye.xyz - here), roughness, tile_of(texel));
	Found found = marched(here, way);

	if (!found.met) {
		return float4(0.0, 0.0, 0.0, 0.0);
	}

	int2 place = found.place;
	float3 there = unprojected(place, prepared_depth.Load(int3(place, 0)));
	float4 hit = prepared_surfaces.Load(int3(place, 0));
	float4 made = prepared_material.Load(int3(place, 0));
	Surface surface;
	surface.color = made.rgb;
	surface.metallic = made.a;
	surface.roughness = hit.w;
	surface.normal = hit.xyz;
	surface.occlusion = 1.0;
	surface.emission = float3(0.0, 0.0, 0.0);
	int slice = cascade_of(dot(there - globals.eye.xyz, globals.forward.xyz));
	uint2 occlusion_dimensions;
	occlusion.GetDimensions(occlusion_dimensions.x, occlusion_dimensions.y);
	int2 last = int2(occlusion_dimensions) - int2(1, 1);
	float lit = occlusion.Load(int3(min(place / 2, last), 0)).r;
	float4 unbaked = float4(0.0, 0.0, 0.0, 0.0);
	float3 light = lit_at(surface, there, normalize(here - there), slice, lit, float4(0.0, 0.0, 0.0, 0.0), unbaked);
	float fade = 1.0 - smoothstep(MIRROR_FADE, MIRROR_CUTOFF, roughness);

	return float4(light * fade, fade) * mirror.size.w;
}

// volumetric haze, transliterated from rust/engine/shader.wgsl's air section.
struct Air {
	float4 medium;
	float4 size;
	float4 rect;
};

[[vk::binding(7, 1)]]
ConstantBuffer<Air> air;
[[vk::binding(8, 1)]]
Texture2D<float> air_depth;
[[vk::binding(9, 1)]]
Texture2D air_found;

static const uint AIR_STEPS = 16u;
static const uint AIR_LAMPS = 4u;
static const uint AIR_SUN_STEPS = 16u;
static const float AIR_ASYMMETRY = 0.2;
static const float AIR_NEAREST = 0.01;
static const float AIR_PLANE = 0.05;

struct AirRay {
	float3 origin;
	float3 way;
	float far;
};

float air_distance(float stored) {
	return air.medium.w / (stored + air.medium.z);
}

AirRay air_ray(int2 pixel) {
	float stored = air_depth.Load(int3(pixel, 0));
	float2 share = (float2(pixel) + 0.5 - air.rect.xy) / air.rect.zw;
	float2 ndc = float2(share.x * 2.0 - 1.0, 1.0 - share.y * 2.0);
	float4 point = mul(globals.inverse_view_projection, float4(ndc, stored, 1.0));
	float3 seen = point.xyz / point.w - globals.eye.xyz;
	float distance = length(seen);
	AirRay ray;
	ray.origin = globals.eye.xyz;
	ray.way = seen / max(distance, 1.0e-6);
	ray.far = min(distance, air.medium.y);
	return ray;
}

float2 air_span(Lamp lamp, AirRay ray) {
	float3 offset = ray.origin - lamp.position_range.xyz;
	float b = dot(ray.way, offset);
	float c = dot(offset, offset) - lamp.position_range.w * lamp.position_range.w;
	float discriminant = b * b - c;
	if (discriminant <= 0.0) {
		return float2(0.0, 0.0);
	}
	float root = sqrt(discriminant);
	float near = max(-b - root, 0.0);
	float far = min(-b + root, ray.far);
	if (far <= near) {
		return float2(0.0, 0.0);
	}
	if (lamp.color.w == 0.0) {
		return float2(near, far);
	}
	return air_cone(lamp, ray, float2(near, far));
}

float2 air_cone(Lamp lamp, AirRay ray, float2 span) {
	float3 axis = lamp.direction.xyz;
	float edge = -lamp.direction.w / lamp.color.w;
	float edge_square = edge * edge;
	float3 offset = ray.origin - lamp.position_range.xyz;
	float way_along = dot(ray.way, axis);
	float offset_along = dot(offset, axis);
	float qa = way_along * way_along - edge_square;
	float qb = 2.0 * (way_along * offset_along - dot(ray.way, offset) * edge_square);
	float qc = offset_along * offset_along - dot(offset, offset) * edge_square;
	float discriminant = qb * qb - 4.0 * qa * qc;
	float cuts[4] = {span.x, span.x, span.y, span.y};
	if (discriminant > 0.0 && abs(qa) > 1.0e-8) {
		float root = sqrt(discriminant);
		float one = (-qb - root) / (2.0 * qa);
		float other = (-qb + root) / (2.0 * qa);
		cuts[1] = clamp(min(one, other), span.x, span.y);
		cuts[2] = clamp(max(one, other), span.x, span.y);
	}
	for (uint piece = 0u; piece < 3u; piece++) {
		float start = cuts[piece];
		float end = cuts[piece + 1u];
		if (end <= start) {
			continue;
		}
		float3 middle = offset + ray.way * ((start + end) * 0.5);
		if (dot(middle, axis) > edge * length(middle)) {
			return float2(start, end);
		}
	}
	return float2(0.0, 0.0);
}

float scattered(float cosine) {
	float g = AIR_ASYMMETRY;
	float denominator = 1.0 + g * g - 2.0 * g * cosine;
	return (1.0 - g * g) / (4.0 * 3.14159265 * denominator * sqrt(denominator));
}

float tapped(Tile tile, float2 at, float depth) {
	float2 uv = clamp(tile.place.xy + at * tile.place.z, tile.bounds.xy, tile.bounds.zw);
	return shadow_maps.SampleCmpLevelZero(shadow_sampler, float3(uv, tile.place.w), depth);
}

float air_lamp_shadowing(Lamp lamp, float3 at) {
	uint count = uint(max(lamp.shadow.y, 0.0));
	if (globals.shadow.z < 0.5 || count == 0u) {
		return 1.0;
	}
	float3 towards = lamp.position_range.xyz - at;
	float reach = length(towards);
	float push = lamp.shadow.z * reach * 2.0;
	Landing landed = lamp_landing(lamp, at + towards * (push / max(reach, 1.0e-6)));
	if (!landed.inside) {
		return 1.0;
	}
	return tapped(globals.lamp_tiles[landed.tile], landed.uv, landed.depth);
}

float3 air_lamp(Lamp lamp, AirRay ray, float2 span, float offset) {
	float3 to_lamp = lamp.position_range.xyz - ray.origin;
	float closest = dot(to_lamp, ray.way);
	float apart = max(length(to_lamp - ray.way * closest), AIR_NEAREST);
	float first = atan((span.x - closest) / apart);
	float last = atan((span.y - closest) / apart);
	float range_square = lamp.position_range.w * lamp.position_range.w;
	float total = 0.0;
	for (uint step = 0u; step < AIR_STEPS; step++) {
		float angle = lerp(first, last, (float(step) + offset) / float(AIR_STEPS));
		float along = closest + apart * tan(angle);
		float3 at = ray.origin + ray.way * along;
		float3 leaving = at - lamp.position_range.xyz;
		float distance_square = dot(leaving, leaving);
		float3 leaving_way = leaving * rsqrt(max(distance_square, 1.0e-8));
		float cone = clamp(dot(lamp.direction.xyz, leaving_way) * lamp.color.w + lamp.direction.w, 0.0, 1.0);
		float spread = apart * apart + (along - closest) * (along - closest);
		total += lamp_falloff(distance_square, range_square) * cone * cone *
			scattered(dot(leaving_way, -ray.way)) * exp(-air.medium.x * along) *
			air_lamp_shadowing(lamp, at) * spread;
	}
	return lamp.color.rgb * (total * air.medium.x * (last - first) / (float(AIR_STEPS) * apart) * 3.14159265);
}

float air_sun_shadowing(float3 at) {
	int slice = cascade_of(dot(at - globals.eye.xyz, globals.forward.xyz));
	if (globals.shadow.z < 0.5 || slice >= 4) {
		return 1.0;
	}
	Landing landed = cascade_landing(at, slice);
	if (!landed.inside) {
		return 1.0;
	}
	return tapped(globals.cascade_tiles[landed.tile], landed.uv, landed.depth);
}

float3 air_sun(AirRay ray, float offset) {
	float3 travel = normalize(globals.light.xyz);
	float total = 0.0;
	for (uint step = 0u; step < AIR_SUN_STEPS; step++) {
		float along = ray.far * ((float(step) + offset) / float(AIR_SUN_STEPS));
		total += air_sun_shadowing(ray.origin + ray.way * along) * exp(-air.medium.x * along);
	}
	return float3(scattered(dot(travel, -ray.way)) * air.medium.x * ray.far * total / float(AIR_SUN_STEPS) * 3.14159265);
}

[shader("fragment")]
float4 fragment_haze(SkyOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	AirRay ray = air_ray(texel * 2);
	float offset = (float(tile_at(texel, air.rect)) + 0.5) / 9.0;
	uint count = min(globals.counts.x, MAX_LAMPS);
	float3 light = float3(0.0, 0.0, 0.0);
	uint followed = 0u;
	for (uint index = 0u; index < count; index++) {
		if (followed >= AIR_LAMPS) {
			break;
		}
		Lamp lamp = globals.lamps[index];
		float2 span = air_span(lamp, ray);
		if (span.y <= span.x) {
			continue;
		}
		followed += 1u;
		light += air_lamp(lamp, ray, span, offset);
	}
	light += air_sun(ray, offset);
	return float4(light, 1.0);
}

float3 air_ambient() {
	if (globals.sky_horizon.w > 0.5) {
		return float3(0.0, 0.0, 0.0);
	}
	return globals.ambient.rgb;
}

float3 air_blown_up(int2 pixel) {
	int2 first = int2(air.rect.xy) / 2;
	int2 last = (int2(air.rect.xy + air.rect.zw) + 1) / 2 - 1;
	int2 base = pixel / 2;
	float2 t = float2(pixel - base * 2) * 0.5;
	float along = air_distance(air_depth.Load(int3(pixel, 0)));
	int2 places[4] = {
		clamp(base, first, last),
		clamp(base + int2(1, 0), first, last),
		clamp(base + int2(0, 1), first, last),
		clamp(base + int2(1, 1), first, last),
	};
	float3 texels[4];
	bool own[4];
	uint nearest = 0u;
	float closest = 3.4e38;
	for (uint index = 0u; index < 4u; index++) {
		float gap = abs(air_distance(air_depth.Load(int3(places[index] * 2, 0))) - along);
		texels[index] = air_found.Load(int3(places[index], 0)).rgb;
		own[index] = gap <= AIR_PLANE * along;
		if (gap < closest) {
			closest = gap;
			nearest = index;
		}
	}
	for (uint index = 0u; index < 4u; index++) {
		if (!own[index]) {
			texels[index] = texels[nearest];
		}
	}
	float3 upper = texels[0] + (texels[1] - texels[0]) * t.x;
	float3 lower = texels[2] + (texels[3] - texels[2]) * t.x;
	return upper + (lower - upper) * t.y;
}

[shader("fragment")]
float4 fragment_haze_apply(SkyOutput input) : SV_Target {
	int2 pixel = int2(input.clip_position.xy);
	AirRay ray = air_ray(pixel);
	float kept = exp(-air.medium.x * ray.far);
	return float4(air_blown_up(pixel) + air_ambient() * (1.0 - kept), 1.0 - kept);
}
