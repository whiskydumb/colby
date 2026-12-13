// the step-7a post chain: a transliteration of rust/engine/post.wgsl - the
// luminance meter's jittered first pass, the exact reductions of the ladder,
// the eye's adaptation, and the composite that exposes and squeezes the
// picture onto the screen. the bloom chain's passes are transliterated too;
// they do not run in this slice because the world's bloom is nought, but they
// are part of the chain the day it is not.
//
// the wgsl-to-slang notes of scene.slang apply here as well.

struct Tuning {
	float4 curve;
	float4 meter;
	float4 bloom;
	float4 depth;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;

[[vk::binding(0, 1)]]
Texture2D source_tex;
[[vk::binding(1, 1)]]
SamplerState source_sampler;

// the eye as it was at the end of the last frame, one texel of log luminance.
[[vk::binding(0, 2)]]
Texture2D eye;

// the widest rung of the bloom chain, or the target standing in for it.
[[vk::binding(0, 3)]]
Texture2D bloom;
[[vk::binding(1, 3)]]
SamplerState bloom_sampler;

struct ScreenOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float2 uv;
};

// one triangle covering the screen, out of nothing but the vertex index.
[shader("vertex")]
ScreenOutput vertex_screen(uint index : SV_VertexID) {
	float x = float(int(index) / 2) * 4.0 - 1.0;
	float y = float(int(index) & 1) * 4.0 - 1.0;

	ScreenOutput output;
	output.clip_position = float4(x, y, 0.0, 1.0);
	output.uv = float2(x * 0.5 + 0.5, 0.5 - y * 0.5);

	return output;
}

float luminance(float3 color) {
	return dot(color, float3(0.2126, 0.7152, 0.0722));
}

static const float DARKEST = 1.0e-4;
static const int TAP_ROWS = 4;
static const int METER_TAPS = 2;

// where one tap sits, as a share of what an output texel covers.
float2 tap(int2 at) {
	return (float2(at) - 1.5) * 0.25;
}

// what one output texel covers, in the input's texture coordinates.
float2 footprint(float2 uv) {
	return float2(ddx(uv).x, ddy(uv).y);
}

uint2 source_size() {
	uint2 size;
	source_tex.GetDimensions(size.x, size.y);
	return size;
}

// the mean of the block one output texel stands for.
float reduced(float2 uv) {
	float2 step = footprint(uv);
	float total = 0.0;

	for (int y = 0; y < TAP_ROWS; y += 1) {
		for (int x = 0; x < TAP_ROWS; x += 1) {
			float2 at = uv + tap(int2(x, y)) * step;

			total += source_tex.Sample(source_sampler, at).r;
		}
	}

	return total / float(TAP_ROWS * TAP_ROWS);
}

// where inside its own cell one tap lands, from nought to one on each axis.
float2 scatter(float2 uv, int2 cell) {
	float2 seed = uv * 4096.0 + float2(cell) * 17.0;

	return frac(
		sin(float2(
			dot(seed, float2(12.9898, 78.233)),
			dot(seed, float2(39.3468, 11.135)),
		)) * 43758.5453
	);
}

// the picture reduced to a small square of log luminance: four jittered taps,
// each snapped to a texel of the source.
[shader("fragment")]
float4 fragment_luminance(ScreenOutput input) : SV_Target {
	float2 step = footprint(input.uv);
	float side = float(METER_TAPS);
	float2 size = float2(source_size());
	float total = 0.0;

	for (int y = 0; y < METER_TAPS; y += 1) {
		for (int x = 0; x < METER_TAPS; x += 1) {
			int2 cell = int2(x, y);
			float2 place = (float2(cell) + scatter(input.uv, cell)) / side - 0.5;
			float2 at = (floor((input.uv + place * step) * size) + 0.5) / size;
			float bright = luminance(source_tex.Sample(source_sampler, at).rgb);

			total += log2(max(bright, DARKEST));
		}
	}

	return float4(total / float(METER_TAPS * METER_TAPS), 0.0, 0.0, 1.0);
}

// the same picture at an eighth of the width and an eighth of the height.
[shader("fragment")]
float4 fragment_reduce(ScreenOutput input) : SV_Target {
	return float4(reduced(input.uv), 0.0, 0.0, 1.0);
}

// where the eye has got to, one texel - and the ladder's last reduction in the
// same pass.
[shader("fragment")]
float4 fragment_adapt(ScreenOutput input) : SV_Target {
	float measured = reduced(input.uv);
	float before = eye.Load(int3(0, 0, 0)).r;

	return float4(lerp(before, measured, tuning.meter.w), 0.0, 0.0, 1.0);
}

// what is bright enough to bloom, with a soft edge under the threshold.
[shader("fragment")]
float4 fragment_threshold(ScreenOutput input) : SV_Target {
	float3 color = source_tex.Sample(source_sampler, input.uv).rgb;
	float bright = max(color.r, max(color.g, color.b));
	float threshold = tuning.bloom.y;
	float knee = max(tuning.bloom.z, 0.0001);

	float soft = clamp(bright - threshold + knee, 0.0, 2.0 * knee);
	float eased = soft * soft / (4.0 * knee);
	float taken = max(eased, bright - threshold) / max(bright, 0.0001);

	return float4(color * taken, 1.0);
}

// the same picture at half the width and half the height, in thirteen taps.
[shader("fragment")]
float4 fragment_down(ScreenOutput input) : SV_Target {
	float2 t = 1.0 / float2(source_size());
	float2 uv = input.uv;

	float3 a = source_tex.Sample(source_sampler, uv + float2(-2.0, -2.0) * t).rgb;
	float3 b = source_tex.Sample(source_sampler, uv + float2(0.0, -2.0) * t).rgb;
	float3 c = source_tex.Sample(source_sampler, uv + float2(2.0, -2.0) * t).rgb;
	float3 d = source_tex.Sample(source_sampler, uv + float2(-2.0, 0.0) * t).rgb;
	float3 e = source_tex.Sample(source_sampler, uv).rgb;
	float3 f = source_tex.Sample(source_sampler, uv + float2(2.0, 0.0) * t).rgb;
	float3 g = source_tex.Sample(source_sampler, uv + float2(-2.0, 2.0) * t).rgb;
	float3 h = source_tex.Sample(source_sampler, uv + float2(0.0, 2.0) * t).rgb;
	float3 i = source_tex.Sample(source_sampler, uv + float2(2.0, 2.0) * t).rgb;

	float3 j = source_tex.Sample(source_sampler, uv + float2(-1.0, -1.0) * t).rgb;
	float3 k = source_tex.Sample(source_sampler, uv + float2(1.0, -1.0) * t).rgb;
	float3 l = source_tex.Sample(source_sampler, uv + float2(-1.0, 1.0) * t).rgb;
	float3 m = source_tex.Sample(source_sampler, uv + float2(1.0, 1.0) * t).rgb;

	float3 total = (j + k + l + m) * 0.5;
	total += (a + b + d + e) * 0.125;
	total += (b + c + e + f) * 0.125;
	total += (d + e + g + h) * 0.125;
	total += (e + f + h + i) * 0.125;

	return float4(total * 0.25, 1.0);
}

// one rung of the chain spread back over the wider one under it; the pass it
// runs in blends by adding.
[shader("fragment")]
float4 fragment_up(ScreenOutput input) : SV_Target {
	float2 t = 1.0 / float2(source_size());
	float2 uv = input.uv;

	float3 total = source_tex.Sample(source_sampler, uv).rgb * 4.0;

	total += source_tex.Sample(source_sampler, uv + float2(0.0, -1.0) * t).rgb * 2.0;
	total += source_tex.Sample(source_sampler, uv + float2(-1.0, 0.0) * t).rgb * 2.0;
	total += source_tex.Sample(source_sampler, uv + float2(1.0, 0.0) * t).rgb * 2.0;
	total += source_tex.Sample(source_sampler, uv + float2(0.0, 1.0) * t).rgb * 2.0;

	total += source_tex.Sample(source_sampler, uv + float2(-1.0, -1.0) * t).rgb;
	total += source_tex.Sample(source_sampler, uv + float2(1.0, -1.0) * t).rgb;
	total += source_tex.Sample(source_sampler, uv + float2(-1.0, 1.0) * t).rgb;
	total += source_tex.Sample(source_sampler, uv + float2(1.0, 1.0) * t).rgb;

	return float4(total / 16.0, 1.0);
}

// c / (1 + c), scaled so that the white point reaches one.
float3 reinhard(float3 color, float white) {
	float w = max(white, 0.0001);

	return color * (1.0 + color / (w * w)) / (1.0 + color);
}

// the fitted ACES curve, Narkowicz's approximation.
float3 aces(float3 color) {
	float a = 2.51;
	float b = 0.03;
	float c = 2.43;
	float d = 0.59;
	float e = 0.14;

	return clamp((color * (a * color + b)) / (color * (c * color + d) + e), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0));
}

// the picture, exposed and squeezed, into whatever the screen's format is.
[shader("fragment")]
float4 fragment_composite(ScreenOutput input) : SV_Target {
	float3 color = source_tex.Sample(source_sampler, input.uv).rgb;

	if (tuning.bloom.x > 0.0) {
		color += bloom.Sample(bloom_sampler, input.uv).rgb * tuning.bloom.x;
	}

	float exposure = tuning.curve.z;

	if (tuning.curve.w > 0.5) {
		float average = exp2(eye.Load(int3(0, 0, 0)).r);

		exposure = clamp(tuning.meter.x / max(average, DARKEST), tuning.meter.y, tuning.meter.z);
	}

	float3 exposed = color * exposure;
	int curve = int(tuning.curve.x);

	if (curve == 2) {
		return float4(aces(exposed), 1.0);
	}

	if (curve == 1) {
		return float4(clamp(reinhard(exposed, tuning.curve.y), float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), 1.0);
	}

	return float4(clamp(exposed, float3(0.0, 0.0, 0.0), float3(1.0, 1.0, 1.0)), 1.0);
}
