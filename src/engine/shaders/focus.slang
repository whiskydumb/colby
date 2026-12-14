// depth of field, transliterated from rust/engine/focus.wgsl.

struct Tuning {
	float4 lens;
	float4 range;
	float4 texel;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;
[[vk::binding(0, 1)]]
Texture2D source;
[[vk::binding(1, 1)]]
SamplerState source_sampler;
[[vk::binding(0, 2)]]
Texture2D<float> depth;

static const int SCALE = 2;
static const int TAPS = 32;

struct ScreenOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float2 uv;
};

[shader("vertex")]
ScreenOutput vertex_screen(uint index : SV_VertexID) {
	float x = float(int(index) / 2) * 4.0 - 1.0;
	float y = float(int(index) & 1) * 4.0 - 1.0;
	ScreenOutput output;
	output.clip_position = float4(x, y, 0.0, 1.0);
	output.uv = float2(x * 0.5 + 0.5, 0.5 - y * 0.5);
	return output;
}

float distance_of(float stored) {
	return tuning.range.y / (stored + tuning.range.x);
}

float confusion(float stored) {
	float range = max(tuning.lens.y, 1.0e-6);
	float away = abs(distance_of(stored) - tuning.lens.x) / range;
	return tuning.lens.z * clamp(away, 0.0, 1.0);
}

float3 along(float2 uv, float coc, float2 step) {
	float radius = coc * 0.5;
	int support = min(int(ceil(radius)), TAPS);
	float sigma = max(radius * 0.5, 1.0e-6);
	float falloff = -1.0 / (2.0 * sigma * sigma);
	float3 total = source.SampleLevel(source_sampler, uv, 0.0).rgb;
	float weights = 1.0;

	for (int tap = 1; tap <= support; tap += 1) {
		float2 away = step * float(tap);
		float weight = exp(falloff * float(tap) * float(tap));
		total += (source.SampleLevel(source_sampler, uv + away, 0.0).rgb +
				  source.SampleLevel(source_sampler, uv - away, 0.0).rgb) * weight;
		weights += weight * 2.0;
	}

	return total / weights;
}

[shader("fragment")]
float4 fragment_across(ScreenOutput input) : SV_Target {
	int2 at = int2(input.clip_position.xy) * SCALE + SCALE / 2;
	float coc = confusion(depth.Load(int3(at, 0)));
	return float4(along(input.uv, coc, float2(tuning.texel.x, 0.0)), coc);
}

[shader("fragment")]
float4 fragment_down(ScreenOutput input) : SV_Target {
	float coc = source.SampleLevel(source_sampler, input.uv, 0.0).a;
	return float4(along(input.uv, coc, float2(0.0, tuning.texel.y)), coc);
}

[shader("fragment")]
float4 fragment_over(ScreenOutput input) : SV_Target {
	float coc = confusion(depth.Load(int3(int2(input.clip_position.xy), 0)));
	float3 color = source.SampleLevel(source_sampler, input.uv, 0.0).rgb;
	return float4(color, clamp(coc, 0.0, 1.0));
}
