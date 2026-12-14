// the haze average, transliterated from rust/engine/haze.wgsl.

struct Tuning {
	float4 medium;
	float4 size;
	float4 rect;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Tuning> tuning;
[[vk::binding(0, 1)]]
Texture2D<float> depth;
[[vk::binding(0, 2)]]
Texture2D source;

static const float PLANE = 0.05;
static const float CLOSE = 0.25;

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

float distance_of(float stored) {
	return tuning.medium.w / (stored + tuning.medium.z);
}

float brightness(float3 light) {
	return dot(light, float3(0.2126, 0.7152, 0.0722));
}

int2 first_texel() {
	return int2(tuning.rect.xy) / 2;
}

int2 last_texel() {
	return (int2(tuning.rect.xy + tuning.rect.zw) + 1) / 2 - 1;
}

[shader("fragment")]
float4 fragment_average(ScreenOutput input) : SV_Target {
	int2 texel = int2(input.clip_position.xy);
	float3 own = source.Load(int3(texel, 0)).rgb;
	float along = distance_of(depth.Load(int3(texel * 2, 0)));
	float bright = brightness(own);
	int2 first = first_texel();
	int2 last = last_texel();
	float3 total = own;
	float weight = 1.0;

	for (int down = -1; down <= 1; down++) {
		for (int across = -1; across <= 1; across++) {
			int2 at = texel + int2(across, down);
			if ((across == 0 && down == 0) || any(at < first) || any(at > last)) {
				continue;
			}
			float other = distance_of(depth.Load(int3(at * 2, 0)));
			float3 light = source.Load(int3(at, 0)).rgb;
			float theirs = brightness(light);
			bool near = abs(other - along) <= PLANE * along;
			bool alike = abs(theirs - bright) <= CLOSE * max(theirs, bright);
			if (near && alike) {
				total += light;
				weight += 1.0;
			}
		}
	}

	return float4(total / weight, 1.0);
}
