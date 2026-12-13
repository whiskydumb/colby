// the depth pass, once per cascade: geometry in, distance from the light out.
// transliterated from rust/engine/shadow.wgsl. this slice ports the static
// geometry entries; the skinned entries remain part of the skinning slice.

struct Cascade {
	column_major float4x4 light_view_projection;
};

[[vk::binding(0, 0)]]
ConstantBuffer<Cascade> cascade;

struct VertexInput {
	[[vk::location(0)]] float3 position;
	[[vk::location(2)]] float2 uv;
	[[vk::location(4)]] float4 model_0;
	[[vk::location(5)]] float4 model_1;
	[[vk::location(6)]] float4 model_2;
	[[vk::location(7)]] float4 model_3;
	[[vk::location(9)]] float4 surface;
	[[vk::location(11)]] uint4 skin;
	[[vk::location(14)]] float4 paint;
};

[[vk::binding(0, 2)]]
Texture2D albedo;
[[vk::binding(1, 2)]]
SamplerState surface_sampler;

struct Finish {
	float4 glow;
	float4 turn;
	float4 shift;
	uint4 flags;
};

[[vk::binding(10, 2)]]
ConstantBuffer<Finish> finish;

static const float MASK_CUTOFF = 0.5;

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

[shader("vertex")]
float4 vertex_main(VertexInput vertex) : SV_Position {
	return mul(cascade.light_view_projection, mul(model_of(vertex), float4(vertex.position, 1.0)));
}

struct MaskedOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float2 uv;
	[[vk::location(1)]] float paint_alpha;
};

[shader("vertex")]
MaskedOutput vertex_masked(VertexInput vertex) {
	MaskedOutput output;
	output.clip_position = mul(cascade.light_view_projection, mul(model_of(vertex), float4(vertex.position, 1.0)));
	output.uv = finish.shift.xy + turned(vertex.uv * vertex.surface.zw, finish.turn);
	output.paint_alpha = vertex.paint.a;
	return output;
}

[shader("fragment")]
void fragment_masked(MaskedOutput input) {
	float alpha = albedo.SampleLevel(surface_sampler, input.uv, 0.0).a;
	if (alpha * input.paint_alpha < MASK_CUTOFF) {
		discard;
	}
}
