// the debug-line renderer's whole shader: clip from the shared view-projection,
// color straight through, unlit. transliterated from rust/engine/lines.wgsl.

struct LineGlobals {
	column_major float4x4 view_projection;
};

[[vk::binding(0, 0)]]
ConstantBuffer<LineGlobals> globals;

struct LineVertexInput {
	[[vk::location(0)]] float3 position;
	[[vk::location(1)]] float3 color;
};

struct LineVertexOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float3 color;
};

[shader("vertex")]
LineVertexOutput vertex_main(LineVertexInput input) {
	LineVertexOutput output;
	output.clip_position = mul(globals.view_projection, float4(input.position, 1.0));
	output.color = input.color;
	return output;
}

[shader("fragment")]
float4 fragment_main(LineVertexOutput fragment) : SV_Target0 {
	return float4(fragment.color, 1.0);
}
