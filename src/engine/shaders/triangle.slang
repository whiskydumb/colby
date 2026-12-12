// the first end-to-end shader of the native vulkan backend.
//
// positions and colors arrive in the vertex buffer created by renderer.cpp;
// slangc embeds both marked entry points in triangle.spv.

struct VertexInput {
	float3 position : POSITION;
	float3 color : COLOR0;
};

struct VertexOutput {
	float4 position : SV_Position;
	float3 color : COLOR0;
};

[shader("vertex")]
VertexOutput vertex_main(VertexInput input) {
	VertexOutput output;
	output.position = float4(input.position, 1.0);
	output.color = input.color;
	return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
	return float4(input.color, 1.0);
}
