// the particle renderer's whole shader: a camera-facing square, in a color,
// with a picture on it. transliterated from rust/engine/sparks.wgsl.

struct SparkGlobals {
	column_major float4x4 view_projection;
};

[[vk::binding(0, 0)]]
ConstantBuffer<SparkGlobals> globals;

[[vk::binding(0, 1)]]
Texture2D picture;
[[vk::binding(1, 1)]]
SamplerState picture_sampler;

struct SparkVertexInput {
	[[vk::location(0)]] float3 position;
	[[vk::location(1)]] float size;
	[[vk::location(2)]] float4 color;
};

struct SparkVertexOutput {
	float4 clip_position : SV_Position;
	[[vk::location(0)]] float2 uv;
	[[vk::location(1)]] float4 color;
};

[shader("vertex")]
SparkVertexOutput vertex_main(SparkVertexInput instance, uint corner : SV_VertexID) {
	// a triangle strip of four: bottom left, bottom right, top left, top right.
	float2 offset = float2(
		(corner & 1u) == 1u ? 1.0 : -1.0,
		(corner & 2u) == 2u ? 1.0 : -1.0,
	);

	// the camera's own right and up, read out of the view-projection matrix
	// exactly as the wgsl reads row zero and row one of it.
	float4x4 matrix = globals.view_projection;
	float3 right = normalize(float3(matrix[0].x, matrix[0].y, matrix[0].z));
	float3 up = normalize(float3(matrix[1].x, matrix[1].y, matrix[1].z));

	float3 world = instance.position +
		(right * offset.x + up * offset.y) * instance.size * 0.5;

	SparkVertexOutput output;
	output.clip_position = mul(matrix, float4(world, 1.0));
	output.uv = offset * 0.5 + 0.5;
	output.color = instance.color;
	return output;
}

[shader("fragment")]
float4 fragment_main(SparkVertexOutput fragment) : SV_Target0 {
	float4 sampled = picture.Sample(picture_sampler, fragment.uv);
	return sampled * fragment.color;
}
