// the step-four lambert control shader. matrices are explicit column-major so
// slang cannot reinterpret glm's bytes as a transposed row-major matrix.

struct VertexInput {
	float3 position : POSITION;
	float3 normal : NORMAL;
};

struct VertexOutput {
	float4 position : SV_Position;
	float3 normal : NORMAL;
};

struct EntityUniforms {
	column_major float4x4 view_projection;
	column_major float4x4 model;
	column_major float4x4 normal_matrix;
	float4 base_color;
	float4 light_direction;
	float4 ambient;
};

[[vk::binding(0, 0)]]
ConstantBuffer<EntityUniforms> uniforms;

[shader("vertex")]
VertexOutput vertex_main(VertexInput input) {
	VertexOutput output;
	float4 world_position = mul(uniforms.model, float4(input.position, 1.0));
	output.position = mul(uniforms.view_projection, world_position);
	output.normal = mul(uniforms.normal_matrix, float4(input.normal, 0.0)).xyz;
	return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
	float3 normal = normalize(input.normal);
	float diffuse = max(dot(normal, -uniforms.light_direction.xyz), 0.0);
	float3 color = uniforms.base_color.xyz * (uniforms.ambient.x + diffuse);
	return float4(color, 1.0);
}
