//! The step-four golden scene: the smallest end-to-end mesh render that can
//! certify the C++ port without waiting for the real PBR pipeline.
//!
//! This is deliberately not `Capture`. The production scene renderer is a
//! shadowed, post-processed pipeline whose numerical life belongs to step seven;
//! what step four needs is geometry, transforms, winding, depth and a lambert
//! term simple enough to quote in one line. The harness lives inside the Rust
//! tree because only that tree can still produce the golden, and it is committed
//! because regenerating the fixture has to remain a one-command job until the
//! purge.

use std::{error::Error, fs, path::PathBuf};

use colby_core::{
	abi::{Camera, MeshData, Transform, mesh},
	glam::{Mat3, Mat4, Vec3},
};
use colby_engine::Image;
use wgpu::{
	Backends, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
	BindGroupLayoutEntry, BindingType, BlendState, Buffer, BufferBindingType, BufferDescriptor,
	BufferUsages, Color, ColorTargetState, ColorWrites, CompareFunction, DepthBiasState,
	DepthStencilState, Device, DeviceDescriptor, ExperimentalFeatures, Extent3d, Face,
	FragmentState, FrontFace, Instance, InstanceDescriptor, Limits, LoadOp, MapMode, MemoryHints,
	MultisampleState, Operations, PipelineCompilationOptions, PipelineLayoutDescriptor, PollType,
	PolygonMode, PowerPreference, PrimitiveState, PrimitiveTopology, Queue,
	RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
	RenderPipeline, RenderPipelineDescriptor, RequestAdapterOptions, ShaderModuleDescriptor,
	ShaderSource, ShaderStages, StencilState, StoreOp, TexelCopyBufferInfo,
	TexelCopyBufferLayout, Texture, TextureDescriptor, TextureDimension, TextureFormat,
	TextureUsages, TextureViewDescriptor, Trace, VertexAttribute, VertexBufferLayout,
	VertexFormat, VertexState, VertexStepMode,
};

/// The fixture size fixed by the port plan.
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;

/// Copying a texture to a buffer wants rows aligned to this many bytes.
const ROW_ALIGNMENT: u32 = 256;

/// The scene's clear color, linear and written into a plain unorm target.
const CLEAR: Vec3 = Vec3::new(0.04, 0.05, 0.07);

/// The direction light travels in, before normalization.
const LIGHT: Vec3 = Vec3::new(-0.5, -1.0, -0.35);

/// The ambient term the lambert shader adds everywhere.
const AMBIENT: f32 = 0.22;

/// A square pyramid as OBJ: a base quad and four sides, no normals, wound
/// counter-clockwise seen from outside. This is the same source as the engine's
/// own mesh-file test, copied because the golden has to keep meaning the same
/// thing even if that test changes.
const PYRAMID_OBJ: &str = "\
v -1.0 -0.5 -1.0
v  1.0 -0.5 -1.0
v  1.0 -0.5  1.0
v -1.0 -0.5  1.0
v  0.0  1.0  0.0
f 1 2 3 4
f 2 1 5
f 3 2 5
f 4 3 5
f 1 4 5
";

/// The trivial shader whose arithmetic is the entire shading contract.
const WGSL: &str = "
struct EntityUniforms {
	view_projection: mat4x4<f32>,
	model: mat4x4<f32>,
	normal_matrix: mat4x4<f32>,
	base_color: vec4<f32>,
	light_direction: vec4<f32>,
	ambient: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: EntityUniforms;

struct VertexOutput {
	@builtin(position) position: vec4<f32>,
	@location(0) normal: vec3<f32>,
};

@vertex
fn vertex_main(
	@location(0) position: vec3<f32>,
	@location(1) normal: vec3<f32>,
) -> VertexOutput {
	var out: VertexOutput;
	let world_position = uniforms.model * vec4<f32>(position, 1.0);
	out.position = uniforms.view_projection * world_position;
	out.normal = (uniforms.normal_matrix * vec4<f32>(normal, 0.0)).xyz;
	return out;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
	let n = normalize(input.normal);
	let diffuse = max(dot(n, -uniforms.light_direction.xyz), 0.0);
	let color = uniforms.base_color.xyz * (uniforms.ambient.x + diffuse);
	return vec4<f32>(color, 1.0);
}
";

/// One drawable thing in the fixed control scene.
struct Entity {
	/// A name for the numeric goldens, stable across runs and languages.
	name: &'static str,

	/// The geometry to draw.
	mesh: MeshData,

	/// Where the mesh stands in the world.
	transform: Transform,

	/// The entity's linear base color.
	color: Vec3,
}

/// A mesh after its upload, together with the count its draw needs.
struct GpuMesh {
	vertices: Buffer,
	indices: Buffer,
	index_count: u32,
}

/// The device and queue the harness draws with, and which backend answered.
struct DevicePair {
	device: Device,
	queue: Queue,
	backend: wgpu::Backend,
}

/// The repository root, independent of the directory cargo is invoked from.
fn root() -> PathBuf {
	PathBuf::from(env!("CARGO_MANIFEST_DIR"))
		.join("..")
		.join("..")
}

/// The fixed camera. `near` and `far` deliberately stay at Camera::DEFAULT:
/// choosing control-scene-only values would make the numeric golden less a test
/// of the ported camera and more a test of this file.
fn camera() -> Camera {
	let mut camera = Camera::DEFAULT;
	camera.position = Vec3::new(4.0, 4.0, 7.0);
	camera.target = Vec3::ZERO;
	camera.up = Vec3::Y;
	camera.fov_y = 0.9;
	camera
}

/// Writes `pyramid.cmesh` beside the other golden fixtures and reads it back.
///
/// Rendering the mesh through `MeshFile` rather than straight from the importer
/// is deliberate: the bytes in `tests/golden` are the permanent input fixture of
/// the C++ loader, so the picture has to be made from exactly those bytes.
fn write_and_read_pyramid() -> Result<MeshData, Box<dyn Error>> {
	let imported = colby_asset::obj::import(PYRAMID_OBJ)?;
	let bytes = colby_asset::encode(&imported)?;
	let path = root().join("tests/golden/pyramid.cmesh");
	if let Some(parent) = path.parent() {
		fs::create_dir_all(parent)?;
	}
	fs::write(&path, bytes)?;

	Ok(colby_asset::MeshFile::open(&path)?.to_mesh_data())
}

/// The fixed control scene.
fn entities() -> Result<Vec<Entity>, Box<dyn Error>> {
	let mut floor_transform = Transform::at(Vec3::new(0.0, -0.5, 0.0));
	floor_transform.scale = Vec3::new(14.0, 1.0, 14.0);

	Ok(vec![
		Entity {
			name: "floor",
			mesh: mesh::quad(),
			transform: floor_transform,
			color: Vec3::new(0.16, 0.17, 0.20),
		},
		Entity {
			name: "center_cube",
			mesh: mesh::cube(),
			transform: Transform::at(Vec3::ZERO),
			color: Vec3::new(0.95, 0.76, 0.20),
		},
		Entity {
			name: "pyramid",
			mesh: write_and_read_pyramid()?,
			transform: Transform::at(Vec3::new(2.5, 0.0, 0.0)),
			color: Vec3::new(0.9, 0.1, 0.1),
		},
	])
}

/// Asks one adapter for a device.
async fn request_device(
	instance: &Instance,
) -> Result<(wgpu::Adapter, Device, Queue), wgpu::RequestDeviceError> {
	let Some(adapter) = instance
		.request_adapter(&RequestAdapterOptions {
			power_preference: PowerPreference::HighPerformance,
			compatible_surface: None,
			..Default::default()
		})
		.await
		.ok()
	else {
		unreachable!("request_device caller handles a missing adapter first")
	};

	let (device, queue) = adapter
		.request_device(&DeviceDescriptor {
			label: Some("golden mesh"),
			required_features: wgpu::Features::empty(),
			required_limits: Limits::default(),
			experimental_features: ExperimentalFeatures::disabled(),
			memory_hints: MemoryHints::Performance,
			trace: Trace::Off,
		})
		.await?;

	Ok((adapter, device, queue))
}

/// Opens Vulkan first, because that is the API the C++ renderer draws with.
///
/// The fallback exists so the harness still says something useful on a machine
/// without a Vulkan driver; it prints in capitals because a golden made that
/// way is evidence about portability, not the fixture this repository wants.
async fn open_device() -> Result<DevicePair, wgpu::RequestDeviceError> {
	let vulkan = Instance::new(InstanceDescriptor {
		backends: Backends::VULKAN,
		..InstanceDescriptor::new_without_display_handle()
	});

	if let Ok(adapter) = vulkan
		.request_adapter(&RequestAdapterOptions {
			power_preference: PowerPreference::HighPerformance,
			compatible_surface: None,
			..Default::default()
		})
		.await
	{
		let backend = adapter.get_info().backend;
		let (device, queue) = adapter
			.request_device(&DeviceDescriptor {
				label: Some("golden mesh vulkan"),
				required_features: wgpu::Features::empty(),
				required_limits: Limits::default(),
				experimental_features: ExperimentalFeatures::disabled(),
				memory_hints: MemoryHints::Performance,
				trace: Trace::Off,
			})
			.await?;

		return Ok(DevicePair { device, queue, backend });
	}

	eprintln!(
		"WARNING: VULKAN IS UNAVAILABLE; THE GOLDEN IS BEING RENDERED THROUGH A FALLBACK BACKEND"
	);
	let fallback = Instance::new(InstanceDescriptor {
		backends: Backends::PRIMARY,
		..InstanceDescriptor::new_without_display_handle()
	});
	let (adapter, device, queue) = request_device(&fallback).await?;
	let backend = adapter.get_info().backend;
	eprintln!("WARNING: FALLBACK BACKEND IS {backend:?}");

	Ok(DevicePair { device, queue, backend })
}

/// Uploads one mesh in the exact 48-byte vertex layout the asset format stores.
fn upload_mesh(device: &Device, queue: &Queue, mesh: &MeshData, label: &str) -> GpuMesh {
	let vertex_bytes = colby_core::bytemuck::cast_slice(&mesh.vertices);
	let vertices = device.create_buffer(&BufferDescriptor {
		label: Some(label),
		size: u64::try_from(vertex_bytes.len()).unwrap_or(0),
		usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
		mapped_at_creation: false,
	});
	queue.write_buffer(&vertices, 0, vertex_bytes);

	let index_bytes = colby_core::bytemuck::cast_slice(&mesh.indices);
	let indices = device.create_buffer(&BufferDescriptor {
		label: Some(label),
		size: u64::try_from(index_bytes.len()).unwrap_or(0),
		usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
		mapped_at_creation: false,
	});
	queue.write_buffer(&indices, 0, index_bytes);

	GpuMesh {
		vertices,
		indices,
		index_count: u32::try_from(mesh.indices.len()).unwrap_or(0),
	}
}

/// A mat3 as the upper left of a mat4, because both shader languages agree on
/// the layout of four vec4 columns and do not have to agree on mat3 padding.
fn mat3_in_mat4(matrix: Mat3) -> [f32; 16] {
	let columns = matrix.to_cols_array();
	[
		columns[0], columns[1], columns[2], 0.0, columns[3], columns[4], columns[5], 0.0,
		columns[6], columns[7], columns[8], 0.0, 0.0, 0.0, 0.0, 0.0,
	]
}

/// Packs one entity's uniforms in the same 240 bytes the C++ side writes.
fn uniform_words(entity: &Entity, view_projection: Mat4) -> [f32; 60] {
	let model = entity.transform.matrix();
	let normal = Mat3::from_mat4(model).inverse().transpose();
	let light = LIGHT.normalize();
	let mut out = [0.0_f32; 60];

	out[..16].copy_from_slice(&view_projection.to_cols_array());
	out[16..32].copy_from_slice(&model.to_cols_array());
	out[32..48].copy_from_slice(&mat3_in_mat4(normal));
	out[48..52].copy_from_slice(&[entity.color.x, entity.color.y, entity.color.z, 1.0]);
	out[52..56].copy_from_slice(&[light.x, light.y, light.z, 0.0]);
	out[56] = AMBIENT;

	out
}

/// Prints one matrix as f32 bit patterns in column-major order.
fn print_matrix_bits(kind: &str, name: &str, matrix: Mat4) {
	print!("GOLDEN_MATRIX {kind} {name}");
	for value in matrix.to_cols_array() {
		print!(" 0x{:08x}", value.to_bits());
	}
	println!();
}

/// Prints the numeric goldens the C++ tests compare bit-exactly.
fn print_goldens(entities: &[Entity], view_projection: Mat4) {
	print_matrix_bits("view_projection", "camera", view_projection);
	for entity in entities {
		print_matrix_bits("model", entity.name, entity.transform.matrix());
	}
}

/// Builds the lambert pipeline against the real mesh vertex layout.
fn pipeline(device: &Device, layout: &wgpu::BindGroupLayout) -> RenderPipeline {
	let shader = device.create_shader_module(ShaderModuleDescriptor {
		label: Some("golden mesh"),
		source: ShaderSource::Wgsl(WGSL.into()),
	});
	let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
		label: Some("golden mesh"),
		bind_group_layouts: &[Some(layout)],
		immediate_size: 0,
	});

	let attributes = [
		VertexAttribute {
			format: VertexFormat::Float32x3,
			offset: 0,
			shader_location: 0,
		},
		VertexAttribute {
			format: VertexFormat::Float32x3,
			offset: 12,
			shader_location: 1,
		},
	];
	let buffers = [Some(VertexBufferLayout {
		array_stride: u64::try_from(size_of::<colby_core::abi::MeshVertex>()).unwrap_or(0),
		step_mode: VertexStepMode::Vertex,
		attributes: &attributes,
	})];

	device.create_render_pipeline(&RenderPipelineDescriptor {
		label: Some("golden mesh"),
		layout: Some(&pipeline_layout),
		vertex: VertexState {
			module: &shader,
			entry_point: Some("vertex_main"),
			compilation_options: PipelineCompilationOptions::default(),
			buffers: &buffers,
		},
		primitive: PrimitiveState {
			topology: PrimitiveTopology::TriangleList,
			strip_index_format: None,
			front_face: FrontFace::Ccw,
			cull_mode: Some(Face::Back),
			unclipped_depth: false,
			polygon_mode: PolygonMode::Fill,
			conservative: false,
		},
		depth_stencil: Some(DepthStencilState {
			format: TextureFormat::Depth32Float,
			depth_write_enabled: Some(true),
			depth_compare: Some(CompareFunction::Less),
			stencil: StencilState::default(),
			bias: DepthBiasState::default(),
		}),
		multisample: MultisampleState::default(),
		fragment: Some(FragmentState {
			module: &shader,
			entry_point: Some("fragment_main"),
			compilation_options: PipelineCompilationOptions::default(),
			targets: &[Some(ColorTargetState {
				format: TextureFormat::Rgba8Unorm,
				blend: Some(BlendState::REPLACE),
				write_mask: ColorWrites::ALL,
			})],
		}),
		multiview_mask: None,
		cache: None,
	})
}

/// Renders the scene into the color target.
fn draw(
	device: &Device,
	queue: &Queue,
	pipeline: &RenderPipeline,
	color: &Texture,
	depth: &Texture,
	meshes: &[GpuMesh],
	bindings: &[BindGroup],
) {
	let view = color.create_view(&TextureViewDescriptor::default());
	let depth_view = depth.create_view(&TextureViewDescriptor::default());
	let mut encoder = device
		.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("golden mesh") });

	{
		let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
			label: Some("golden mesh"),
			color_attachments: &[Some(RenderPassColorAttachment {
				view: &view,
				depth_slice: None,
				resolve_target: None,
				ops: Operations {
					load: LoadOp::Clear(Color {
						r: f64::from(CLEAR.x),
						g: f64::from(CLEAR.y),
						b: f64::from(CLEAR.z),
						a: 1.0,
					}),
					store: StoreOp::Store,
				},
			})],
			depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
				view: &depth_view,
				depth_ops: Some(Operations {
					load: LoadOp::Clear(1.0),
					store: StoreOp::Store,
				}),
				stencil_ops: None,
			}),
			timestamp_writes: None,
			occlusion_query_set: None,
			multiview_mask: None,
		});

		pass.set_pipeline(pipeline);
		for (slot, mesh) in meshes.iter().enumerate() {
			pass.set_bind_group(0, &bindings[slot], &[]);
			pass.set_vertex_buffer(0, mesh.vertices.slice(..));
			pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
			pass.draw_indexed(0..mesh.index_count, 0, 0..1);
		}
	}

	queue.submit([encoder.finish()]);
}

/// Copies the target out and unpads it into an Image.
fn read_back(
	device: &Device,
	queue: &Queue,
	color: &Texture,
	readback: &Buffer,
	padded_stride: u32,
) -> Result<Image, Box<dyn Error>> {
	let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
		label: Some("golden readback"),
	});
	encoder.copy_texture_to_buffer(
		color.as_image_copy(),
		TexelCopyBufferInfo {
			buffer: readback,
			layout: TexelCopyBufferLayout {
				offset: 0,
				bytes_per_row: Some(padded_stride),
				rows_per_image: Some(HEIGHT),
			},
		},
		Extent3d {
			width: WIDTH,
			height: HEIGHT,
			depth_or_array_layers: 1,
		},
	);
	queue.submit([encoder.finish()]);

	let slice = readback.slice(..);
	slice.map_async(MapMode::Read, |_| {});
	device.poll(PollType::Wait { submission_index: None, timeout: None })?;

	let mapped = slice.get_mapped_range()?;
	let stride = usize::try_from(WIDTH).unwrap_or(0) * 4;
	let padded = usize::try_from(padded_stride).unwrap_or(stride);
	let mut pixels = Vec::with_capacity(stride * usize::try_from(HEIGHT).unwrap_or(0));
	for row in mapped.chunks(padded) {
		pixels.extend_from_slice(row.get(..stride).unwrap_or(&[]));
	}
	drop(mapped);
	readback.unmap();

	Ok(Image { width: WIDTH, height: HEIGHT, pixels })
}

/// Renders the golden and writes both permanent fixtures.
fn run() -> Result<(), Box<dyn Error>> {
	let entities = entities()?;
	let aspect = f32::from(u16::try_from(WIDTH).unwrap_or(0))
		/ f32::from(u16::try_from(HEIGHT).unwrap_or(0));
	let view_projection = camera().view_projection(aspect);
	print_goldens(&entities, view_projection);

	let pair = pollster::block_on(open_device())?;
	println!("GOLDEN_BACKEND {:?}", pair.backend);
	let device = &pair.device;
	let queue = &pair.queue;

	let color = device.create_texture(&TextureDescriptor {
		label: Some("golden color"),
		size: Extent3d {
			width: WIDTH,
			height: HEIGHT,
			depth_or_array_layers: 1,
		},
		mip_level_count: 1,
		sample_count: 1,
		dimension: TextureDimension::D2,
		format: TextureFormat::Rgba8Unorm,
		usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
		view_formats: &[],
	});
	let depth = device.create_texture(&TextureDescriptor {
		label: Some("golden depth"),
		size: Extent3d {
			width: WIDTH,
			height: HEIGHT,
			depth_or_array_layers: 1,
		},
		mip_level_count: 1,
		sample_count: 1,
		dimension: TextureDimension::D2,
		format: TextureFormat::Depth32Float,
		usage: TextureUsages::RENDER_ATTACHMENT,
		view_formats: &[],
	});

	let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
		label: Some("golden entity"),
		entries: &[BindGroupLayoutEntry {
			binding: 0,
			visibility: ShaderStages::VERTEX_FRAGMENT,
			ty: BindingType::Buffer {
				ty: BufferBindingType::Uniform,
				has_dynamic_offset: false,
				min_binding_size: None,
			},
			count: None,
		}],
	});
	let pipeline = pipeline(device, &layout);

	let mut meshes = Vec::with_capacity(entities.len());
	let mut bindings = Vec::with_capacity(entities.len());
	for entity in &entities {
		meshes.push(upload_mesh(device, queue, &entity.mesh, entity.name));

		let words = uniform_words(entity, view_projection);
		let bytes = colby_core::bytemuck::cast_slice(&words);
		let buffer = device.create_buffer(&BufferDescriptor {
			label: Some(entity.name),
			size: u64::try_from(bytes.len()).unwrap_or(0),
			usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
			mapped_at_creation: false,
		});
		queue.write_buffer(&buffer, 0, bytes);
		bindings.push(device.create_bind_group(&BindGroupDescriptor {
			label: Some(entity.name),
			layout: &layout,
			entries: &[BindGroupEntry {
				binding: 0,
				resource: buffer.as_entire_binding(),
			}],
		}));
	}

	draw(device, queue, &pipeline, &color, &depth, &meshes, &bindings);

	let padded_stride = WIDTH.saturating_mul(4).div_ceil(ROW_ALIGNMENT) * ROW_ALIGNMENT;
	let readback = device.create_buffer(&BufferDescriptor {
		label: Some("golden readback"),
		size: u64::from(padded_stride) * u64::from(HEIGHT),
		usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
		mapped_at_creation: false,
	});
	let image = read_back(device, queue, &color, &readback, padded_stride)?;
	let path = root().join("tests/golden/mesh_scene.png");
	image.write_png(&path)?;
	println!("GOLDEN_PNG {}", path.display());
	println!(
		"GOLDEN_SAMPLES center={:?} floor={:?} pyramid={:?}",
		image.pixel(WIDTH / 2, HEIGHT / 2),
		image.pixel(WIDTH / 2, (HEIGHT * 5) / 6),
		image.pixel((WIDTH * 7) / 10, HEIGHT / 2)
	);

	Ok(())
}

fn main() {
	if let Err(error) = run() {
		eprintln!("golden_mesh failed: {error}");
		std::process::exit(1);
	}
}
