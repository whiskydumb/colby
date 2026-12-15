//! The step-7 golden scenes, rendered once each through the engine's real
//! pipeline (HDR target, luminance meter, eye adaptation and ACES) and written
//! to `tests/golden/scene_pbr.png`, `scene_shadows.png` and `scene_lamps.png`,
//! with the numbers each scene is made of written beside it.
//!
//! **These are pictures the C++ port is diffed against, and nothing in them is
//! there for looks.** Every entity exercises a corner of the mesh/PBR pass the
//! port has to reproduce: the roughness sweep and the two metals pin the BRDF,
//! the checkerboard pins texture sampling, the cutout pins the masked-alpha
//! pipeline, the emissive block pins the glow added after all lighting, and
//! the tinted cube pins the entity color multiplying the material's. The
//! shadow scene pins the cascades; the lamp scene pins local light packing,
//! attenuation, cone falloff and the one- and six-tile shadow paths.
//!
//! Run it twice and the files are byte-identical: every scene is drawn by its
//! own cold capture, so one frame is the whole story.

use std::{fmt::Write as _, path::Path, process::ExitCode};

use colby_bake::{atlas::Atlas, scene::Scene as BakeScene};
use colby_core::{
	abi::{
		BAKING, Baking, Decal, Emitter, EmitterKind, Light, LightKind, Material, MeshData,
		MeshId, Pose, Post, Renderable, STREWING, SkinVertex, Spark, SparkBlend, Strewing,
		Terrain, Texel, TextureData, TextureId, Transform, World,
		cvar::Value,
		debug,
		material::{Blend, MaterialId},
		mesh,
		physics::{Body, BodyKind, Shape},
		post::ToneMap,
		registry::Entry,
		skeleton::{Bone, SkeletonData},
		strew::{Key, Layout, lay_out},
	},
	glam::{Mat4, Quat, Vec3},
	unwrap,
	utils::half::half,
};
use colby_engine::{Capture, Gpu, Image, cull, detail, wgpu::Backends};

/// The size of the golden picture.
const SIZE: (u32, u32) = (1280, 720);

/// Where the picture and its numbers land, relative to this crate.
const GOLDEN_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden");

/// A 4x4 checkerboard of two colors in sRGB, alpha everywhere one.
fn checker_texture() -> TextureData {
	let mut bytes = Vec::with_capacity(4 * 4 * 4);

	for row in 0..4 {
		for column in 0..4 {
			let texel = if (row + column) % 2 == 0 {
				// a warm cream
				[0xE8, 0xD8, 0xB0, 0xFF]
			} else {
				// a deep blue
				[0x30, 0x40, 0xA0, 0xFF]
			};
			bytes.extend_from_slice(&texel);
		}
	}

	TextureData {
		width: 4,
		height: 4,
		faces: 1,
		texel: Texel::Rgba8Srgb,
		levels: vec![bytes],
	}
}

/// The same checkerboard with every other texel fully transparent, for the
/// masked pipeline to cut out.
fn cutout_texture() -> TextureData {
	let mut checker = checker_texture();

	for (index, byte) in checker.levels[0].iter_mut().enumerate() {
		// every fourth byte is an alpha; the dark squares are holes
		if index % 4 == 3 && (index / 4 + index / 4 / 4) % 2 == 1 {
			*byte = 0;
		}
	}

	checker
}

/// A 4x4 striped translucent texture: color and alpha both vary per texel.
fn alpha_texture() -> TextureData {
	let mut bytes = Vec::new();
	for row in 0..4 {
		for column in 0..4 {
			bytes.extend_from_slice(&[
				(0xC0 + (row * 13) % 32) as u8,
				(0x50 + (column * 23) % 80) as u8,
				(0x30 + ((row + column) * 17) % 70) as u8,
				if (row + column) % 2 == 0 { 112 } else { 224 },
			]);
		}
	}
	TextureData {
		width: 4,
		height: 4,
		faces: 1,
		texel: Texel::Rgba8Srgb,
		levels: vec![bytes],
	}
}

/// The materials the scene is built of, in the order they are inserted.
fn materials() -> Vec<(&'static str, Material)> {
	vec![
		("floor", Material {
			base_color: Vec3::new(0.16, 0.17, 0.20),
			roughness: 0.9,
			..Material::DEFAULT
		}),
		("smooth_red", Material {
			base_color: Vec3::new(0.8, 0.15, 0.1),
			roughness: 0.1,
			..Material::DEFAULT
		}),
		("mid_green", Material {
			base_color: Vec3::new(0.15, 0.6, 0.2),
			roughness: 0.5,
			..Material::DEFAULT
		}),
		("rough_blue", Material {
			base_color: Vec3::new(0.2, 0.3, 0.8),
			roughness: 0.9,
			..Material::DEFAULT
		}),
		("gold", Material {
			base_color: Vec3::new(0.9, 0.7, 0.25),
			metallic: 1.0,
			roughness: 0.15,
			..Material::DEFAULT
		}),
		("steel", Material {
			base_color: Vec3::new(0.75, 0.78, 0.82),
			metallic: 1.0,
			roughness: 0.5,
			..Material::DEFAULT
		}),
		("checker", Material {
			roughness: 0.5,
			// tiled twice across a face, so the uv scale is exercised too
			uv_scale: colby_core::glam::Vec2::splat(2.0),
			// the picture itself is filled in once the texture is registered
			..Material::DEFAULT
		}),
		("cutout", Material {
			roughness: 0.6,
			blend: Blend::Mask,
			..Material::DEFAULT
		}),
		("emissive", Material {
			base_color: Vec3::new(0.05, 0.05, 0.06),
			roughness: 0.8,
			emissive: Vec3::new(1.0, 0.6, 0.2),
			emissive_strength: 3.0,
			..Material::DEFAULT
		}),
	]
}

/// One entity of the scene: which mesh, which material, where, and how big.
struct Place {
	mesh: MeshId,
	material: usize,
	position: Vec3,
	scale: f32,
	rotation: Option<Quat>,
	tint: Vec3,
}

/// What is placed where. The floor apart, everything sits on it: a shape of
/// scale `s` is half a unit tall at its middle, so its center rests at
/// `-0.5 + s * 0.5`.
fn layout() -> Vec<Place> {
	let rest = |scale: f32| scale.mul_add(0.5, -0.5);

	vec![
		Place {
			mesh: MeshId::QUAD,
			material: 0,
			position: Vec3::new(0.0, -0.5, 0.0),
			scale: 14.0,
			rotation: None,
			tint: Vec3::ONE,
		},
		// the roughness sweep, dielectrics left to right: 0.1, 0.5, 0.9
		Place {
			mesh: MeshId::CUBE,
			material: 1,
			position: Vec3::new(-2.6, rest(0.8), -1.2),
			scale: 0.8,
			rotation: None,
			tint: Vec3::ONE,
		},
		Place {
			mesh: MeshId::CUBE,
			material: 2,
			position: Vec3::new(-0.9, rest(0.8), -1.2),
			scale: 0.8,
			rotation: None,
			tint: Vec3::ONE,
		},
		// the tinted one: the entity's color multiplies the material's
		Place {
			mesh: MeshId::CUBE,
			material: 3,
			position: Vec3::new(0.8, rest(0.8), -1.2),
			scale: 0.8,
			rotation: None,
			tint: Vec3::new(1.0, 0.9, 0.85),
		},
		// two metals: smooth gold, middling steel
		Place {
			mesh: MeshId::SPHERE,
			material: 4,
			position: Vec3::new(2.5, rest(0.8), -1.0),
			scale: 0.8,
			rotation: None,
			tint: Vec3::ONE,
		},
		Place {
			mesh: MeshId::SPHERE,
			material: 5,
			position: Vec3::new(-1.8, rest(0.7), 1.0),
			scale: 0.7,
			rotation: None,
			tint: Vec3::ONE,
		},
		// the textured cube, turned so a sampled edge catches the light
		Place {
			mesh: MeshId::CUBE,
			material: 6,
			position: Vec3::new(0.2, rest(0.8), 1.2),
			scale: 0.8,
			rotation: Some(Quat::from_rotation_y(0.6)),
			tint: Vec3::ONE,
		},
		// the cutout: holes the masked pipeline throws away
		Place {
			mesh: MeshId::CUBE,
			material: 7,
			position: Vec3::new(2.2, rest(0.8), 1.4),
			scale: 0.8,
			rotation: None,
			tint: Vec3::ONE,
		},
		// the glow: light a surface gives off, added after everything. Out in
		// front of the row, where nothing stands between it and the camera
		Place {
			mesh: MeshId::CUBE,
			material: 8,
			position: Vec3::new(-0.6, rest(0.35), 2.6),
			scale: 0.35,
			rotation: Some(Quat::from_rotation_y(0.4)),
			tint: Vec3::ONE,
		},
	]
}

/// The world exactly as the golden picture sees it, and the materials as they
/// were registered.
///
/// **The post chain is the default one** - ACES over auto exposure - which is
/// the point of the slice. What is turned off is what the slice does not port:
/// shadows, the occlusion and reflection passes, and multisampling. Everything
/// else is the renderer as it ships.
fn golden_world() -> (World, Vec<MaterialId>) {
	let mut world = World::new();

	// the capture test's own stage: a light traveling down and to one side,
	// a quarter of it arriving from everywhere, and a dark blue-black clear
	world.light = Vec3::new(-0.5, -1.0, -0.35);
	world.ambient = Vec3::splat(0.22);
	world.clear = Vec3::new(0.04, 0.05, 0.07);
	world.camera.position = Vec3::new(4.0, 4.0, 7.0);
	world.camera.target = Vec3::ZERO;
	world.camera.fov_y = 0.9;

	// what this slice does not port; everything else is as it ships. Registered
	// with the shipping defaults and then set, so that the values are touched:
	// a variable somebody moved is never quietly re-registered back over.
	world
		.cvars
		.var("r.shadows", Value::Bool(true), "");
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	world
		.cvars
		.var("r.occlusion", Value::Float(1.0), "");
	world
		.cvars
		.var("r.reflections", Value::Float(1.0), "");
	world.cvars.var("r.cover", Value::Bool(true), "");
	for (name, value) in [
		("r.shadows", "false"),
		("r.msaa", "1"),
		("r.occlusion", "0"),
		("r.reflections", "0"),
	] {
		assert!(world.cvars.set(name, value), "`{name}` takes `{value}`");
	}

	let checker = world
		.textures
		.insert("checker", checker_texture());
	let cutout = world.textures.insert("cutout", cutout_texture());

	let mut ids = Vec::new();
	for (name, material) in materials() {
		ids.push(world.materials.insert(name, material));
	}
	if let Some(material) = world.materials.get_mut(ids[6]) {
		material.albedo = checker;
	}
	if let Some(material) = world.materials.get_mut(ids[7]) {
		material.albedo = cutout;
	}

	for place in layout() {
		let mut transform = Transform::IDENTITY;
		transform.position = place.position;
		transform.scale = Vec3::new(
			place.scale,
			if matches!(place.mesh, MeshId::QUAD) {
				1.0
			} else {
				place.scale
			},
			place.scale,
		);
		if let Some(rotation) = place.rotation {
			transform.rotation = rotation;
		}

		let entity = world.entities.spawn_at(transform);
		world
			.entities
			.set_renderable(entity, Renderable::of(place.mesh, ids[place.material], place.tint));
	}

	(world, ids)
}

/// The shared construction with the directional shadows switched on and one
/// tall occluder added. Everything before this entity is the same scene the
/// pbr golden draws; the occluder exists so the cascade comparison is visible
/// on a broad patch of floor rather than only under the objects themselves.
fn shadow_world() -> World {
	let (mut world, ids) = golden_world();
	assert!(world.cvars.set("r.shadows", "true"), "r.shadows takes true");

	let entity = world.entities.spawn_at(Transform {
		position: Vec3::new(0.0, 0.4, 0.15),
		rotation: Quat::IDENTITY,
		scale: Vec3::new(0.35, 1.8, 0.35),
	});
	world
		.entities
		.set_renderable(entity, Renderable::of(MeshId::CUBE, ids[1], Vec3::ONE));

	world
}

/// The shared construction again, staged so the local lights are the picture.
///
/// The sun travels straight up, which multiplies its term by nought on the
/// floor and on every upward face, and the ambient is lowered to a whisper:
/// what the camera sees is the lamp loop rather than the lighting the pbr
/// golden already proves. Three lamps exercise the three answers the atlas
/// can give - one tile for a cone, six for a point, and none for a lamp told
/// not to cast - while the entities of the base scene give those maps real
/// casters and receivers.
fn lamp_world() -> World {
	let (mut world, _) = golden_world();
	assert!(world.cvars.set("r.shadows", "true"), "r.shadows takes true");
	world.light = Vec3::Y;
	world.ambient = Vec3::splat(0.03);
	world.clear = Vec3::ZERO;

	// the six-face point, low over the middle of the row so the cubes and
	// spheres throw long shadows radially across the floor
	let point = world.entities.spawn_at(Transform {
		position: Vec3::new(0.1, 1.0, 0.6),
		rotation: Quat::IDENTITY,
		scale: Vec3::ONE,
	});
	world
		.entities
		.set_light(point, Light::point(Vec3::new(1.0, 0.72, 0.42), 6.0, 5.0));

	// the one-face cone, cool and narrow enough to read as a cone. It is
	// nearest the camera, so the allocator hands it tile nought and the point
	// above tiles one through six rather than the trivial zero-based case.
	let spot = world.entities.spawn_at(Transform {
		position: Vec3::new(2.8, 2.8, 3.4),
		rotation: Quat::from_rotation_x(-0.75),
		scale: Vec3::ONE,
	});
	world
		.entities
		.set_light(spot, Light::spot(Vec3::new(0.35, 0.62, 1.0), 14.0, 7.0, 0.18, 0.55));

	// a second point that lights everything in reach without casting: this is
	// the control for the count-nought path in the shader's per-lamp loop
	let fill = world.entities.spawn_at(Transform {
		position: Vec3::new(-3.0, 1.2, 2.8),
		rotation: Quat::IDENTITY,
		scale: Vec3::ONE,
	});
	world.entities.set_light(fill, Light {
		shadow: false,
		..Light::point(Vec3::new(0.42, 0.58, 1.0), 2.5, 4.0)
	});

	world
}

/// The numbers of the lamp configuration, written next to its picture.
fn write_lamp_numbers(world: &World) -> Result<(), String> {
	let text = format!(
		"size {} {}
shadows true cascade_count 4 resolution 1024 distance 50 local_lamps 16 lamp_count 3
camera {:?} target {:?} fov_y {}
light {:?} ambient {:?} clear {:?}
lamp 0 kind spot position {:?} rotation {:?} color {:?} intensity {} range {} inner {} outer {} \
		 shadow true
lamp 1 kind point position {:?} rotation {:?} color {:?} intensity {} range {} shadow true
lamp 2 kind point position {:?} rotation {:?} color {:?} intensity {} range {} shadow false
view_projection {:08x?}
",
		SIZE.0,
		SIZE.1,
		world.camera.position,
		world.camera.target,
		world.camera.fov_y,
		world.light,
		world.ambient,
		world.clear,
		Vec3::new(2.8, 2.8, 3.4),
		Quat::from_rotation_x(-0.75),
		Vec3::new(0.35, 0.62, 1.0),
		14.0,
		7.0,
		0.18,
		0.55,
		Vec3::new(0.1, 1.0, 0.6),
		Quat::IDENTITY,
		Vec3::new(1.0, 0.72, 0.42),
		6.0,
		5.0,
		Vec3::new(-3.0, 1.2, 2.8),
		Quat::IDENTITY,
		Vec3::new(0.42, 0.58, 1.0),
		2.5,
		4.0,
		world
			.render_camera()
			.view_projection(
				f32::from(u16::try_from(SIZE.0).unwrap_or(u16::MAX))
					/ f32::from(u16::try_from(SIZE.1).unwrap_or(u16::MAX))
			)
			.to_cols_array()
			.map(f32::to_bits),
	);
	std::fs::write(format!("{GOLDEN_DIR}/scene_lamps.txt"), text)
		.map_err(|error| format!("the lamp numbers write themselves: {error}"))
}

/// The numbers of the shadow configuration, written next to its picture.
fn write_shadow_numbers(world: &World) -> Result<(), String> {
	let text = format!(
		"size {} {}
shadows true cascade_count 4 resolution 1024 distance 50 local_lamps 0
camera {:?} target {:?} fov_y {}
light {:?}
occluder position {:?} scale {:?} material smooth_red mesh cube
view_projection {:08x?}
",
		SIZE.0,
		SIZE.1,
		world.camera.position,
		world.camera.target,
		world.camera.fov_y,
		world.light,
		Vec3::new(0.0, 0.4, 0.15),
		Vec3::new(0.35, 1.8, 0.35),
		world
			.render_camera()
			.view_projection(
				f32::from(u16::try_from(SIZE.0).unwrap_or(u16::MAX))
					/ f32::from(u16::try_from(SIZE.1).unwrap_or(u16::MAX))
			)
			.to_cols_array()
			.map(f32::to_bits),
	);
	std::fs::write(format!("{GOLDEN_DIR}/scene_shadows.txt"), text)
		.map_err(|error| format!("the shadow numbers write themselves: {error}"))
}

/// The numbers the scene is made of, written next to the picture so that the
/// C++ harness can be checked against them field by field.
fn write_numbers(world: &World, ids: &[MaterialId]) -> Result<(), String> {
	let mut text = String::new();

	let push = &mut |line: String| {
		text.push_str(&line);
		text.push('\n');
	};

	push(format!("size {} {}", SIZE.0, SIZE.1));
	push(format!(
		"camera position {:?} target {:?} up {:?} fov_y {} near {} far {}",
		world.camera.position,
		world.camera.target,
		world.camera.up,
		world.camera.fov_y,
		world.camera.near,
		world.camera.far,
	));
	push(format!("light {:?}", world.light));
	push(format!("ambient {:?}", world.ambient));
	push(format!("clear {:?}", world.clear));
	push(format!("post {:?}", world.post));
	// both sizes are well inside u16, so the conversion loses nothing
	let wide = f32::from(u16::try_from(SIZE.0).unwrap_or(u16::MAX));
	let high = f32::from(u16::try_from(SIZE.1).unwrap_or(u16::MAX));
	push(format!(
		"view_projection {:08x?}",
		world
			.render_camera()
			.view_projection(wide / high)
			.to_cols_array()
			.map(f32::to_bits),
	));

	for (index, place) in layout().iter().enumerate() {
		push(format!(
			"entity {index} mesh {:?} material {:?} position {:?} scale {} rotation {:?} tint \
			 {:?}",
			place.mesh,
			ids[place.material],
			place.position,
			place.scale,
			place.rotation,
			place.tint,
		));
	}

	for (index, id) in ids.iter().enumerate() {
		if let Some(material) = world.materials.get(*id) {
			push(format!("material {index} {material:?}"));
		}
	}

	std::fs::write(format!("{GOLDEN_DIR}/scene_pbr.txt"), text)
		.map_err(|error| format!("the numbers write themselves: {error}"))
}

/// The shared construction with screen-space reflections on and a polished
/// metal plate over the middle of the floor.
///
/// The plate is thin rather than a second floor: its top is exactly where the
/// floor's face is, so every object of the base scene stands on it without
/// intersection. It reflects visible geometry at steep and grazing angles,
/// while the rough floor around its rim and the rough blue cube remain
/// negative controls. Occlusion stays off so the numeric buffer isolates the
/// reflection arithmetic; the prepass still runs because the reflections read
/// it.
fn ssr_world() -> World {
	let mut world = World::new();
	world
		.cvars
		.var("r.shadows", Value::Bool(true), "");
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	world
		.cvars
		.var("r.occlusion", Value::Float(1.0), "");
	world
		.cvars
		.var("r.reflections", Value::Float(1.0), "");
	world.cvars.var("r.cover", Value::Bool(true), "");
	for (name, value) in [
		("r.shadows", "false"),
		("r.msaa", "1"),
		("r.occlusion", "0"),
		("r.reflections", "1"),
		("r.cover", "false"),
	] {
		assert!(world.cvars.set(name, value), "`{name}` takes `{value}`");
	}

	world.camera.position = Vec3::new(0.0, 1.2, 4.0);
	world.camera.target = Vec3::new(0.0, 0.8, -3.0);
	world.light = Vec3::Y;
	world.ambient = Vec3::splat(0.8);
	world.clear = Vec3::ZERO;

	let mirror = world
		.materials
		.insert("test/mirror_floor", Material {
			metallic: 1.0,
			roughness: 0.045,
			..Material::DEFAULT
		});
	let rough = world
		.materials
		.insert("test/rough_floor", Material { roughness: 0.9, ..Material::DEFAULT });
	let wall = world
		.materials
		.insert("test/wall", Material { roughness: 0.8, ..Material::DEFAULT });
	for (material, position, scale, tint) in [
		(
			mirror,
			Vec3::new(-10.0, -0.5, 0.0),
			Vec3::new(20.0, 1.0, 40.0),
			Vec3::splat(0.3),
		),
		(rough, Vec3::new(10.0, -0.5, 0.0), Vec3::new(20.0, 1.0, 40.0), Vec3::splat(0.3)),
		(
			wall,
			Vec3::new(0.0, 2.5, -3.25),
			Vec3::new(16.0, 5.0, 0.5),
			Vec3::new(0.8, 0.35, 0.2),
		),
	] {
		let entity = world.entities.spawn_at(Transform {
			position,
			rotation: Quat::IDENTITY,
			scale,
		});
		world
			.entities
			.set_renderable(entity, Renderable::of(MeshId::CUBE, material, tint));
	}

	world
}

/// The shared construction with the prepass and sky-visibility estimate on.
///
/// The cover test is explicitly off: the split into things drawn before and
/// after it is outside this slice, and leaving it on would make the numeric
/// pass depend on a second pipeline the port does not have.
fn ssao_world() -> World {
	let (mut world, _) = golden_world();
	assert!(world.cvars.set("r.occlusion", "1"), "r.occlusion takes one");
	assert!(world.cvars.set("r.cover", "false"), "r.cover takes false");
	world
}

/// The 64-bit FNV-1a of one float stream's little-endian bit patterns.
fn checksum<'a>(values: impl Iterator<Item = &'a f32>) -> u64 {
	values.fold(0xCBF2_9CE4_8422_2325_u64, |held, value| {
		value
			.to_bits()
			.to_le_bytes()
			.iter()
			.fold(held, |sum, byte| (sum ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01B3))
	})
}

/// A deterministic sparse lattice across one buffer, for pinpointing where a
/// checksum mismatch begins without writing megabytes of numbers.
fn sample_positions(width: u32, height: u32) -> Vec<(u32, u32)> {
	(0..41)
		.map(|index| ((index * 97) % width, (index * 53) % height))
		.collect()
}

/// The prepass numbers of one cold ssao capture, in a text format the C++
/// harness can compare bit for bit.
fn write_prepass_numbers(
	width: u32,
	height: u32,
	depth: &[f32],
	surfaces: &[[f32; 4]],
	material: &[[f32; 4]],
) -> Result<(), String> {
	let mut text = format!(
		"scene_prepass_numeric version 1
size {width} {height}
depth_fnv1a {:016x}
surfaces_fnv1a {:016x}
material_fnv1a {:016x}
",
		checksum(depth.iter()),
		checksum(surfaces.iter().flatten()),
		checksum(material.iter().flatten()),
	);

	for (x, y) in sample_positions(width, height) {
		let index = usize::try_from(y * width + x)
			.map_err(|_| "the sample index is too wide".to_owned())?;
		writeln!(text, "sample {x} {y}").expect("a string writes itself");
		writeln!(text, "depth {index} {:08x}", depth[index].to_bits())
			.expect("a string writes itself");
		writeln!(
			text,
			"surface {index} {:08x} {:08x} {:08x} {:08x}",
			surfaces[index][0].to_bits(),
			surfaces[index][1].to_bits(),
			surfaces[index][2].to_bits(),
			surfaces[index][3].to_bits(),
		)
		.expect("a string writes itself");
		writeln!(
			text,
			"material {index} {:08x} {:08x} {:08x} {:08x}",
			material[index][0].to_bits(),
			material[index][1].to_bits(),
			material[index][2].to_bits(),
			material[index][3].to_bits(),
		)
		.expect("a string writes itself");
	}

	std::fs::write(format!("{GOLDEN_DIR}/scene_prepass.txt"), text)
		.map_err(|error| format!("the prepass numbers write themselves: {error}"))
}

/// The sky-visibility numbers of the same capture.
fn write_occlusion_numbers(width: u32, height: u32, values: &[[f32; 2]]) -> Result<(), String> {
	let mut text = format!(
		"scene_occlusion_numeric version 1
size {width} {height}
occlusion_fnv1a {:016x}
",
		checksum(values.iter().flatten()),
	);

	for (x, y) in sample_positions(width, height) {
		let index = usize::try_from(y * width + x)
			.map_err(|_| "the sample index is too wide".to_owned())?;
		writeln!(
			text,
			"occlusion {index} {x} {y} {:08x} {:08x}",
			values[index][0].to_bits(),
			values[index][1].to_bits(),
		)
		.expect("a string writes itself");
	}

	std::fs::write(format!("{GOLDEN_DIR}/scene_ssao_numeric.txt"), text)
		.map_err(|error| format!("the occlusion numbers write themselves: {error}"))
}

/// The configuration of the ssao golden, beside its picture.
fn write_ssao_numbers(world: &World) -> Result<(), String> {
	let wide = f32::from(u16::try_from(SIZE.0).unwrap_or(u16::MAX));
	let high = f32::from(u16::try_from(SIZE.1).unwrap_or(u16::MAX));
	let text = format!(
		"size {} {}
occlusion true strength 1 radius 0.5 cover false
shadows false msaa 1 reflections 0
camera {:?} target {:?} fov_y {}
light {:?} ambient {:?} clear {:?}
view_projection {:08x?}
",
		SIZE.0,
		SIZE.1,
		world.camera.position,
		world.camera.target,
		world.camera.fov_y,
		world.light,
		world.ambient,
		world.clear,
		world
			.render_camera()
			.view_projection(wide / high)
			.to_cols_array()
			.map(f32::to_bits),
	);
	std::fs::write(format!("{GOLDEN_DIR}/scene_ssao.txt"), text)
		.map_err(|error| format!("the ssao numbers write themselves: {error}"))
}

/// One exact bit stream, for a debugging comparison too large for the text
/// goldens. Not written by the ordinary harness modes.
fn write_bits(path: &str, values: &[f32]) -> Result<(), String> {
	let mut bytes = Vec::with_capacity(size_of_val(values));
	for value in values {
		bytes.extend_from_slice(&value.to_bits().to_le_bytes());
	}
	std::fs::write(format!("{GOLDEN_DIR}/{path}"), bytes)
		.map_err(|error| format!("the full numbers write themselves: {error}"))
}

/// The reflection numbers of one cold ssr capture.
fn write_reflection_numbers(
	width: u32,
	height: u32,
	values: &[[f32; 4]],
	raw: &[[f32; 4]],
) -> Result<(), String> {
	let half_width = width.div_ceil(2).max(1);
	let half_height = height.div_ceil(2).max(1);
	let mut text = format!(
		"scene_reflection_numeric version 1
size {width} {height}
half {half_width} {half_height}
reflection_fnv1a {:016x}
reflection_raw_fnv1a {:016x}
",
		checksum(values.iter().flatten()),
		checksum(raw.iter().flatten()),
	);

	for (x, y) in sample_positions(width, height) {
		let index = usize::try_from(y * width + x)
			.map_err(|_| "the reflection sample index is too wide".to_owned())?;
		writeln!(
			text,
			"reflection {index} {x} {y} {:08x} {:08x} {:08x} {:08x}",
			values[index][0].to_bits(),
			values[index][1].to_bits(),
			values[index][2].to_bits(),
			values[index][3].to_bits(),
		)
		.expect("a string writes itself");
	}
	for (x, y) in sample_positions(half_width, half_height) {
		let index = usize::try_from(y * half_width + x)
			.map_err(|_| "the raw reflection sample index is too wide".to_owned())?;
		writeln!(
			text,
			"raw {index} {x} {y} {:08x} {:08x} {:08x} {:08x}",
			raw[index][0].to_bits(),
			raw[index][1].to_bits(),
			raw[index][2].to_bits(),
			raw[index][3].to_bits(),
		)
		.expect("a string writes itself");
	}

	std::fs::write(format!("{GOLDEN_DIR}/scene_ssr_numeric.txt"), text)
		.map_err(|error| format!("the reflection numbers write themselves: {error}"))
}

/// The configuration of the ssr golden, beside its picture.
fn write_ssr_numbers(world: &World) -> Result<(), String> {
	let wide = f32::from(u16::try_from(SIZE.0).unwrap_or(u16::MAX));
	let high = f32::from(u16::try_from(SIZE.1).unwrap_or(u16::MAX));
	let text = format!(
		"size {} {}
reflections true strength 1 occlusion 0 cover false room mirror_floor half rough_floor half wall \
		 true
shadows false msaa 1
camera {:?} target {:?} fov_y {}
light {:?} ambient {:?} clear {:?}
view_projection {:08x?}
",
		SIZE.0,
		SIZE.1,
		world.camera.position,
		world.camera.target,
		world.camera.fov_y,
		world.light,
		world.ambient,
		world.clear,
		world
			.render_camera()
			.view_projection(wide / high)
			.to_cols_array()
			.map(f32::to_bits),
	);
	std::fs::write(format!("{GOLDEN_DIR}/scene_ssr.txt"), text)
		.map_err(|error| format!("the ssr numbers write themselves: {error}"))
}

/// The ssr golden, cold, with raw and finished reflection buffers written as
/// checksums and sparse exact bit patterns.
fn write_ssr(gpu: &Gpu) -> Result<(), String> {
	let mut world = ssr_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the ssr capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the ssr picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_ssr.png")))
		.map_err(|error| format!("the ssr picture is not written: {error}"))?;
	write_ssr_numbers(&world)?;

	let scene = capture.scene_mut();
	let values = scene
		.reflection_values()
		.ok_or_else(|| "the reflection values do not come back".to_owned())?;
	let raw = scene
		.reflection_raw_values()
		.ok_or_else(|| "the raw reflection values do not come back".to_owned())?;
	write_reflection_numbers(SIZE.0, SIZE.1, &values, &raw)?;
	if std::env::args().any(|argument| argument == "--full") {
		write_bits(
			"scene_reflection_full.bin",
			&values
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_reflection_raw_full.bin",
			&raw.iter().flatten().copied().collect::<Vec<_>>(),
		)?;
	}
	println!("wrote {GOLDEN_DIR}/scene_ssr.png/txt and scene_ssr_numeric.txt");

	Ok(())
}

/// The ssao golden, cold, with the pass-before and estimate buffers written
/// beside it as checksums and sparse exact bit patterns.
fn write_ssao(gpu: &Gpu) -> Result<(), String> {
	let mut world = ssao_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the ssao capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the ssao picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_ssao.png")))
		.map_err(|error| format!("the ssao picture is not written: {error}"))?;
	write_ssao_numbers(&world)?;

	let scene = capture.scene_mut();
	let depth = scene
		.prepass_depth_values()
		.ok_or_else(|| "the prepass depth does not come back".to_owned())?;
	let surfaces = scene
		.surface_values()
		.ok_or_else(|| "the prepass surfaces do not come back".to_owned())?;
	let material = scene
		.material_values()
		.ok_or_else(|| "the prepass material does not come back".to_owned())?;
	let occlusion = scene
		.occlusion_values()
		.ok_or_else(|| "the occlusion values do not come back".to_owned())?;
	let occlusion_raw = scene
		.occlusion_raw_values()
		.ok_or_else(|| "the raw occlusion values do not come back".to_owned())?;
	write_prepass_numbers(SIZE.0, SIZE.1, &depth, &surfaces, &material)?;
	let half_width = SIZE.0.div_ceil(2).max(1);
	let half_height = SIZE.1.div_ceil(2).max(1);
	write_occlusion_numbers(half_width, half_height, &occlusion)?;
	if std::env::args().any(|argument| argument == "--full") {
		write_bits("scene_prepass_depth_full.bin", &depth)?;
		write_bits(
			"scene_prepass_surfaces_full.bin",
			&surfaces
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_prepass_material_full.bin",
			&material
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_occlusion_full.bin",
			&occlusion
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_occlusion_raw_full.bin",
			&occlusion_raw
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
	}
	println!(
		"wrote {GOLDEN_DIR}/scene_ssao.png/txt, scene_prepass.txt and scene_ssao_numeric.txt"
	);

	Ok(())
}

/// The lamp scene with haze in its air: shadowed cones and point lights are
/// exactly what the march has to integrate.
fn haze_world() -> World {
	let mut world = lamp_world();
	world.post.haze = 0.08;
	world.light = Vec3::new(-0.5, -1.0, -0.35);
	// The shared lamp scene's narrow hard-edged cone is deliberately broadened
	// here: the volumetric average is nonlinear at beam edges, and this harness
	// exercises the same cone/shadow path without depending on a knife-edge.
	let ids = world
		.entities
		.iter()
		.map(|(id, ..)| id)
		.collect::<Vec<_>>();
	for id in ids {
		let shadowed_point = world
			.entities
			.light(id)
			.is_some_and(|light| light.kind == LightKind::Point && light.shadow);
		let spot = world
			.entities
			.light(id)
			.is_some_and(|light| light.kind == LightKind::Spot);
		let open_point = world
			.entities
			.light(id)
			.is_some_and(|light| light.kind == LightKind::Point && !light.shadow);
		if shadowed_point || spot {
			if let Some(transform) = world.entities.transform_mut(id) {
				transform.position = Vec3::new(5.477, 5.477, 9.583);
			}
		}
		if open_point {
			if let Some(transform) = world.entities.transform_mut(id) {
				transform.position = Vec3::new(5.8, 4.7, 9.0);
			}
		}
		if let Some(light) = world.entities.light_mut(id) {
			if light.kind == LightKind::Spot {
				light.intensity = 4.0;
				light.range = 12.0;
				light.inner = 0.55;
				light.outer = 1.2;
			}
			if light.kind == LightKind::Point && light.shadow {
				light.intensity = 5.0;
				light.range = 15.0;
			}
			if light.kind == LightKind::Point && !light.shadow {
				light.intensity = 0.3;
				light.range = 10.0;
			}
		}
	}
	world
}

/// The base scene with a tight focus plane, so the floor, sky and objects fall
/// on both sides of the circle-of-confusion ramp.
fn focus_world() -> World {
	let (mut world, _) = golden_world();
	world.camera.focus = 9.0;
	world.camera.focus_range = 1.2;
	world.camera.blur = 24.0;
	world
}

fn write_haze_numeric(
	width: u32,
	height: u32,
	values: &[[f32; 4]],
	raw: &[[f32; 4]],
) -> Result<(), String> {
	let mut text = format!(
		"scene_haze_numeric version 1
size {width} {height}
haze_fnv1a {:016x}
haze_raw_fnv1a {:016x}
",
		checksum(values.iter().flatten()),
		checksum(raw.iter().flatten()),
	);
	for (x, y) in sample_positions(width, height) {
		let index = usize::try_from(y * width + x)
			.map_err(|_| "the haze sample index is too wide".to_owned())?;
		for (kind, buffer) in [("haze", values), ("raw", raw)] {
			writeln!(
				text,
				"{kind} {index} {x} {y} {:08x} {:08x} {:08x} {:08x}",
				buffer[index][0].to_bits(),
				buffer[index][1].to_bits(),
				buffer[index][2].to_bits(),
				buffer[index][3].to_bits(),
			)
			.expect("a string writes itself");
		}
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_haze_numeric.txt"), text)
		.map_err(|error| format!("the haze numbers write themselves: {error}"))
}

fn write_focus_numeric(
	width: u32,
	height: u32,
	across: &[[f32; 4]],
	down: &[[f32; 4]],
) -> Result<(), String> {
	let mut text = format!(
		"scene_focus_numeric version 1
size {width} {height}
focus_across_fnv1a {:016x}
focus_down_fnv1a {:016x}
",
		checksum(across.iter().flatten()),
		checksum(down.iter().flatten()),
	);
	for (x, y) in sample_positions(width, height) {
		let index = usize::try_from(y * width + x)
			.map_err(|_| "the focus sample index is too wide".to_owned())?;
		for (kind, buffer) in [("across", across), ("down", down)] {
			writeln!(
				text,
				"{kind} {index} {x} {y} {:08x} {:08x} {:08x} {:08x}",
				buffer[index][0].to_bits(),
				buffer[index][1].to_bits(),
				buffer[index][2].to_bits(),
				buffer[index][3].to_bits(),
			)
			.expect("a string writes itself");
		}
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_focus_numeric.txt"), text)
		.map_err(|error| format!("the focus numbers write themselves: {error}"))
}

fn write_haze(gpu: &Gpu) -> Result<(), String> {
	let mut world = haze_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the haze capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the haze picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_haze.png")))
		.map_err(|error| format!("the haze picture is not written: {error}"))?;
	std::fs::write(
		format!("{GOLDEN_DIR}/scene_haze.txt"),
		"size 1280 720\nhaze 0.08 scene lamps shadows true msaa 1\n",
	)
	.map_err(|error| format!("the haze configuration writes itself: {error}"))?;
	let half_width = SIZE.0.div_ceil(2).max(1);
	let half_height = SIZE.1.div_ceil(2).max(1);
	let scene = capture.scene_mut();
	let values = scene
		.haze_values()
		.ok_or_else(|| "the haze values do not come back".to_owned())?;
	let raw = scene
		.haze_raw_values()
		.ok_or_else(|| "the raw haze values do not come back".to_owned())?;
	write_haze_numeric(half_width, half_height, &values, &raw)?;
	if std::env::args().any(|argument| argument == "--full") {
		write_bits(
			"scene_haze_full.bin",
			&values
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_haze_raw_full.bin",
			&raw.iter().flatten().copied().collect::<Vec<_>>(),
		)?;
	}
	println!("wrote {GOLDEN_DIR}/scene_haze.png/txt and scene_haze_numeric.txt");
	Ok(())
}

fn write_focus(gpu: &Gpu) -> Result<(), String> {
	let mut world = focus_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the focus capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the focus picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_focus.png")))
		.map_err(|error| format!("the focus picture is not written: {error}"))?;
	std::fs::write(
		format!("{GOLDEN_DIR}/scene_focus.txt"),
		"size 1280 720\nfocus 9 range 1.2 blur 24 scene pbr msaa 1\n",
	)
	.map_err(|error| format!("the focus configuration writes itself: {error}"))?;
	let half_width = (SIZE.0 / 2).max(1);
	let half_height = (SIZE.1 / 2).max(1);
	let scene = capture.scene_mut();
	let across = scene
		.focus_across_values()
		.ok_or_else(|| "the across focus values do not come back".to_owned())?;
	let down = scene
		.focus_down_values()
		.ok_or_else(|| "the down focus values do not come back".to_owned())?;
	write_focus_numeric(half_width, half_height, &across, &down)?;
	if std::env::args().any(|argument| argument == "--full") {
		write_bits(
			"scene_focus_across_full.bin",
			&across
				.iter()
				.flatten()
				.copied()
				.collect::<Vec<_>>(),
		)?;
		write_bits(
			"scene_focus_down_full.bin",
			&down.iter().flatten().copied().collect::<Vec<_>>(),
		)?;
	}
	println!("wrote {GOLDEN_DIR}/scene_focus.png/txt and scene_focus_numeric.txt");
	Ok(())
}

/// The graphics adapter the goldens are drawn on, Vulkan before anything else.
fn open_gpu() -> Result<Gpu, String> {
	match Gpu::open(Backends::VULKAN, None) {
		| Ok(Some(gpu)) => Ok(gpu),
		| Ok(None) => match Gpu::open(colby_engine::gpu::backends(None), None) {
			| Ok(Some(gpu)) => {
				eprintln!(
					"warning: no Vulkan adapter; the golden is being drawn on the default \
					 backend"
				);
				Ok(gpu)
			},
			| Ok(None) => Err("no graphics adapter at all".to_owned()),
			| Err(error) => Err(format!("the default backend fails to open: {error}")),
		},
		| Err(error) => Err(format!("Vulkan fails to open: {error}")),
	}
}

/// One cold capture of one world, written under `stem`.
///
/// Every caller builds its own [`Capture`] rather than reusing one: the eye's
/// first measurement of a scene is part of the golden being written, and a
/// capture warmed by the scene before would write a different picture.
fn write_capture(gpu: &Gpu, world: &mut World, stem: &str) -> Result<Image, String> {
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the {stem} capture does not open: {error}"))?;
	let image = capture
		.shoot(world)
		.map_err(|error| format!("the {stem} picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/{stem}.png")))
		.map_err(|error| format!("the {stem} picture is not written: {error}"))?;

	Ok(image)
}

/// A handful of pixels as a quick fingerprint, for comparing runs at a glance.
fn fingerprint(image: &Image) {
	let (width, height) = (image.width, image.height);
	for (x, y) in [
		(width / 2, height / 2),
		(width / 4, height / 4),
		(width * 3 / 4, height / 3),
		(width / 8, height * 7 / 8),
	] {
		println!("pixel {x},{y} = {:?}", image.pixel(x, y));
	}
}

fn skin_bar() -> MeshData {
	let mut data = MeshData::default();
	for (along, pull) in [0.0_f32, 2.0]
		.into_iter()
		.zip([SkinVertex::rigid(0), SkinVertex {
			bones: [0, 5, 0, 0],
			weights: [128, 127, 0, 0],
		}]) {
		let mut piece = mesh::cube();
		let base = u32::try_from(data.vertices.len()).expect("the bar is small");
		for vertex in &mut piece.vertices {
			vertex.position[0] += along;
		}
		data.indices
			.extend(piece.indices.iter().map(|index| index + base));
		data.skin
			.extend(std::iter::repeat_n(pull, piece.vertices.len()));
		data.vertices.extend(piece.vertices);
	}
	data
}

fn skin_world() -> (World, colby_core::abi::PoseId) {
	let mut world = World::new();
	world.post.tonemap = ToneMap::None;
	world.post.auto_exposure = false;
	world.post.exposure = 1.0;
	world.clear = Vec3::new(0.0, 0.0, 0.2);
	world.ambient = Vec3::ZERO;
	world.light = Vec3::NEG_Z;
	world.camera.position = Vec3::new(0.0, 0.0, 5.0);
	world.camera.target = Vec3::ZERO;
	world.camera.fov_y = 0.9;
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	assert!(world.cvars.set("r.msaa", "1"), "r.msaa takes 1");
	let mesh_id = world.meshes.insert("bar", skin_bar());
	let skeleton = world.skeletons.insert("rig", SkeletonData {
		bones: vec![
			Bone {
				name: "root".to_owned(),
				..Bone::default()
			},
			Bone {
				name: "arm".to_owned(),
				parent: 0,
				inverse_bind: Mat4::from_translation(Vec3::NEG_X),
				rest: Transform::at(Vec3::X),
			},
		],
	});
	let pose = world
		.poses
		.spawn(Pose::resting(skeleton, world.skeletons.bones(skeleton)));
	world
		.poses
		.get_mut(pose)
		.expect("the pose is there")
		.set(1, Transform {
			rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
			..Transform::at(Vec3::X)
		});
	let id = world
		.entities
		.spawn_at(Transform::at(Vec3::new(-1.0, -0.5, 0.0)));
	world
		.entities
		.set_renderable(id, Renderable::new(mesh_id, Vec3::new(0.9, 0.7, 0.2)).posed(pose));

	let masked = world
		.materials
		.insert("skin/masked", Material { blend: Blend::Mask, ..Material::DEFAULT });
	let second = world
		.entities
		.spawn_at(Transform::at(Vec3::new(-1.0, 1.5, -0.4)));
	world.entities.set_renderable(
		second,
		Renderable::of(mesh_id, masked, Vec3::new(0.2, 0.8, 0.9)).posed(pose),
	);
	(world, pose)
}

fn write_skin(gpu: &Gpu) -> Result<(), String> {
	let (mut world, pose) = skin_world();
	write_capture(gpu, &mut world, "scene_skin")?;
	let mut matrices = Vec::new();
	let count = world.render_skinning(pose, &mut matrices);
	let mut text = format!("scene_skin_numeric version 1\nbones {count}\n");
	for (index, matrix) in matrices.iter().enumerate() {
		writeln!(text, "matrix {index}").expect("a string writes itself");
		for lane in matrix.to_cols_array() {
			writeln!(text, "{lane:08x}", lane = lane.to_bits()).expect("a string writes itself");
		}
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_skin_numeric.txt"), text)
		.map_err(|error| format!("the skin numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_skin.png and scene_skin_numeric.txt");
	Ok(())
}

fn test_flags(world: &mut World, shadows: &str, occlusion: &str, reflections: &str) {
	world
		.cvars
		.var("r.shadows", Value::Bool(true), "");
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	world
		.cvars
		.var("r.occlusion", Value::Float(1.0), "");
	world
		.cvars
		.var("r.reflections", Value::Float(1.0), "");
	world.cvars.var("r.cover", Value::Bool(true), "");
	assert!(world.cvars.set("r.shadows", shadows));
	assert!(world.cvars.set("r.msaa", "1"));
	assert!(world.cvars.set("r.occlusion", occlusion));
	assert!(world.cvars.set("r.reflections", reflections));
	assert!(world.cvars.set("r.cover", "false"));
	world.post.tonemap = ToneMap::None;
	world.post.auto_exposure = false;
	world.post.exposure = 1.0;
}

fn alpha_world() -> World {
	let mut world = World::new();
	test_flags(&mut world, "false", "1", "1");
	world.camera.position = Vec3::new(0.0, 1.4, 5.4);
	world.camera.target = Vec3::new(0.0, 0.9, -0.6);
	world.camera.up = Vec3::Y;
	world.camera.fov_y = 0.82;
	world.light = Vec3::new(-0.45, -1.0, -0.25);
	world.ambient = Vec3::splat(0.30);
	world.clear = Vec3::new(0.025, 0.03, 0.045);
	let striped = world
		.textures
		.insert("test/alpha_stripes", alpha_texture());
	let cutout = world
		.textures
		.insert("test/alpha_cutout", cutout_texture());
	let material = |base_color: Vec3, opacity: f32, metallic: f32, roughness: f32| Material {
		base_color,
		opacity,
		metallic,
		roughness,
		..Material::DEFAULT
	};
	let wall = world
		.materials
		.insert("test/alpha_wall", material(Vec3::new(0.48, 0.52, 0.58), 1.0, 0.0, 0.82));
	let opaque = world
		.materials
		.insert("test/alpha_opaque", material(Vec3::new(0.85, 0.55, 0.16), 1.0, 0.0, 0.55));
	let mut masked_material = material(Vec3::ONE, 1.0, 0.0, 0.6);
	masked_material.blend = Blend::Mask;
	masked_material.albedo = cutout;
	let masked = world
		.materials
		.insert("test/alpha_masked", masked_material);
	let red = world.materials.insert(
		"test/alpha_red",
		material(Vec3::new(1.0, 0.04, 0.02), 0.42, 0.65, 0.08).translucent(0.42),
	);
	let cyan = world.materials.insert(
		"test/alpha_cyan",
		material(Vec3::new(0.03, 0.72, 1.0), 0.55, 0.8, 0.05).translucent(0.55),
	);
	let mut yellow_material =
		material(Vec3::new(1.0, 0.82, 0.08), 0.68, 0.25, 0.12).translucent(0.68);
	yellow_material.albedo = striped;
	let yellow = world
		.materials
		.insert("test/alpha_yellow", yellow_material);
	let add =
		|world: &mut World, material: MaterialId, position: Vec3, scale: Vec3, rotation: Quat| {
			let entity = world.entities.spawn_at(Transform::IDENTITY);
			world
				.entities
				.set_renderable(entity, Renderable::of(MeshId::CUBE, material, Vec3::ONE));
			if let Some(transform) = world.entities.transform_mut(entity) {
				transform.position = position;
				transform.rotation = rotation;
				transform.scale = scale;
			}
		};
	add(
		&mut world,
		wall,
		Vec3::new(0.0, 1.0, -2.35),
		Vec3::new(6.0, 3.0, 0.18),
		Quat::IDENTITY,
	);
	add(
		&mut world,
		opaque,
		Vec3::new(-2.15, 0.25, -0.35),
		Vec3::splat(0.7),
		Quat::IDENTITY,
	);
	add(
		&mut world,
		masked,
		Vec3::new(2.15, 0.35, -0.15),
		Vec3::splat(0.75),
		Quat::from_rotation_y(0.35),
	);
	add(
		&mut world,
		red,
		Vec3::new(-0.28, 1.05, -0.70),
		Vec3::new(3.4, 2.15, 0.045),
		Quat::from_rotation_y(0.55),
	);
	add(
		&mut world,
		cyan,
		Vec3::new(0.28, 1.05, 0.15),
		Vec3::new(3.4, 2.15, 0.045),
		Quat::from_rotation_y(-0.55),
	);
	add(
		&mut world,
		yellow,
		Vec3::new(0.85, 1.15, -0.15),
		Vec3::new(1.75, 2.35, 0.04),
		Quat::from_rotation_y(0.12),
	);
	world
}

fn detail_world() -> World {
	let mut world = World::new();
	test_flags(&mut world, "true", "1", "0");
	world.camera.position = Vec3::new(0.0, 2.4, 5.5);
	world.camera.target = Vec3::new(0.0, -0.3, -8.0);
	world.camera.up = Vec3::Y;
	world.camera.fov_y = 0.85;
	world.light = Vec3::new(-0.5, -1.0, -0.35);
	world.ambient = Vec3::splat(0.24);
	world.clear = Vec3::new(0.03, 0.04, 0.055);
	let mut leveled = mesh::cube();
	leveled.levels = vec![
		mesh::Level {
			indices: vec![24, 25, 26, 24, 26, 27],
			error: 0.012,
		},
		mesh::Level { indices: vec![24, 25, 26], error: 0.025 },
	];
	let lod_mesh = world.meshes.insert("test/detail_cube", leveled);
	let material = |base_color: Vec3| Material {
		base_color,
		metallic: 0.0,
		roughness: 0.58,
		..Material::DEFAULT
	};
	let near = world
		.materials
		.insert("test/detail_near", material(Vec3::new(0.9, 0.15, 0.08)));
	let mid = world
		.materials
		.insert("test/detail_mid", material(Vec3::new(0.1, 0.75, 0.2)));
	let far = world
		.materials
		.insert("test/detail_far", material(Vec3::new(0.1, 0.3, 0.95)));
	let scaled = world
		.materials
		.insert("test/detail_scaled", material(Vec3::new(0.95, 0.75, 0.1)));
	for (material, position, scale) in [
		(near, Vec3::new(-2.2, 0.0, 0.0), 1.0),
		(mid, Vec3::new(0.0, 0.0, -8.0), 1.0),
		(far, Vec3::new(2.2, 0.0, -18.0), 1.0),
		(scaled, Vec3::new(0.0, 2.0, -7.0), 3.0),
	] {
		let entity = world.entities.spawn_at(Transform::IDENTITY);
		world
			.entities
			.set_renderable(entity, Renderable::of(lod_mesh, material, Vec3::ONE));
		if let Some(transform) = world.entities.transform_mut(entity) {
			transform.position = position;
			transform.scale = Vec3::splat(scale);
		}
	}
	world
}

fn cover_world() -> World {
	let mut world = World::new();
	test_flags(&mut world, "false", "1", "0");
	assert!(world.cvars.set("r.cover", "true"));
	world.camera.position = Vec3::new(0.0, 1.5, 6.0);
	world.camera.target = Vec3::new(0.0, 1.0, 0.0);
	world.camera.up = Vec3::Y;
	world.camera.fov_y = 1.0;
	world.light = Vec3::new(-0.45, -1.0, -0.25);
	world.ambient = Vec3::splat(0.30);
	world.clear = Vec3::new(0.025, 0.03, 0.045);

	let floor = world
		.materials
		.insert("test/cover_floor", Material::DEFAULT);
	let grey = world
		.materials
		.insert("test/cover_wall", Material::DEFAULT);
	let green = world
		.materials
		.insert("test/cover_boxes", Material::DEFAULT);
	let mut glass_material = Material::DEFAULT;
	glass_material.base_color = Vec3::new(0.05, 0.65, 1.0);
	glass_material.opacity = 0.48;
	glass_material.metallic = 0.55;
	glass_material.roughness = 0.10;
	glass_material.blend = Blend::Alpha;
	let glass = world
		.materials
		.insert("test/cover_glass", glass_material);

	let add =
		|world: &mut World, material: MaterialId, position: Vec3, scale: Vec3, tint: Vec3| {
			let mut transform = Transform::at(position);
			transform.scale = scale;
			let entity = world.entities.spawn_at(transform);
			world
				.entities
				.set_renderable(entity, Renderable::of(MeshId::CUBE, material, tint));
			entity
		};
	add(
		&mut world,
		floor,
		Vec3::new(0.0, -0.5, 0.0),
		Vec3::new(40.0, 1.0, 40.0),
		Vec3::splat(0.35),
	);
	let wall = add(&mut world, grey, Vec3::new(0.0, 0.5, -8.0), Vec3::ONE, Vec3::splat(0.55));
	if let Some(drawing) = world
		.entities
		.record_mut(&colby_core::abi::DRAWING, wall)
	{
		drawing.covers = 1;
	}
	add(
		&mut world,
		green,
		Vec3::new(0.0, 0.321, -10.5),
		Vec3::splat(0.25),
		Vec3::new(0.1, 0.8, 0.15),
	);
	add(
		&mut world,
		green,
		Vec3::new(1.4, 0.321, -10.5),
		Vec3::splat(0.25),
		Vec3::new(0.1, 0.8, 0.15),
	);
	add(
		&mut world,
		glass,
		Vec3::new(-1.5, 0.55, -10.0),
		Vec3::new(0.7, 0.7, 0.06),
		Vec3::ONE,
	);
	world
}

fn write_cover(gpu: &Gpu) -> Result<(), String> {
	let mut world = cover_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the cover capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the cover picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_cover.png")))
		.map_err(|error| format!("the cover picture is not written: {error}"))?;
	capture.scene_mut().settle();
	let scene = capture.scene_mut();
	let drawn = scene.drawn();
	let commands = scene
		.cover_command_values()
		.ok_or_else(|| "the cover commands do not come back".to_owned())?;
	let kept = scene
		.cover_kept_values()
		.ok_or_else(|| "the cover kept words do not come back".to_owned())?;
	let reaches = scene.cover_reach_words();
	let batches = commands.len() / 5;
	let mut text = format!(
		"scene_cover_numeric version 1\nsize {} {}\nran 1\nsmall {}\ncovered {} instances {} \
		 triangles {} batches {} pyramid_levels 11\n",
		SIZE.0,
		SIZE.1,
		drawn.small,
		drawn.covered,
		drawn.covered,
		drawn.covered_triangles,
		batches
	);
	text.push_str("kept");
	for word in &kept {
		write!(text, " {word:x}").expect("a string writes itself");
	}
	text.push('\n');
	for batch in 0..batches {
		write!(text, "command {batch}").expect("a string writes itself");
		for word in &commands[batch * 5..batch * 5 + 5] {
			write!(text, " {word:x}").expect("a string writes itself");
		}
		text.push('\n');
	}
	for reach in 0..reaches.len() / 16 {
		write!(text, "reach {reach}").expect("a string writes itself");
		for word in &reaches[reach * 16..reach * 16 + 16] {
			write!(text, " {word:x}").expect("a string writes itself");
		}
		text.push('\n');
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_cover.txt"), text)
		.map_err(|error| format!("the cover numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_cover.png and scene_cover.txt");
	Ok(())
}

fn write_alpha(gpu: &Gpu) -> Result<(), String> {
	let world = alpha_world();
	let mut world = world;
	write_capture(gpu, &mut world, "scene_alpha")?;
	let mesh_slot = MeshId::CUBE.slot();
	let (width, height) = SIZE;
	std::fs::write(
		format!("{GOLDEN_DIR}/scene_alpha.txt"),
		format!(
			"scene_alpha_numeric version 1\nsize {width} {height}\nalpha_batches 3\nbatch 0 \
			 mesh {mesh_slot} material 6 level 0 first 3 count 1 first_index 0 index_count \
			 36\nbatch 1 mesh {mesh_slot} material 8 level 0 first 4 count 1 first_index 0 \
			 index_count 36\nbatch 2 mesh {mesh_slot} material 7 level 0 first 5 count 1 \
			 first_index 0 index_count 36\n"
		),
	)
	.expect("write scene alpha numeric");
	Ok(())
}

fn write_detail(gpu: &Gpu) -> Result<(), String> {
	let world = detail_world();
	let mut world = world;
	write_capture(gpu, &mut world, "scene_detail")?;
	let camera = world.camera;
	let eye = detail::Eye::new(
		camera.position,
		camera.projection(SIZE.0 as f32 / SIZE.1 as f32),
		SIZE.1,
		1.0,
	);
	let entries = [
		(3usize, Vec3::new(-2.2, 0.0, 0.0), 1.0f32),
		(4usize, Vec3::new(0.0, 0.0, -8.0), 1.0),
		(5usize, Vec3::new(2.2, 0.0, -18.0), 1.0),
		(6usize, Vec3::new(0.0, 2.0, -7.0), 3.0),
	];
	let mut chosen = Vec::new();
	for (material, position, scale) in entries {
		let mut transform = Transform::at(position);
		transform.scale = Vec3::splat(scale);
		let bounds = cull::Bounds::between(Vec3::splat(-0.5), Vec3::splat(0.5))
			.carried(transform.matrix());
		chosen.push((eye.level(&bounds, scale, [0.012f32, 0.025].as_slice()), material));
	}
	chosen.sort_by_key(|(level, material)| (*level, *material));
	let (width, height) = SIZE;
	let mut text = format!("scene_detail_numeric version 1\nsize {width} {height}\nnormal\n");
	let write_list = |text: &mut String, control: bool| {
		let mut ordered = chosen.clone();
		if control {
			for entry in &mut ordered {
				entry.0 = 0;
			}
			ordered.sort_by_key(|(_, material)| *material);
		}
		for pass in ["solid_batches", "shadow_batches"] {
			text.push_str(&format!("{pass} {}\n", ordered.len()));
			for (index, (level, material)) in ordered.iter().enumerate() {
				let (first_index, index_count) = match level {
					| 0 => (0, 36),
					| 1 => (36, 6),
					| _ => (42, 3),
				};
				text.push_str(&format!(
					"batch {index} mesh 4 material {material} level {level} first {index} count \
					 1 first_index {first_index} index_count {index_count}\n"
				));
			}
		}
	};
	write_list(&mut text, false);
	text.push_str("control_threshold_zero\n");
	write_list(&mut text, true);
	std::fs::write(format!("{GOLDEN_DIR}/scene_detail.txt"), text)
		.expect("write scene detail numeric");
	Ok(())
}

/// Noisy rotated ground carrying two real strewings and one alpha-blended
/// refusal, laid through the core laying itself rather than hand-placed.
fn strew_world() -> World {
	let mut world = World::new();
	test_flags(&mut world, "true", "1", "0");
	assert!(world.cvars.set("r.cover", "true"));
	world.camera.position = Vec3::new(0.0, 8.0, 22.0);
	world.camera.target = Vec3::new(0.0, 0.0, -2.0);
	world.camera.up = Vec3::Y;
	world.camera.fov_y = 0.85;
	world.light = Vec3::new(-0.45, -1.0, -0.25);
	world.ambient = Vec3::splat(0.30);
	world.clear = Vec3::new(0.025, 0.03, 0.045);

	let ground_data = Terrain {
		size: 32.0,
		height: 1.2,
		side: 33,
		frequency: 2.5,
		octaves: 3,
		roughness: 0.55,
		tiling: 4.0,
		..Terrain::of(17)
	}
	.build();
	let ground_material = world
		.materials
		.insert("test/strew_ground", Material {
			base_color: Vec3::new(0.23, 0.32, 0.18),
			roughness: 0.92,
			..Material::DEFAULT
		});
	let ground_mesh = world
		.meshes
		.insert("test/strew_ground", ground_data.clone());

	let mut copies = mesh::cube();
	copies.levels = vec![
		mesh::Level {
			indices: vec![24, 25, 26, 24, 26, 27],
			error: 0.012,
		},
		mesh::Level { indices: vec![24, 25, 26], error: 0.025 },
	];
	let copy_mesh = world
		.meshes
		.insert("test/strew_cube", copies.clone());
	let grass = world
		.materials
		.insert("test/strew_grass", Material {
			base_color: Vec3::new(0.12, 0.72, 0.16),
			roughness: 0.78,
			..Material::DEFAULT
		});
	let cutout_picture = world
		.textures
		.insert("test/strew_cutout", cutout_texture());
	let cutout = world
		.materials
		.insert("test/strew_masked", Material {
			blend: Blend::Mask,
			base_color: Vec3::new(0.95, 0.55, 0.12),
			roughness: 0.66,
			albedo: cutout_picture,
			..Material::DEFAULT
		});
	let glass = world
		.materials
		.insert("test/strew_glass", Material {
			blend: Blend::Alpha,
			opacity: 0.55,
			..Material::DEFAULT
		});

	let floor = world.entities.spawn_at(Transform {
		position: Vec3::new(1.0, -0.5, 2.0),
		rotation: Quat::from_rotation_y(0.35),
		scale: Vec3::splat(1.2),
	});
	world
		.entities
		.set_renderable(floor, Renderable::of(ground_mesh, ground_material, Vec3::ONE));

	let lay = |world: &mut World,
	           seed: i32,
	           density: f32,
	           reach: f32,
	           material: MaterialId,
	           tint: Vec3| {
		let rule = Strewing {
			strews: 1,
			seed,
			density,
			size: [0.28, 0.52],
			align: 0.45,
			tilt: 8.0,
			shade: 0.35,
			reach,
			fade: 0.5,
			shadows: 1,
			..Strewing::NONE
		};
		let local = Transform::IDENTITY;
		let strewn = world.entities.spawn_at(local);
		world
			.entities
			.set_renderable(strewn, Renderable::of(copy_mesh, material, tint));
		assert!(world.entities.set_parent(strewn, floor));
		if let Some(held) = world.entities.record_mut(&STREWING, strewn) {
			*held = rule;
		}
		let revision = |mesh| world.meshes.get(mesh).map_or(0, Entry::revision);
		let laid = lay_out(&ground_data, &rule, &local, copies.bounds(), None);
		world.strewn.put(strewn.slot(), Layout {
			entity: strewn,
			key: Key {
				rule,
				ground: (ground_mesh, revision(ground_mesh)),
				mesh: (copy_mesh, revision(copy_mesh)),
				local,
				mask: 0,
			},
			laid,
			solid: MeshId::NONE,
			revision: 0,
		});
	};
	lay(&mut world, 11, 0.25, 38.0, grass, Vec3::new(0.9, 1.0, 0.8));
	lay(&mut world, 23, 0.11, 34.0, cutout, Vec3::new(1.0, 0.9, 0.7));
	lay(&mut world, 37, 0.08, 30.0, glass, Vec3::ONE);
	world
}

fn write_strew(gpu: &Gpu) -> Result<(), String> {
	let mut world = strew_world();
	let pieces = world.strewn.pieces();
	let patches: usize = world
		.strewn
		.iter()
		.map(|(_, layout)| layout.laid.patches.len())
		.sum();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the strew capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the strew picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_strew.png")))
		.map_err(|error| format!("the strew picture is not written: {error}"))?;
	capture.scene_mut().settle();
	let scene = capture.scene_mut();
	let runs = scene.strew_run_values();
	let buffers = scene.strew_buffer_values();
	let (width, height) = SIZE;
	let mut text = format!(
		"scene_strew_numeric version 1\nsize {width} {height}\npieces {pieces} patches \
		 {patches}\n"
	);
	let picture_runs = runs.first().copied().unwrap_or(0) as usize;
	writeln!(text, "runs {picture_runs}").expect("a string writes itself");
	for index in 0..picture_runs {
		let at = 1 + index * 9;
		writeln!(
			text,
			"run {index} slot {} mesh {} material {} level {} first {} count {} masked {} \
			 probed {}",
			runs[at],
			runs[at + 2],
			runs[at + 3],
			runs[at + 4],
			runs[at + 5],
			runs[at + 6],
			runs[at + 7],
			runs[at + 8]
		)
		.expect("a string writes itself");
	}
	let shadow_at = 1 + picture_runs * 9;
	let shadow_runs = runs.get(shadow_at).copied().unwrap_or(0) as usize;
	writeln!(text, "shadow_runs {shadow_runs}").expect("a string writes itself");
	for index in 0..shadow_runs {
		let at = shadow_at + 1 + index * 9;
		writeln!(
			text,
			"shadow {index} map {} slot {} mesh {} material {} level {} first {} count {} \
			 masked {} probed {}",
			runs[at + 1],
			runs[at],
			runs[at + 2],
			runs[at + 3],
			runs[at + 4],
			runs[at + 5],
			runs[at + 6],
			runs[at + 7],
			runs[at + 8]
		)
		.expect("a string writes itself");
	}
	writeln!(text, "buffers {}", buffers.len() / 7).expect("a string writes itself");
	for index in 0..buffers.len() / 7 {
		let at = index * 7;
		writeln!(
			text,
			"buffer slot {} copies {} room {} revision {} digest_low {} digest_high {} refused \
			 {}",
			buffers[at],
			buffers[at + 1],
			buffers[at + 2],
			buffers[at + 3],
			buffers[at + 4],
			buffers[at + 5],
			buffers[at + 6]
		)
		.expect("a string writes itself");
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_strew.txt"), text)
		.map_err(|error| format!("the strew numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_strew.png and scene_strew.txt");
	Ok(())
}

/// The base golden plus a hand-filled particle pool: both blend rows, an
/// interleaved pool order, two textures after clamping, a parent-hidden cloud,
/// a kind-of-none emitter and one particle the floor occludes.
fn sparks_world(empty: bool) -> World {
	let (mut world, _) = golden_world();
	assert!(world.cvars.set("r.cover", "false"), "r.cover takes false");
	let checker = world.textures.find("checker");

	let warm = world.entities.spawn();
	let mut additive = Emitter::point(10.0, 1.0);
	additive.blend = SparkBlend::Additive;
	additive.texture = checker;
	additive.size = 0.25;
	additive.size_end = 0.65;
	additive.color = Vec3::new(1.0, 0.15, 0.05);
	additive.color_end = Vec3::new(0.05, 0.35, 1.0);
	additive.opacity = 0.8;
	assert!(world.entities.set_emitter(warm, additive));

	let cool = world.entities.spawn();
	let mut alpha = Emitter::cone(10.0, 1.0, 0.3);
	alpha.blend = SparkBlend::Alpha;
	alpha.texture = TextureId::NONE;
	alpha.size = 0.5;
	alpha.size_end = 0.1;
	alpha.color = Vec3::new(1.0, 0.85, 0.15);
	alpha.color_end = Vec3::new(0.1, 0.9, 1.0);
	alpha.opacity = 1.2;
	assert!(world.entities.set_emitter(cool, alpha));

	let parent = world.entities.spawn();
	assert!(world.entities.set_emitter(parent, Emitter::NONE));
	assert!(world.entities.set_hidden(parent, true));
	let hidden = world.entities.spawn();
	let mut hidden_emitter = Emitter::point(10.0, 1.0);
	hidden_emitter.size = 0.7;
	hidden_emitter.size_end = 0.7;
	assert!(world.entities.set_emitter(hidden, hidden_emitter));
	assert!(world.entities.set_parent(hidden, parent));

	let off = world.entities.spawn();
	let stopped = Emitter {
		kind: EmitterKind::None,
		blend: SparkBlend::Additive,
		texture: TextureId::new(900),
		size: -0.2,
		size_end: 0.4,
		color: Vec3::new(0.2, 1.0, 0.35),
		color_end: Vec3::new(1.0, 0.25, 0.8),
		opacity: 0.6,
		..Emitter::NONE
	};
	assert!(world.entities.set_emitter(off, stopped));

	if !empty {
		for (owner, position, age, life) in [
			(cool, Vec3::new(-0.35, 1.00, 0.40), 0.05, 1.0),
			(warm, Vec3::new(-0.80, 1.10, 0.20), 0.25, 1.0),
			(hidden, Vec3::new(0.00, 2.00, 0.00), 0.50, 1.0),
			(cool, Vec3::new(0.15, 1.00, 0.40), 0.50, 1.0),
			(warm, Vec3::new(0.75, 1.15, 0.10), 0.80, 1.0),
			(off, Vec3::new(-0.10, 1.40, -0.20), 0.0, 1.0),
			(off, Vec3::new(0.45, 1.35, -0.30), 0.5, 1.0),
			(cool, Vec3::new(0.0, -0.70, 0.50), 0.25, 1.0),
		] {
			assert!(
				world.sparks.push(Spark {
					position,
					velocity: Vec3::ZERO,
					age,
					life,
					owner
				}),
				"the harness pool has room"
			);
		}
	}
	world
}

fn append_spark_numbers(text: &mut String, label: &str, scene: &mut colby_engine::Scene) {
	scene.settle();
	let runs = scene.spark_run_values();
	let words = scene.spark_instance_words();
	let run_count = runs.first().copied().unwrap_or(0) as usize;
	writeln!(
		text,
		"{label} runs {} instances {} capacity {} pipelines {}",
		run_count,
		words.len() / 8,
		scene.spark_capacity(),
		usize::from(scene.spark_pipelines_built()) * 2
	)
	.expect("a string writes itself");
	for index in 0..run_count {
		let at = 1 + index * 4;
		writeln!(
			text,
			"{label}_run {index} blend {} texture {} first {} count {}",
			runs[at],
			runs[at + 1],
			runs[at + 2],
			runs[at + 3]
		)
		.expect("a string writes itself");
	}
	for index in 0..words.len() / 8 {
		let at = index * 8;
		writeln!(
			text,
			"{label}_instance {index} position {:x} {:x} {:x} size {:x} color {:x} {:x} {:x} \
			 {:x}",
			words[at],
			words[at + 1],
			words[at + 2],
			words[at + 3],
			words[at + 4],
			words[at + 5],
			words[at + 6],
			words[at + 7]
		)
		.expect("a string writes itself");
	}
}

fn write_sparks(gpu: &Gpu) -> Result<(), String> {
	let mut world = sparks_world(false);
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the sparks capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the sparks picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_sparks.png")))
		.map_err(|error| format!("the sparks picture is not written: {error}"))?;

	let (width, height) = SIZE;
	let mut text = format!("scene_sparks_numeric version 1\nsize {width} {height}\n");
	append_spark_numbers(&mut text, "main", capture.scene_mut());

	let mut empty_world = sparks_world(true);
	let mut empty_capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the empty sparks capture does not open: {error}"))?;
	let _ = empty_capture
		.shoot(&mut empty_world)
		.map_err(|error| format!("the empty sparks picture does not come back: {error}"))?;
	append_spark_numbers(&mut text, "empty", empty_capture.scene_mut());

	std::fs::write(format!("{GOLDEN_DIR}/scene_sparks.txt"), text)
		.map_err(|error| format!("the sparks numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_sparks.png and scene_sparks.txt");
	Ok(())
}

/// A quadrant-colored baked-light picture, byte-identical to the C++ harness's.
fn lightmap_picture(atlas: &Atlas, rects: &[(u32, colby_bake::atlas::Rect)]) -> TextureData {
	let width = usize::try_from(atlas.width()).expect("the atlas is small");
	let height = usize::try_from(atlas.height()).expect("the atlas is small");
	let mut bytes = vec![0; width * height * 8];
	let write_half = |bytes: &mut [u8], at: usize, value: f32| {
		bytes[at..at + 2].copy_from_slice(&half(value).to_le_bytes());
	};
	for (index, (_, rect)) in rects.iter().enumerate() {
		for y in 0..rect.height {
			for x in 0..rect.width {
				let at = (usize::try_from(rect.top + y).expect("small") * width
					+ usize::try_from(rect.left + x).expect("small"))
					* 8;
				write_half(&mut bytes, at, if x * 2 >= rect.width { 0.75 } else { 0.25 });
				write_half(&mut bytes, at + 2, if y * 2 >= rect.height { 0.75 } else { 0.25 });
				write_half(&mut bytes, at + 4, match index % 3 {
					| 0 => 1.0,
					| 1 => 0.5,
					| _ => 0.25,
				});
				write_half(&mut bytes, at + 6, 1.0);
			}
		}
	}
	TextureData {
		width: atlas.width(),
		height: atlas.height(),
		faces: 1,
		texel: Texel::Rgba16Float,
		levels: vec![bytes],
	}
}

/// The lightmap golden world: the shadow scene with SSAO, explicit skip, moving
/// parent/child and glass controls, and places laid out by the real bake scene.
fn lightmap_world() -> World {
	let mut world = shadow_world();
	world
		.cvars
		.var("r.lightmap", Value::Bool(true), "");
	assert!(world.cvars.set("r.occlusion", "1"), "r.occlusion takes 1");
	assert!(world.cvars.set("r.cover", "false"), "r.cover takes false");
	world.ambient = Vec3::splat(0.04);

	let entities: Vec<_> = world.entities.iter().map(|(id, ..)| id).collect();
	let rough_blue = entities[3];
	let steel = entities[5];
	world
		.entities
		.record_mut(&BAKING, rough_blue)
		.expect("the baking record exists")
		.skip = 1;
	world.bodies.spawn(
		Body::new(BodyKind::Dynamic, Shape::cuboid(Vec3::splat(0.35)), Transform::IDENTITY)
			.driving(steel),
	);

	let glass = world
		.materials
		.insert("test/lightmap_glass", Material {
			blend: Blend::Alpha,
			base_color: Vec3::new(0.1, 0.7, 1.0),
			opacity: 0.45,
			..Material::DEFAULT
		});
	let pane = world.entities.spawn_at(Transform {
		position: Vec3::new(1.2, 0.45, 2.2),
		scale: Vec3::splat(0.5),
		..Transform::IDENTITY
	});
	world
		.entities
		.set_renderable(pane, Renderable::of(MeshId::CUBE, glass, Vec3::ONE));
	{
		let baking = world
			.entities
			.record_mut(&BAKING, pane)
			.expect("the baking record exists");
		baking.left = 1;
		baking.top = 1;
		baking.width = 2;
		baking.height = 2;
	}

	let riding = world.entities.spawn_at(Transform {
		position: Vec3::new(1.4, 0.0, 0.0),
		scale: Vec3::splat(0.25),
		..Transform::IDENTITY
	});
	world.entities.set_renderable(
		riding,
		Renderable::of(MeshId::CUBE, world.materials.find("smooth_red"), Vec3::ONE),
	);
	assert!(world.entities.set_parent(riding, steel), "the rider takes its parent");

	let bake_scene = BakeScene::of(&world);
	let atlas = Atlas::of(&bake_scene, unwrap::TEXELS).expect("the harness lightmap fits");
	let mut rects = Vec::new();
	for (piece_index, piece) in bake_scene.pieces().iter().enumerate() {
		let piece_index = u32::try_from(piece_index).expect("few pieces");
		let Some(rect) = atlas.place(piece_index) else {
			continue;
		};
		let baking = world
			.entities
			.record_mut(&BAKING, piece.entity)
			.expect("the baking record exists");
		baking.left = i32::try_from(rect.left).expect("small");
		baking.top = i32::try_from(rect.top).expect("small");
		baking.width = i32::try_from(rect.width).expect("small");
		baking.height = i32::try_from(rect.height).expect("small");
		rects.push((piece_index, rect));
	}
	let picture = lightmap_picture(&atlas, &rects);
	world.lightmap = world.textures.insert("test/lightmap", picture);
	world
}
fn append_lightmap_numbers(text: &mut String, label: &str, scene: &colby_engine::Scene) {
	let values = scene.lightmap_values();
	writeln!(
		text,
		"{label} reading {} slot {} revision {} width {} height {} handed {} capacity {}",
		values[0], values[1], values[2], values[3], values[4], values[5], values[6]
	)
	.expect("a string writes itself");
	for index in 0..usize::try_from(values[5]).unwrap_or(0) {
		let at = 7 + index * 4;
		writeln!(
			text,
			"{label}_place {index} {:x} {:x} {:x} {:x}",
			values[at],
			values[at + 1],
			values[at + 2],
			values[at + 3]
		)
		.expect("a string writes itself");
	}

	let batches = scene.scene_batch_values();
	let solids = usize::try_from(batches[0]).unwrap_or(0);
	writeln!(text, "{label}_solid_batches {solids}").expect("a string writes itself");
	for index in 0..solids {
		let at = 1 + index * 9;
		writeln!(
			text,
			"{label}_batch {index} mesh {} material {} level {} first {} count {} blend {} \
			 skinned {} small {} ambient {}",
			batches[at],
			batches[at + 1],
			batches[at + 2],
			batches[at + 3],
			batches[at + 4],
			batches[at + 5],
			batches[at + 6],
			batches[at + 7],
			batches[at + 8]
		)
		.expect("a string writes itself");
	}
	let blended_at = 1 + solids * 9;
	let blended = usize::try_from(batches[blended_at]).unwrap_or(0);
	writeln!(text, "{label}_blended_batches {blended}").expect("a string writes itself");
	for index in 0..blended {
		let at = blended_at + 1 + index * 9;
		writeln!(
			text,
			"{label}_blended_batch {index} mesh {} material {} level {} first {} count {} blend \
			 {} skinned {} small {} ambient {}",
			batches[at],
			batches[at + 1],
			batches[at + 2],
			batches[at + 3],
			batches[at + 4],
			batches[at + 5],
			batches[at + 6],
			batches[at + 7],
			batches[at + 8]
		)
		.expect("a string writes itself");
	}
}

/// The lightmap golden, cold, with exact placement, batch and upload numbers.
fn write_lightmap(gpu: &Gpu) -> Result<(), String> {
	let mut world = lightmap_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the lightmap capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the lightmap picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_lightmap.png")))
		.map_err(|error| format!("the lightmap picture is not written: {error}"))?;
	capture.scene_mut().settle();

	let entities: Vec<_> = world.entities.iter().map(|(id, ..)| id).collect();
	let mut text = format!(
		"scene_lightmap_numeric version 1\nsize {} {}\nentities {}\n",
		SIZE.0,
		SIZE.1,
		entities.len()
	);
	for (index, id) in entities.iter().enumerate() {
		let baking = world
			.entities
			.record(&BAKING, *id)
			.copied()
			.unwrap_or(Baking::NONE);
		writeln!(
			text,
			"entity {index} baking {} {} {} {} {}",
			baking.skip, baking.left, baking.top, baking.width, baking.height
		)
		.expect("a string writes itself");
	}
	append_lightmap_numbers(&mut text, "main", capture.scene_mut());

	let mut off_world = lightmap_world();
	assert!(off_world.cvars.set("r.lightmap", "false"), "r.lightmap takes false");
	let mut off_capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the lightmap control capture does not open: {error}"))?;
	let _ = off_capture
		.shoot(&mut off_world)
		.map_err(|error| format!("the lightmap control picture does not come back: {error}"))?;
	append_lightmap_numbers(&mut text, "off", off_capture.scene_mut());

	std::fs::write(format!("{GOLDEN_DIR}/scene_lightmap.txt"), text)
		.map_err(|error| format!("the lightmap numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_lightmap.png and scene_lightmap.txt");
	Ok(())
}

/// The deterministic synthetic probes picture, laid out through Grid::texel
/// exactly.
fn probes_picture(grid: colby_core::abi::probes::Grid) -> TextureData {
	let [width, height] = grid
		.picture()
		.expect("the harness grid fits a picture");
	let mut bytes = vec![0; usize::try_from(width * height).expect("small") * 8];
	let scale = [1.0, 0.45, 0.8, 0.3, 0.6, 0.2];
	for y in 0..grid.counts[1] {
		for z in 0..grid.counts[2] {
			for x in 0..grid.counts[0] {
				for face in 0..6 {
					let [column, row] = grid.texel([x, y, z], face);
					let at = usize::try_from(row * width + column).expect("small") * 8;
					let face_scale = scale[usize::try_from(face).expect("six")];
					let channels = [
						(0.12 + 0.07 * x as f32) * face_scale,
						(0.18 + 0.05 * z as f32) * face_scale,
						(0.25 + 0.20 * y as f32) * face_scale,
						1.0,
					];
					for (channel, value) in channels.iter().enumerate() {
						bytes[at + channel * 2..at + channel * 2 + 2]
							.copy_from_slice(&half(*value).to_le_bytes());
					}
				}
			}
		}
	}
	TextureData {
		width,
		height,
		faces: 1,
		texel: Texel::Rgba16Float,
		levels: vec![bytes],
	}
}

fn flat_lightmap_picture() -> TextureData {
	let bytes = std::iter::repeat_n([0.8_f32, 0.25, 0.1, 1.0], 64)
		.flatten()
		.flat_map(|value| half(value).to_le_bytes())
		.collect();
	TextureData {
		width: 8,
		height: 8,
		faces: 1,
		texel: Texel::Rgba16Float,
		levels: vec![bytes],
	}
}

/// The probes golden world: covered/outside controls with one material, exact
/// lightmap precedence, masked, alpha and unlit controls.
fn probes_world() -> World {
	let mut world = World::new();
	world.post = Post {
		tonemap: ToneMap::None,
		auto_exposure: false,
		exposure: 1.0,
		..Post::DEFAULT
	};
	world.camera.position = Vec3::new(0.0, 5.0, 7.0);
	world.camera.target = Vec3::ZERO;
	world.camera.fov_y = 0.9;
	world.light = Vec3::Y;
	world.cvars.var("r.probes", Value::Bool(true), "");
	// multisampling is the one renderer feature this harness's comparison does
	// not port; shadows, occlusion, reflections and cover stay at their shipping
	// defaults.
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	assert!(world.cvars.set("r.msaa", "1"), "r.msaa takes 1");
	world.ambient = Vec3::splat(0.35);
	world.clear = Vec3::ZERO;
	world.sky = colby_core::abi::Sky::NONE;
	let lightmap = world
		.textures
		.insert("test/probes_lightmap", flat_lightmap_picture());
	world.lightmap = lightmap;
	let grid = colby_core::abi::probes::Grid {
		from: Vec3::new(-4.0, -1.0, -4.0),
		step: 2.0,
		counts: [4, 2, 4],
	};
	let picture = world
		.textures
		.insert("test/probes", probes_picture(grid));
	world.probes = colby_core::abi::Probes { picture, grid };
	let plain = world
		.materials
		.insert("test/probe_plain", Material {
			base_color: Vec3::new(0.8, 0.6, 0.4),
			roughness: 0.8,
			..Material::DEFAULT
		});
	let cutout_texture = world
		.textures
		.insert("test/probe_cutout", cutout_texture());
	let masked = world
		.materials
		.insert("test/probe_masked", Material {
			blend: Blend::Mask,
			albedo: cutout_texture,
			..Material::DEFAULT
		});
	let alpha = world
		.materials
		.insert("test/probe_alpha", Material {
			blend: Blend::Alpha,
			base_color: Vec3::new(0.2, 0.6, 1.0),
			opacity: 0.55,
			..Material::DEFAULT
		});
	let unlit = world
		.materials
		.insert("test/probe_unlit", Material {
			unlit: true,
			base_color: Vec3::new(0.2, 0.9, 0.3),
			..Material::DEFAULT
		});
	let add = |world: &mut World, material, position, scale| {
		let id = world.entities.spawn_at(Transform {
			position,
			rotation: Quat::IDENTITY,
			scale,
		});
		world
			.entities
			.set_renderable(id, Renderable::of(MeshId::CUBE, material, Vec3::ONE));
		id
	};
	add(&mut world, plain, Vec3::new(-1.5, -0.5, 0.0), Vec3::new(3.0, 1.0, 6.0));
	add(&mut world, plain, Vec3::new(6.0, -0.5, 0.0), Vec3::new(2.0, 1.0, 6.0));
	let baked = add(&mut world, plain, Vec3::new(-1.0, 0.35, -1.0), Vec3::splat(0.7));
	{
		let baking = world
			.entities
			.record_mut(&BAKING, baked)
			.expect("the baking record exists");
		baking.left = 0;
		baking.top = 0;
		baking.width = 8;
		baking.height = 8;
	}
	add(&mut world, masked, Vec3::new(1.0, 0.5, 1.0), Vec3::splat(0.6));
	add(&mut world, alpha, Vec3::new(0.0, 1.2, 0.0), Vec3::new(1.5, 1.0, 0.1));
	add(&mut world, unlit, Vec3::new(2.0, 0.4, -1.0), Vec3::splat(0.5));
	world
}

fn append_probes_numbers(text: &mut String, label: &str, scene: &colby_engine::Scene) {
	let probes = scene.probes_values();
	writeln!(
		text,
		"{label} reading {} slot {} revision {} width {} height {}",
		probes[0], probes[1], probes[2], probes[3], probes[4]
	)
	.expect("write");
	writeln!(
		text,
		"{label}_grid {:x} {:x} {:x} {:x} counts {} {} {}",
		probes[5], probes[6], probes[7], probes[8], probes[9], probes[10], probes[11]
	)
	.expect("write");
	let batches = scene.scene_batch_values();
	let solids = usize::try_from(batches[0]).unwrap_or(0);
	writeln!(text, "{label}_solid_batches {solids}").expect("write");
	for index in 0..solids {
		let at = 1 + index * 9;
		writeln!(
			text,
			"{label}_batch {index} mesh {} material {} level {} first {} count {} blend {} \
			 skinned {} small {} ambient {}",
			batches[at],
			batches[at + 1],
			batches[at + 2],
			batches[at + 3],
			batches[at + 4],
			batches[at + 5],
			batches[at + 6],
			batches[at + 7],
			batches[at + 8]
		)
		.expect("write");
	}
	let blended_at = 1 + solids * 9;
	let blended = usize::try_from(batches[blended_at]).unwrap_or(0);
	writeln!(text, "{label}_blended_batches {blended}").expect("write");
	for index in 0..blended {
		let at = blended_at + 1 + index * 9;
		writeln!(
			text,
			"{label}_blended_batch {index} mesh {} material {} level {} first {} count {} blend \
			 {} skinned {} small {} ambient {}",
			batches[at],
			batches[at + 1],
			batches[at + 2],
			batches[at + 3],
			batches[at + 4],
			batches[at + 5],
			batches[at + 6],
			batches[at + 7],
			batches[at + 8]
		)
		.expect("write");
	}
}

fn write_probes(gpu: &Gpu) -> Result<(), String> {
	let mut world = probes_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the probes capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the probes picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_probes.png")))
		.map_err(|error| format!("the probes picture is not written: {error}"))?;
	let entities: Vec<_> = world.entities.iter().map(|(id, ..)| id).collect();
	let mut text = format!(
		"scene_probes_numeric version 1\nsize {} {}\nentities {}\n",
		SIZE.0,
		SIZE.1,
		entities.len()
	);
	for (index, id) in entities.iter().enumerate() {
		let baking = world
			.entities
			.record(&BAKING, *id)
			.copied()
			.unwrap_or(Baking::NONE);
		writeln!(
			text,
			"entity {index} baking {} {} {} {} {}",
			baking.skip, baking.left, baking.top, baking.width, baking.height
		)
		.expect("write");
	}
	append_probes_numbers(&mut text, "main", capture.scene_mut());
	let mut off_world = probes_world();
	assert!(off_world.cvars.set("r.probes", "false"), "r.probes takes false");
	let mut off_capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the probes control capture does not open: {error}"))?;
	let _ = off_capture
		.shoot(&mut off_world)
		.map_err(|error| format!("the probes control picture does not come back: {error}"))?;
	append_probes_numbers(&mut text, "off", off_capture.scene_mut());
	std::fs::write(format!("{GOLDEN_DIR}/scene_probes.txt"), text)
		.map_err(|error| format!("the probes numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_probes.png and scene_probes.txt");
	Ok(())
}

/// The materials and geometry golden, cold.
fn write_pbr(gpu: &Gpu) -> Result<(), String> {
	let (mut world, ids) = golden_world();
	let image = write_capture(gpu, &mut world, "scene_pbr")?;
	write_numbers(&world, &ids)?;
	fingerprint(&image);

	Ok(())
}

/// The cascade golden, cold.
fn write_shadows(gpu: &Gpu) -> Result<(), String> {
	let mut world = shadow_world();
	write_capture(gpu, &mut world, "scene_shadows")?;
	write_shadow_numbers(&world)
}

/// The local-lamp golden, cold.
fn write_lamps(gpu: &Gpu) -> Result<(), String> {
	let mut world = lamp_world();
	write_capture(gpu, &mut world, "scene_lamps")?;
	write_lamp_numbers(&world)
}

// deterministic decal pictures. mips are independently marked so a copied
// level is distinguishable without depending on asset filtering arithmetic.
fn decal_texture(width: u32, height: u32, normals: bool) -> TextureData {
	let count = TextureData::full_chain(width, height);
	let levels = (0..count)
		.map(|level| {
			let across = (width >> level).max(1);
			let down = (height >> level).max(1);
			let mut bytes = Vec::new();
			for y in 0..down {
				for x in 0..across {
					if normals {
						bytes.extend_from_slice(&[
							(128 + ((x + level * 3) % 25)) as u8,
							(128 + ((y + level * 5) % 21)) as u8,
							220,
							255,
						]);
					} else {
						bytes.extend_from_slice(&[
							((x * 5 + level * 17) % 256) as u8,
							((y * 9 + level * 29) % 256) as u8,
							((x * 3 + y * 7 + level * 11) % 256) as u8,
							if (x + y) % 5 == 0 { 160 } else { 255 },
						]);
					}
				}
			}
			bytes
		})
		.collect();
	TextureData {
		width,
		height,
		faces: 1,
		texel: if normals { Texel::Rgba8Unorm } else { Texel::Rgba8Srgb },
		levels,
	}
}

/// overlapping, edge-crossing and angled decals over real receivers, with a
/// receiver that refuses them as the negative control.
fn decal_world() -> World {
	let (mut world, _) = golden_world();
	world.camera.position = Vec3::new(0.0, 5.2, 6.4);
	world.camera.target = Vec3::new(0.0, -0.35, 0.0);
	world.camera.fov_y = 0.8;
	world.ambient = Vec3::splat(0.24);
	world.clear = Vec3::new(0.03, 0.04, 0.055);
	let hidden: Vec<_> = world
		.entities
		.iter()
		.skip(1)
		.map(|(id, ..)| id)
		.collect();
	for id in hidden {
		world.entities.set_hidden(id, true);
	}

	let receiver = world
		.materials
		.insert("test/decal_receiver", Material {
			base_color: Vec3::new(0.42, 0.46, 0.50),
			roughness: 0.72,
			..Material::DEFAULT
		});
	let cube = world.entities.spawn_at(Transform {
		position: Vec3::new(-0.75, 0.1, 0.15),
		rotation: Quat::from_rotation_y(0.2),
		scale: Vec3::splat(1.2),
	});
	world
		.entities
		.set_renderable(cube, Renderable::of(MeshId::CUBE, receiver, Vec3::ONE));
	let refusing = world.entities.spawn_at(Transform {
		position: Vec3::new(2.0, 0.0, 0.35),
		rotation: Quat::IDENTITY,
		scale: Vec3::splat(1.0),
	});
	world
		.entities
		.set_renderable(refusing, Renderable::of(MeshId::CUBE, receiver, Vec3::ONE));
	assert!(world.entities.set_takes_decals(refusing, false));

	let color = world
		.textures
		.insert("test/decal_color", decal_texture(64, 32, false));
	let normal = world
		.textures
		.insert("test/decal_normal", decal_texture(32, 32, true));
	let textured = world
		.materials
		.insert("test/decal_textured", Material {
			albedo: color,
			normal,
			base_color: Vec3::new(0.95, 0.9, 0.82),
			opacity: 0.88,
			metallic: 0.15,
			roughness: 0.32,
			..Material::DEFAULT
		});
	let red = world
		.materials
		.insert("test/decal_red", Material {
			base_color: Vec3::new(1.0, 0.08, 0.04),
			opacity: 0.72,
			metallic: 0.7,
			roughness: 0.18,
			..Material::DEFAULT
		});
	let blue = world
		.materials
		.insert("test/decal_blue", Material {
			base_color: Vec3::new(0.05, 0.25, 1.0),
			opacity: 0.82,
			roughness: 0.42,
			..Material::DEFAULT
		});
	let mut thrown = |position, rotation, scale, material, tint, order, fade| {
		let id = world
			.entities
			.spawn_at(Transform { position, rotation, scale });
		world.entities.set_renderable(id, Renderable {
			material,
			color: tint,
			..Renderable::NOTHING
		});
		assert!(
			world
				.entities
				.set_decal(id, Decal { order, fade, ..Decal::BOX })
		);
	};
	thrown(
		Vec3::new(-0.35, -0.48, 0.15),
		Quat::from_rotation_x(-core::f32::consts::FRAC_PI_2 + 0.16),
		Vec3::new(4.4, 3.0, 1.2),
		textured,
		Vec3::new(1.0, 0.92, 0.86),
		0,
		0.22,
	);
	thrown(
		Vec3::new(-0.15, -0.44, 0.25),
		Quat::from_rotation_x(-core::f32::consts::FRAC_PI_2),
		Vec3::new(2.0, 1.7, 1.1),
		red,
		Vec3::new(1.0, 0.75, 0.7),
		2,
		0.1,
	);
	thrown(
		Vec3::new(1.0, -0.05, 0.25),
		Quat::from_rotation_x(-1.05) * Quat::from_rotation_y(-0.35),
		Vec3::new(2.2, 2.0, 1.5),
		blue,
		Vec3::new(0.8, 0.9, 1.0),
		1,
		0.0,
	);
	world
}

/// The debug-line golden world: a wall hiding ordinary lines, an on-top line
/// crossing it, and a pane whose alpha blend must still tint the lines behind it.
fn lines_world(empty: bool) -> World {
	let mut world = World::new();

	world.light = Vec3::new(0.0, 0.0, -1.0);
	world.ambient = Vec3::splat(0.22);
	world.clear = Vec3::new(0.015, 0.02, 0.04);
	world.camera.position = Vec3::new(0.0, 0.15, 5.0);
	world.camera.target = Vec3::new(0.0, 0.25, 0.0);
	world.camera.up = Vec3::Y;
	world.camera.fov_y = 0.9;
	world.camera.near = 0.1;
	world.camera.far = 100.0;

	// exactly the comparison harness's rendering switches: no msaa, shadows,
	// screen-space passes or cover pass, because the C++ port does not have msaa
	// and this slice is about neither of the others.
	world
		.cvars
		.var("r.shadows", Value::Bool(true), "");
	world.cvars.var("r.msaa", Value::Float(4.0), "");
	world
		.cvars
		.var("r.occlusion", Value::Float(1.0), "");
	world
		.cvars
		.var("r.reflections", Value::Float(1.0), "");
	world.cvars.var("r.cover", Value::Bool(true), "");
	for (name, value) in [
		("r.shadows", "false"),
		("r.msaa", "1"),
		("r.occlusion", "0"),
		("r.reflections", "0"),
		("r.cover", "false"),
	] {
		assert!(world.cvars.set(name, value), "`{name}` takes `{value}`");
	}

	let floor = world.materials.insert("test/lines_floor", Material {
		base_color: Vec3::new(0.16, 0.17, 0.20),
		roughness: 0.85,
		..Material::DEFAULT
	});
	let wall = world.materials.insert("test/lines_wall", Material {
		base_color: Vec3::new(0.62, 0.28, 0.10),
		roughness: 0.7,
		..Material::DEFAULT
	});
	let glass = world.materials.insert("test/lines_glass", Material {
		base_color: Vec3::new(0.25, 0.55, 1.0),
		opacity: 0.48,
		blend: Blend::Alpha,
		roughness: 0.2,
		..Material::DEFAULT
	});

	let add = |world: &mut World, material, mesh_id, position, scale| {
		let entity = world.entities.spawn_at(Transform {
			position,
			rotation: Quat::IDENTITY,
			scale,
		});
		world
			.entities
			.set_renderable(entity, Renderable::of(mesh_id, material, Vec3::ONE));
	};
	add(
		&mut world,
		floor,
		MeshId::QUAD,
		Vec3::new(0.0, -1.0, 0.0),
		Vec3::new(7.0, 1.0, 7.0),
	);
	add(
		&mut world,
		wall,
		MeshId::CUBE,
		Vec3::new(-1.35, 0.0, 1.7),
		Vec3::new(1.6, 2.0, 0.25),
	);
	add(
		&mut world,
		glass,
		MeshId::CUBE,
		Vec3::new(1.35, 0.0, 1.7),
		Vec3::new(2.3, 2.0, 0.05),
	);

	if !empty {
		world.debug.line(
			Vec3::new(-0.2, 1.35, -0.3),
			Vec3::new(2.7, 1.1, -0.8),
			debug::CYAN,
		);
		world.debug.on_top().line(
			Vec3::new(-2.5, 0.65, 0.0),
			Vec3::new(-0.2, 0.65, 0.0),
			debug::MAGENTA,
		);
		world.debug.line(
			Vec3::new(-2.5, 0.2, 0.0),
			Vec3::new(-0.2, 0.2, 0.0),
			debug::RED,
		);
		world.debug.line(
			Vec3::new(0.2, -0.2, -0.2),
			Vec3::new(2.8, 0.9, -0.4),
			debug::YELLOW,
		);
		world.debug.arrow(
			Vec3::new(-2.4, -0.65, 0.6),
			Vec3::new(-1.25, 0.25, 0.6),
			debug::ORANGE,
		);
		world
			.debug
			.point(Vec3::new(2.3, -0.15, 0.8), 0.18, debug::WHITE);
	}

	world
}

/// One capture's line state in the exact text the port compares byte for byte.
fn append_line_numeric(text: &mut String, label: &str, capture: &mut Capture) {
	let (tested, total) = capture.scene_mut().line_counts();
	writeln!(
		text,
		"{label} tested {tested} total {total} capacity {}",
		capture.scene_mut().line_capacity()
	)
	.expect("a string writes itself");
	let words = capture.scene_mut().line_vertex_words();
	for (index, vertex) in words.chunks_exact(6).enumerate() {
		writeln!(
			text,
			"{label}_vertex {index} position {:x} {:x} {:x} color {:x} {:x} {:x}",
			vertex[0], vertex[1], vertex[2], vertex[3], vertex[4], vertex[5]
		)
		.expect("a string writes itself");
	}
}

/// The line golden, cold, with the exact vertex upload beside it.
fn write_lines(gpu: &Gpu) -> Result<(), String> {
	let mut world = lines_world(false);
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the line capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the line picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_lines.png")))
		.map_err(|error| format!("the line picture is not written: {error}"))?;

	let mut text = format!("scene_lines_numeric version 1\nsize {} {}\n", SIZE.0, SIZE.1);
	append_line_numeric(&mut text, "main", &mut capture);

	let mut empty_world = lines_world(true);
	let mut empty_capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the empty line capture does not open: {error}"))?;
	let empty = empty_capture
		.shoot(&mut empty_world)
		.map_err(|error| format!("the empty line picture does not come back: {error}"))?;
	drop(empty);
	append_line_numeric(&mut text, "empty", &mut empty_capture);

	std::fs::write(format!("{GOLDEN_DIR}/scene_lines.txt"), text)
		.map_err(|error| format!("the line numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_lines.png/txt");
	Ok(())
}

/// the decal golden, cold, with exact atlas bytes beside it.
fn write_decals(gpu: &Gpu) -> Result<(), String> {
	let mut world = decal_world();
	let mut capture = Capture::new(gpu, SIZE.0, SIZE.1)
		.map_err(|error| format!("the decal capture does not open: {error}"))?;
	let image = capture
		.shoot(&mut world)
		.map_err(|error| format!("the decal picture does not come back: {error}"))?;
	image
		.write_png(Path::new(&format!("{GOLDEN_DIR}/scene_decals.png")))
		.map_err(|error| format!("the decal picture is not written: {error}"))?;
	let (width, height, placements, levels) = capture
		.scene_mut()
		.decal_atlas_readback()
		.ok_or_else(|| "the decal atlas does not come back".to_owned())?;
	std::fs::write(format!("{GOLDEN_DIR}/scene_decals_atlas.bin"), levels.concat())
		.map_err(|error| format!("the decal atlas is not written: {error}"))?;
	let mut text =
		format!("size {} {}\natlas {width} {height} levels {}\n", SIZE.0, SIZE.1, levels.len());
	for (slot, revision, spot) in placements {
		writeln!(
			text,
			"picture slot {slot} revision {revision} spot {} {} {} {}",
			spot[0], spot[1], spot[2], spot[3]
		)
		.expect("a string writes itself");
	}
	for (index, level) in levels.iter().enumerate() {
		writeln!(text, "level {index} bytes {}", level.len()).expect("a string writes itself");
	}
	std::fs::write(format!("{GOLDEN_DIR}/scene_decals.txt"), text)
		.map_err(|error| format!("the decal numbers write themselves: {error}"))?;
	println!("wrote {GOLDEN_DIR}/scene_decals.png/txt and scene_decals_atlas.bin");
	Ok(())
}

fn run() -> Result<(), String> {
	let gpu = open_gpu()?;
	if std::env::args().any(|argument| argument == "--ssao") {
		return write_ssao(&gpu);
	}
	if std::env::args().any(|argument| argument == "--ssr") {
		return write_ssr(&gpu);
	}
	if std::env::args().any(|argument| argument == "--decals") {
		return write_decals(&gpu);
	}
	if std::env::args().any(|argument| argument == "--haze") {
		return write_haze(&gpu);
	}
	if std::env::args().any(|argument| argument == "--focus") {
		return write_focus(&gpu);
	}
	if std::env::args().any(|argument| argument == "--skin") {
		return write_skin(&gpu);
	}
	if std::env::args().any(|argument| argument == "--alpha") {
		return write_alpha(&gpu);
	}
	if std::env::args().any(|argument| argument == "--detail") {
		return write_detail(&gpu);
	}
	if std::env::args().any(|argument| argument == "--cover") {
		return write_cover(&gpu);
	}
	if std::env::args().any(|argument| argument == "--strew") {
		return write_strew(&gpu);
	}
	if std::env::args().any(|argument| argument == "--sparks") {
		return write_sparks(&gpu);
	}
	if std::env::args().any(|argument| argument == "--lines") {
		return write_lines(&gpu);
	}
	if std::env::args().any(|argument| argument == "--lightmap") {
		return write_lightmap(&gpu);
	}
	if std::env::args().any(|argument| argument == "--probes") {
		return write_probes(&gpu);
	}
	write_pbr(&gpu)?;
	write_shadows(&gpu)?;
	write_lamps(&gpu)?;
	println!(
		"wrote {GOLDEN_DIR}/scene_pbr.png/txt, scene_shadows.png/txt and scene_lamps.png/txt"
	);

	Ok(())
}

fn main() -> ExitCode {
	if let Err(error) = run() {
		eprintln!("{error}");
		ExitCode::FAILURE
	} else {
		ExitCode::SUCCESS
	}
}
