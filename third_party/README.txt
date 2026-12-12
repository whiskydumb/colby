third-party dependencies
========================

nothing is vendored yet. this directory is the designated home for dependency
source drops that should live in the repository; larger packages may instead
be fetched through cmake as decided when their subsystem is ported.

planned dependencies and roles:

  tint
    offline wgsl compiler. produces spir-v for vulkan now and hlsl for dx12
    later, inside the asset compiler rather than at runtime.

  sdl3
    windowing, platform input, and audio device access. replaces winit and
    cpal during the port.

  miniaudio
    possible fallback or comparison point for the audio device layer if sdl3
    audio proves insufficient. not a second permanent audio backend.

  glm
    math types and routines replacing glam.

  dear imgui
    immediate-mode editor and debug gui replacing egui.

  yoga
    css-like layout engine replacing taffy for game ui.

  lua amalgamation
    the lua c API built from the official amalgamation, replacing mlua.

  stb_image
    png/jpeg decode for the offline asset compiler only.

  stb_truetype
    font outline loading for the offline asset compiler only.

  meshoptimizer
    mesh simplification and optimization, replacing the meshopt bindings.

  doctest or catch2
    the c++ test framework. one of the two is chosen when the first ported
    unit tests land; rust tests remain the specification until then.

licenses for vendored files must be preserved beside the files they cover.
