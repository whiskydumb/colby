add_executable(colby main.cpp)

target_link_libraries(
	colby
	PRIVATE
		colby_core
		colby_runtime
)

target_compile_definitions(colby PRIVATE COLBY_LOG_TARGET="colby")
colby_configure_target(colby)

add_test(NAME colby_smoke COMMAND colby --frames 60)
add_test(NAME colby_resize_stress COMMAND colby --frames 90 --resize-stress)
add_test(NAME colby_mesh_diff COMMAND colby --mesh-diff)
add_test(NAME colby_scene_diff COMMAND colby --scene-diff)
add_test(NAME colby_shadow_diff COMMAND colby --shadow-diff)
add_test(NAME colby_lamps_diff COMMAND colby --lamps-diff)
add_test(NAME colby_prepass_diff COMMAND colby --prepass-diff)
add_test(NAME colby_ssao_diff COMMAND colby --ssao-diff)
add_test(NAME colby_ssr_diff COMMAND colby --ssr-diff)
add_test(NAME colby_decal_diff COMMAND colby --decal-diff)
add_test(NAME colby_haze_diff COMMAND colby --haze-diff)
add_test(NAME colby_focus_diff COMMAND colby --focus-diff)
add_test(NAME colby_skin_diff COMMAND colby --skin-diff)
add_test(NAME colby_alpha_diff COMMAND colby --alpha-diff)
add_test(NAME colby_detail_diff COMMAND colby --detail-diff)
add_test(NAME colby_cover_diff COMMAND colby --cover-diff)
add_test(NAME colby_strew_diff COMMAND colby --strew-diff)
add_test(NAME colby_sparks_diff COMMAND colby --sparks-diff)
add_test(NAME colby_lines_diff COMMAND colby --lines-diff)
add_test(NAME colby_lightmap_diff COMMAND colby --lightmap-diff)
add_test(NAME colby_probes_diff COMMAND colby --probes-diff)
add_test(NAME colby_steps_digest COMMAND colby --steps 120)

set_tests_properties(
	colby_smoke
	colby_resize_stress
	colby_mesh_diff
	colby_scene_diff
	colby_shadow_diff
	colby_lamps_diff
	colby_prepass_diff
	colby_ssao_diff
	colby_ssr_diff
	colby_decal_diff
	colby_haze_diff
	colby_focus_diff
	colby_skin_diff
	colby_alpha_diff
	colby_detail_diff
	colby_cover_diff
	colby_strew_diff
	colby_sparks_diff
	colby_lines_diff
	colby_lightmap_diff
	colby_probes_diff
	colby_steps_digest
	PROPERTIES
		TIMEOUT 30
		ENVIRONMENT "COLBY_LOG=info,colby=debug"
)

set_tests_properties(colby_mesh_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_scene_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_shadow_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_lamps_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_prepass_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_ssao_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_ssr_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_decal_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_haze_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_focus_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_skin_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_alpha_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_detail_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_cover_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_strew_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_sparks_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_lines_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_lightmap_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
set_tests_properties(colby_probes_diff PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
