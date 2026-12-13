add_library(colby_physics STATIC broad.cpp buoyancy.cpp contact.cpp convex.cpp debug.cpp query.cpp simulation.cpp solve.cpp)
add_library(colby::physics ALIAS colby_physics)
target_link_libraries(colby_physics PUBLIC colby::core)
colby_configure_target(colby_physics)

add_subdirectory(tests)
