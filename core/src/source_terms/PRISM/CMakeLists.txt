add_library(PRISM OBJECT "")

target_sources(PRISM
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/CoolingUpdate_PRISM.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/CoolingUpdate_PRISM_GPU.cpp
  )

# The objects are linked into dyablo_plugins (a shared library), like the other
# source terms, so that they register in SourceUpdateFactory
set_target_properties(PRISM PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(PRISM PRIVATE dyablo_core)

# Bound on CompactIonData's flat ion-fraction arrays. The default (113) covers
# every element PRISM has tabulated data for; setting it to the number of slots
# the configured network actually uses shrinks the per-cell solver state, which
# every kernel in the subcycle streams. The driver aborts at startup if the
# network does not fit.
set(DYABLO_PRISM_MAX_TOTAL_IONS "113" CACHE STRING
    "Max total ion+molecule states across all elements in the PRISM network")
target_compile_definitions(PRISM PRIVATE MAX_TOTAL_IONS=${DYABLO_PRISM_MAX_TOTAL_IONS})

# gizmo_rtz (git submodule) is header-only when embedded: its sources are
# #included by CoolingUpdate_PRISM*.cpp
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/gizmo_rtz/CMakeLists.txt)
  message(FATAL_ERROR "PRISM needs the gizmo_rtz submodule: run `git submodule update --init core/src/source_terms/PRISM/gizmo_rtz`, or configure with -DDYABLO_USE_PRISM=OFF")
endif()
add_subdirectory(gizmo_rtz)
target_link_libraries(PRISM PRIVATE gizmo_rtz)

#Add an alias so that library can be used inside the build tree
add_library(dyablo::PRISM ALIAS PRISM)
