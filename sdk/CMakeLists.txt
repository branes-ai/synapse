# sdk/ — synapse tensor graph runtime (header-only).
#
# `branes::synapse` is an INTERFACE target carrying the include path, the
# C++20 requirement, and MTL5, the math engine the operator kernels dispatch
# to. Tensors and kernels are templated on the element type, so the same graph
# runs in float, double, or custom arithmetic (e.g. Universal posits).

add_library(branes_synapse INTERFACE)
add_library(branes::synapse ALIAS branes_synapse)

target_include_directories(branes_synapse INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(branes_synapse INTERFACE cxx_std_20)
target_link_libraries(branes_synapse INTERFACE MTL5::mtl5)

# The GPU backends a session's nodes can run on (#100), from
# SYNAPSE_WITH_CUDA / HIP / METAL / VULKAN (cmake/deps.cmake). Each MTL5
# backend target defines its MTL5_HAS_<BACKEND> macro for its users, which
# the session reads to include the backend's header.
foreach(_b IN LISTS SYNAPSE_GPU_BACKENDS)
    if(NOT TARGET MTL5::${_b})
        message(FATAL_ERROR "SYNAPSE_WITH_${_b}: MTL5 provides no MTL5::${_b} target. With an installed or "
                            "parent-provided MTL5, build it with MTL5_WITH_<BACKEND>=ON.")
    endif()
    target_link_libraries(branes_synapse INTERFACE MTL5::${_b})
endforeach()
