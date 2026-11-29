include_directories(.)
include_directories(commons)
add_subdirectory(commons)
add_subdirectory(rnautils)
add_subdirectory(workflow)
add_subdirectory(version)

# GPU kernels (seed-diagonal filter, align2clust's pair decisions): their own library so the framework's host compile
# flags stay away from nvcc; without CUDA the same library holds stubs that report no device. Linked into
# mmseqs-framework too, since Align2clust calls it.
if (ENABLE_CUDA AND NOT ENABLE_HIP)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    add_library(riboseek-gpu STATIC commons/SeedDiagGpu.cu commons/A2cGpu.cu commons/KmerGpu.cu)
    set_target_properties(riboseek-gpu PROPERTIES CUDA_STANDARD 17)
    target_link_libraries(riboseek-gpu PUBLIC CUDA::cudart_static)
else ()
    add_library(riboseek-gpu STATIC commons/SeedDiagGpuStub.cpp commons/A2cGpuStub.cpp commons/KmerGpuStub.cpp)
endif ()
target_include_directories(riboseek-gpu PRIVATE commons)
target_link_libraries(mmseqs-framework riboseek-gpu)

add_library(riboseek-framework
    ${commons_source_files}
    ${rnautils_source_files}
    ${workflow_source_files}
    LocalCommandDeclarations.h
    LocalParameters.h
    LocalParameters.cpp
    RiboseekBase.cpp
)
mmseqs_setup_derived_target(riboseek-framework)
# Put riboseek's generated/ BEFORE mmseqs's so our blastdigp.sh.h (etc.) shadows
# the stock MMseqs2 copy when RnaSearch.cpp does #include "blastdigp.sh.h".
target_include_directories(riboseek-framework BEFORE PUBLIC ${CMAKE_BINARY_DIR}/generated)
add_dependencies(riboseek-framework generated_riboseek)
target_include_directories(riboseek-framework PUBLIC ${CMAKE_SOURCE_DIR}/lib)

target_link_libraries(riboseek-framework
    infernal-vendor-core
    infernal-vendor-hmmer
    infernal-vendor-easel)
target_include_directories(riboseek-framework PRIVATE
    ${INFERNAL_CONFIG_DIR}
    ${INFERNAL_ROOT}/src
    ${INFERNAL_ROOT}/hmmer/src
    ${INFERNAL_ROOT}/easel
)
target_link_libraries(riboseek-framework ribossfold::ribossfold)
target_link_libraries(riboseek-framework riboseek-gpu)


if (NOT RIBOSEEK_FRAMEWORK_ONLY)
    add_executable(riboseek riboseek.cpp)
    mmseqs_setup_derived_target(riboseek riboseek-framework)
    target_link_libraries(mmseqs-framework version)
    target_link_libraries(riboseek version)
    install(TARGETS riboseek DESTINATION bin)
endif()
