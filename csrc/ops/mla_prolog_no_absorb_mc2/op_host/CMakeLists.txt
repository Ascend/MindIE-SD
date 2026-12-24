add_ops_compile_options(
    OP_NAME MlaPrologNoAbsorbMc2
    OPTIONS -O2 -DCATLASS_ARCH=2201 "-I${CATLASS_INCLUDE_DIR}"
            -Wno-deprecated-declarations
)
set(mla_prolog_no_absorb_mc2_depends mla_prolog_no_absorb_mc2 PARENT_SCOPE)
target_sources(op_host_aclnn PRIVATE mla_prolog_no_absorb_mc2.cpp)
target_sources(optiling PRIVATE mla_prolog_no_absorb_mc2_tiling.cpp)
target_sources(opsproto PRIVATE mla_prolog_no_absorb_mc2_proto.cpp)
foreach(target optiling opsproto)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel)
endforeach()
