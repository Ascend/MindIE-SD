cmake_minimum_required(VERSION 3.10)

project(PTAExtensionOPS)

# Locate torch WITHOUT importing it. Importing torch (or torch_npu) can print
# stray lines to stdout (e.g. a 'path string is NULL' message at interpreter
# shutdown), which would corrupt the captured path. find_spec resolves the
# package location without running the package's init code, sidestepping that.
# Validate the result exists so a bad path fails here with a clear message,
# instead of surfacing later in the include/link stage where it is hard to find.
execute_process(
  COMMAND python3 -c "import os, importlib.util; spec = importlib.util.find_spec('torch'); print(os.path.dirname(os.path.dirname(spec.origin)))"
  OUTPUT_VARIABLE python_site_packages_path
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT EXISTS "${python_site_packages_path}/torch")
    message(FATAL_ERROR
        "Failed to locate torch at '${python_site_packages_path}/torch'. "
        "Captured python output was: '${python_site_packages_path}'")
endif()
set(CMAKE_SKIP_RPATH TRUE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-conversion-null")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pipe -fstack-protector-strong")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fpic -fpie -Wl,--build-id=none")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fexceptions")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-common")

set(CMAKE_CXX_FLAGS "-fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack -fPIE -pie ${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "-fabi-version=11 ${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "-Wl,-Bsymbolic -rdynamic -Wl,--no-undefined ${CMAKE_CXX_FLAGS}")
set(PYTORCH_INSTALL_PATH ${python_site_packages_path}/torch)
set(PYTORCH_NPU_INSTALL_PATH ${python_site_packages_path}/torch_npu)

set(LD_FLAGS_GLOBAL "-shared -rdynamic -ldl -Wl,-z,relro \
    -Wl,-z,now -Wl,-z,noexecstack -Wl,--build-id=none -s")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${LD_FLAGS_GLOBAL} -fexceptions")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${LD_FLAGS_GLOBAL} \
    -pie -fPIE")

link_directories(${PYTORCH_INSTALL_PATH}/lib)
link_directories(${PYTORCH_NPU_INSTALL_PATH}/lib)
link_directories($ENV{ASCEND_HOME_PATH}/lib64)

if(NOT "$ENV{ASCEND_CUSTOM_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_PATH $ENV{ASCEND_TOOLKIT_HOME})
endif()
set(ACL_INCLUDE_DIRS ${ASCEND_PATH}/include)
include_directories(
  ${ACL_INCLUDE_DIRS}
  ${ACL_INCLUDE_DIRS}/aclnn
  )

add_library(PTAExtensionOPS SHARED
    ./plugin/register_ops.cpp
    ./plugin/la.cpp
    ./plugin/adalayernorm.cpp
    ./plugin/indexed_adaln.cpp
    ./plugin/find_op_path.cpp
    ./plugin/la_preprocess.cpp
    ./plugin/rainfusionattention.cpp
    ./plugin/ada_block_sparse_attention.cpp
    ./plugin/sparse_block_estimate.cpp
    ./plugin/ada_relu2_block_estimate.cpp
    ./plugin/layernorm.cpp
    ./plugin/frequency_regulator.cpp
    ./plugin/frequency_regulator_register.cpp
    ./plugin/block_sparse_attention.cpp
    ./plugin/eagle_block_sparse_attention.cpp
    ./plugin/eagle_quant_block_sparse_attention.cpp
    ./plugin/quant_flash_attn.cpp
    ./plugin/quant_flash_attn_metadata.cpp
    ./plugin/fused_infer_attention_score.cpp
    ./plugin/mul_add.cpp
    ./plugin/eagle_indexed_gate_norm_modulate.cpp
    ./plugin/eagle_rms_norm_indexed_scale_shift.cpp
    ./plugin/norm_rope_concat.cpp
    ./plugin/eagle_split_norm_rope_concat.cpp
    ./plugin/eagle_split_norm_rope_concat_v2.cpp
    ./plugin/eagle_ffn_linear.cpp
    ./plugin/eagle_quant_batch_matmul_swiglu.cpp
    ./plugin/eagle_hadamard_quant.cpp
    ./plugin/quant_four_over_six_a5.cpp
    ./plugin/sigmoid_mul_dynamic_mx_quant.cpp
    ./plugin/sol_attn.cpp
    ./plugin/local_moe_ffn_bf16.cpp
    ./plugin/local_moe_ffn_mixed_w4a4_w8a8.cpp
    ./plugin/local_moe_ffn_w8a8.cpp
    ./plugin/local_moe_ffn_w4a4.cpp
    ./plugin/moe_gating_top_k.cpp)

target_compile_features(PTAExtensionOPS PRIVATE cxx_std_17)
if(DEFINED ENV{USER_ABI_VERSION})
    string(STRIP "$ENV{USER_ABI_VERSION}" ABI)
    if(NOT (ABI STREQUAL "0" OR ABI STREQUAL "1"))
        message(FATAL_ERROR "The value of USER_ABI_VERSION must be 0 or 1, but current value is '${ABI}'")
    endif()
else()
    set(ABI 0)
endif()
target_compile_options(PTAExtensionOPS PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${ABI})

include_directories(${PYTORCH_NPU_INSTALL_PATH}/include/third_party/acl/inc)
include_directories(${PYTORCH_NPU_INSTALL_PATH}/include/third_party/hccl/inc)
include_directories(${PYTORCH_NPU_INSTALL_PATH}/include)
include_directories(${PYTORCH_INSTALL_PATH}/include)
include_directories(${PYTORCH_INSTALL_PATH}/include/torch/csrc/distributed)
include_directories(${PYTORCH_INSTALL_PATH}/include/torch/csrc/api/include)

execute_process(
  COMMAND which python3
  OUTPUT_VARIABLE Python3_EXECUTABLE
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('include'))"
  OUTPUT_VARIABLE Python3_INCLUDE_DIRS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"
  OUTPUT_VARIABLE Python3_LIBRARY_DIRS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LDLIBRARY'))"
  OUTPUT_VARIABLE Python3_LIBRARY_NAME
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(Python3_LIBRARIES ${Python3_LIBRARY_DIRS}/${Python3_LIBRARY_NAME})
if(NOT EXISTS "${Python3_LIBRARIES}")
    message(STATUS "Python library ${Python3_LIBRARIES} not found, trying alternate suffix...")
    string(REGEX MATCH "(\\.[^.]+)$" PYLIB_NAME_EXT "${Python3_LIBRARY_NAME}")
    string(REGEX REPLACE "(\\.[^.]+)$" "" PYLIB_NAME_WE "${Python3_LIBRARY_NAME}")

    if(PYLIB_NAME_EXT STREQUAL ".so")
        set(Python3_LIBRARIES "${Python3_LIBRARY_DIRS}/${PYLIB_NAME_WE}.a")
    elseif(PYLIB_NAME_EXT STREQUAL ".a")
        set(Python3_LIBRARIES "${Python3_LIBRARY_DIRS}/${PYLIB_NAME_WE}.so")
    else()
        message(FATAL_ERROR "Unknown Python library extension: ${Python3_LIBRARY_NAME}")
    endif()

    if(NOT EXISTS "${Python3_LIBRARIES}")
        message(FATAL_ERROR "Python library not found after checking .so and .a: ${Python3_LIBRARIES}")
    else()
        message(STATUS "Found alternate Python library: ${Python3_LIBRARIES}")
    endif()
else()
    message(STATUS "Found Python library: ${Python3_LIBRARIES}")
endif()
include_directories(${Python3_INCLUDE_DIRS})
link_directories(${Python3_LIBRARY_DIRS})

target_link_libraries(PTAExtensionOPS PUBLIC
  c10
  torch
  torch_cpu
  torch_npu
  ascendcl
  ${Python3_LIBRARIES}
  ${ASCEND_PATH}/lib64/libascendcl.so
  ${ASCEND_PATH}/lib64/libnnopbase.so
  ${ASCEND_PATH}/lib64/libopapi.so
  )

# Only advertise the optional kernel when it was built for this package.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../build/vendors/aie_ascendc/op_api/include/aclnn_mla_prolog_no_absorb_mc2.h")
    target_link_libraries(PTAExtensionOPS PRIVATE hcomm)
    target_sources(PTAExtensionOPS PRIVATE plugin/mla_prolog_no_absorb_mc2.cpp)
endif()
