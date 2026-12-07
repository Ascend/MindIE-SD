add_ops_compile_options(OP_NAME MindieSolAttn OPTIONS --cce-auto-sync=off -Wno-deprecated-declarations)
target_sources(op_host_aclnn PRIVATE mindie_sol_attn_def.cpp)
target_sources(optiling PRIVATE mindie_sol_attn_tiling.cpp)
target_sources(opsproto PRIVATE mindie_sol_attn_infershape.cpp)
