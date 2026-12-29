// Every file's function constants: runtime builds join the files into one source, where two declarations may share
// neither a name nor an index. The Rust side is the FC_* constants in src/metal/kernels/mod.rs.
#include <metal_stdlib>

using namespace metal;

constant bool use_partitioning [[function_constant(10)]];
constant bool use_alibi [[function_constant(20)]];
constant bool use_fp8_scales [[function_constant(30)]];
constant bool use_sinks [[function_constant(40)]];
constant ushort kv_bits [[function_constant(50)]];
constant ushort kv_k_format [[function_constant(51)]];
constant ushort kv_v_format [[function_constant(52)]];
constant ushort kv_head_size [[function_constant(53)]];
constant ushort kv_block_size [[function_constant(54)]];
constant bool use_softcap [[function_constant(55)]];
