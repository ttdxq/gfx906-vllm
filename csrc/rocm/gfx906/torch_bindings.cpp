// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "ops.h"
#include "cache.h"
#include "rocm/qsa_decode_plan.h"

TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.class_<Qwen4ExpQSADecodePlan>("Qwen4ExpQSADecodePlan")
      .def(torch::init<int64_t>())
      .def("add_kernel", &Qwen4ExpQSADecodePlan::add_kernel)
      .def("add_topk", &Qwen4ExpQSADecodePlan::add_topk)
      .def("bind_inputs", &Qwen4ExpQSADecodePlan::bind_inputs)
      .def("try_run", &Qwen4ExpQSADecodePlan::try_run)
      .def("run", &Qwen4ExpQSADecodePlan::run);
  ops.def(
      "paged_attention_v1("
      "    Tensor! out, Tensor query, Tensor key_cache,"
      "    Tensor value_cache, int num_kv_heads, float scale,"
      "    Tensor block_tables, Tensor seq_lens, int block_size,"
      "    int max_seq_len, Tensor? alibi_slopes,"
      "    str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
      "    int tp_rank, int blocksparse_local_blocks,"
      "    int blocksparse_vert_stride, int blocksparse_block_size,"
      "    int blocksparse_head_sliding_step) -> ()");
  ops.impl("paged_attention_v1", torch::kCUDA, &paged_attention_v1);

  // PagedAttention V2.
  ops.def(
      "paged_attention_v2("
      "    Tensor! out, Tensor! exp_sums, Tensor! max_logits,"
      "    Tensor! tmp_out, Tensor query, Tensor key_cache,"
      "    Tensor value_cache, int num_kv_heads, float scale,"
      "    Tensor block_tables, Tensor seq_lens, int block_size,"
      "    int max_seq_len, Tensor? alibi_slopes,"
      "    str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
      "    int tp_rank, int blocksparse_local_blocks,"
      "    int blocksparse_vert_stride, int blocksparse_block_size,"
      "    int blocksparse_head_sliding_step) -> ()");
  ops.impl("paged_attention_v2", torch::kCUDA, &paged_attention_v2);

  // Activation ops
  ops.def("scalar_sigmoid_mul(Tensor! out, Tensor input, Tensor gate) -> ()");
  ops.impl("scalar_sigmoid_mul", torch::kCUDA, &scalar_sigmoid_mul);

  ops.def("shared_expert_gate_mul(Tensor! out, Tensor input, Tensor weight) -> ()");
  ops.impl("shared_expert_gate_mul", torch::kCUDA, &shared_expert_gate_mul);

  ops.def(
      "shared_expert_gate_add(Tensor! routed_out, Tensor shared_out, Tensor input, "
      "Tensor weight) -> ()");
  ops.impl("shared_expert_gate_add", torch::kCUDA, &shared_expert_gate_add);

  ops.def(
      "rms_norm_gated_gfx906(Tensor input, Tensor weight, Tensor gate, "
      "float epsilon, bool norm_before_gate, bool sigmoid_gate=False) -> Tensor");
  ops.impl("rms_norm_gated_gfx906", torch::kCUDA, &rms_norm_gated_gfx906);

  ops.def(
      "gemma_rms_norm_gfx906(Tensor input, Tensor weight, float epsilon) -> "
      "Tensor");
  ops.impl("gemma_rms_norm_gfx906", torch::kCUDA, &gemma_rms_norm_gfx906);

  ops.def(
      "gemma_fused_add_rms_norm_gfx906(Tensor input, Tensor residual, Tensor "
      "weight, float epsilon) -> Tensor[]");
  ops.impl("gemma_fused_add_rms_norm_gfx906", torch::kCUDA,
           &gemma_fused_add_rms_norm_gfx906);

  // Dequantization for GGML.
  ops.def(
      "ggml_dequantize(Tensor W, int type, SymInt m, SymInt n, ScalarType? "
      "dtype) -> Tensor");
  ops.impl("ggml_dequantize", torch::kCUDA, &ggml_dequantize);
  ops.def(
      "ggml_repack_iq4_xs_to_q8_0(Tensor W, SymInt row, SymInt col) -> Tensor");
  ops.impl("ggml_repack_iq4_xs_to_q8_0", torch::kCUDA,
           &ggml_repack_iq4_xs_to_q8_0);
  ops.def("ggml_planar_pack_q6_k(Tensor W, SymInt row, SymInt col) -> Tensor");
  ops.impl("ggml_planar_pack_q6_k", torch::kCUDA, &ggml_planar_pack_q6_k);
  ops.def("ggml_planar_pack(Tensor W, int type, SymInt row, SymInt col) -> Tensor");
  ops.impl("ggml_planar_pack", torch::kCUDA, &ggml_planar_pack);

  // mmvq kernel for GGML.
  ops.def(
      "ggml_mul_mat_vec_a8(Tensor W, Tensor X, int type, SymInt row) "
      "-> Tensor");
  ops.impl("ggml_mul_mat_vec_a8", torch::kCUDA, &ggml_mul_mat_vec_a8);

#ifdef USE_ROCM
  ops.def(
      "ggml_mul_mat_vec_a8_q8_0_group(Tensor[] weights, Tensor X) -> Tensor[]");
  ops.impl("ggml_mul_mat_vec_a8_q8_0_group", torch::kCUDA,
           &ggml_mul_mat_vec_a8_q8_0_group);
#endif

  ops.def("ggml_silu_and_mul_mat_vec_a8(Tensor W, Tensor X, int type, "
          "SymInt row) -> Tensor");
  ops.impl("ggml_silu_and_mul_mat_vec_a8", torch::kCUDA,
           &ggml_silu_and_mul_mat_vec_a8);
  ops.def("ggml_moe_decode_silu(Tensor X, Tensor W1, Tensor W2, Tensor ids, "
          "Tensor weights, int w1_type, int w2_type, Tensor? pointers1, "
          "Tensor? pointers2, bool group_by_expert=False) -> Tensor");
  ops.impl("ggml_moe_decode_silu", torch::kCUDA, &ggml_moe_decode_silu);

  ops.def("ggml_quantize_row_q8_1(Tensor X) -> Tensor");
  ops.impl("ggml_quantize_row_q8_1", torch::kCUDA, &ggml_quantize_row_q8_1);
  ops.def("ggml_quantize_row_q8_1_out(Tensor X, Tensor! quant_X) -> ()");
  ops.impl("ggml_quantize_row_q8_1_out", torch::kCUDA,
           &ggml_quantize_row_q8_1_out);

  ops.def("ggml_silu_and_mul_quantize_row_q8_1(Tensor X) -> Tensor");
  ops.impl("ggml_silu_and_mul_quantize_row_q8_1", torch::kCUDA,
           &ggml_silu_and_mul_quantize_row_q8_1);
  ops.def(
      "ggml_silu_and_mul_quantize_row_q8_1_out(Tensor X, Tensor! quant_X) -> ()");
  ops.impl("ggml_silu_and_mul_quantize_row_q8_1_out", torch::kCUDA,
           &ggml_silu_and_mul_quantize_row_q8_1_out);

  ops.def(
      "ggml_sigmoid_and_mul_quantize_row_q8_1(Tensor X, Tensor gate) -> Tensor");
  ops.impl("ggml_sigmoid_and_mul_quantize_row_q8_1", torch::kCUDA,
           &ggml_sigmoid_and_mul_quantize_row_q8_1);
  ops.def(
      "ggml_sigmoid_and_mul_quantize_row_q8_1_out(Tensor X, Tensor gate, "
      "Tensor! quant_X) -> ()");
  ops.impl("ggml_sigmoid_and_mul_quantize_row_q8_1_out", torch::kCUDA,
           &ggml_sigmoid_and_mul_quantize_row_q8_1_out);

  ops.def(
      "ggml_rms_norm_gated_quantize_row_q8_1(Tensor X, Tensor weight, "
      "Tensor gate, float epsilon, bool norm_before_gate) -> Tensor");
  ops.impl("ggml_rms_norm_gated_quantize_row_q8_1", torch::kCUDA,
           &ggml_rms_norm_gated_quantize_row_q8_1);
  ops.def(
      "ggml_rms_norm_gated_quantize_row_q8_1_out(Tensor X, Tensor weight, "
      "Tensor gate, Tensor! quant_X, float epsilon, bool norm_before_gate) -> ()");
  ops.impl("ggml_rms_norm_gated_quantize_row_q8_1_out", torch::kCUDA,
           &ggml_rms_norm_gated_quantize_row_q8_1_out);

  ops.def(
      "ggml_mul_mat_vec_q8(Tensor W, Tensor quant_X, int type, SymInt row, "
      "SymInt col, ScalarType dtype) -> Tensor");
  ops.impl("ggml_mul_mat_vec_q8", torch::kCUDA, &ggml_mul_mat_vec_q8);
  ops.def(
      "ggml_mul_mat_vec_q8_out(Tensor W, Tensor quant_X, Tensor! Y, int type, "
      "SymInt row, SymInt col) -> ()");
  ops.impl("ggml_mul_mat_vec_q8_out", torch::kCUDA, &ggml_mul_mat_vec_q8_out);

  ops.def(
      "ggml_mul_mat_vec_q8_0_fast(Tensor W, Tensor quant_X, SymInt row, "
      "SymInt col, ScalarType dtype) -> Tensor");
  ops.impl("ggml_mul_mat_vec_q8_0_fast", torch::kCUDA,
           &ggml_mul_mat_vec_q8_0_fast);

  ops.def(
      "ggml_mul_mat_vec_a8_sharded(Tensor[] W, Tensor X, int[] types) "
      "-> Tensor");
  ops.impl("ggml_mul_mat_vec_a8_sharded", torch::kCUDA,
           &ggml_mul_mat_vec_a8_sharded);

  ops.def(
      "ggml_mul_mat_vec_q8_sharded(Tensor[] W, Tensor quant_X, int[] types, "
      "SymInt col, ScalarType dtype) -> Tensor");
  ops.impl("ggml_mul_mat_vec_q8_sharded", torch::kCUDA,
           &ggml_mul_mat_vec_q8_sharded);
  ops.def(
      "ggml_mul_mat_vec_q8_sharded_out(Tensor[] W, Tensor quant_X, Tensor! Y, "
      "int[] types, SymInt col) -> ()");
  ops.impl("ggml_mul_mat_vec_q8_sharded_out", torch::kCUDA,
           &ggml_mul_mat_vec_q8_sharded_out);

  ops.def(
      "ggml_mul_mat_vec_q8_grouped_same_type(Tensor[] W, Tensor quant_X, "
      "int type, SymInt col, ScalarType dtype) -> Tensor");
  ops.impl("ggml_mul_mat_vec_q8_grouped_same_type", torch::kCUDA,
           &ggml_mul_mat_vec_q8_grouped_same_type);
  ops.def(
      "ggml_mul_mat_vec_q8_grouped_same_type_out(Tensor[] W, Tensor quant_X, "
      "Tensor! Y, int type, SymInt col) -> ()");
  ops.impl("ggml_mul_mat_vec_q8_grouped_same_type_out", torch::kCUDA,
           &ggml_mul_mat_vec_q8_grouped_same_type_out);

  ops.def(
      "ggml_mul_mat_vec_q8_qkv3(Tensor W0, Tensor W1, Tensor W2, "
      "Tensor quant_X, int type01, SymInt col, ScalarType dtype) -> Tensor");
  ops.impl("ggml_mul_mat_vec_q8_qkv3", torch::kCUDA,
           &ggml_mul_mat_vec_q8_qkv3);

  // mmq kernel for GGML.
  ops.def(
      "ggml_mul_mat_a8(Tensor W, Tensor X, int type, SymInt row) -> Tensor");
  ops.impl("ggml_mul_mat_a8", torch::kCUDA, &ggml_mul_mat_a8);

  // moe kernel for GGML.
  ops.def(
      "ggml_moe_a8(Tensor X, Tensor W, "
      "Tensor sorted_token_ids, Tensor expert_ids, Tensor "
      "num_tokens_post_padded, "
      "int type, SymInt row, SymInt top_k, SymInt tokens, "
      "int block_size=0, bool fused_silu=False, Tensor? quant_x=None) -> Tensor");
  ops.impl("ggml_moe_a8", torch::kCUDA, &ggml_moe_a8);
  ops.def(
      "ggml_moe_a8_out(Tensor X, Tensor W, Tensor sorted_token_ids, "
      "Tensor expert_ids, Tensor num_tokens_post_padded, Tensor! output, "
      "int type, SymInt row, SymInt top_k, SymInt tokens, "
      "int block_size=0, bool fused_silu=False, Tensor? quant_x=None) -> ()");
  ops.impl("ggml_moe_a8_out", torch::kCUDA, &ggml_moe_a8_out);

  ops.def(
      "ggml_moe_a8_vec(Tensor X, Tensor W, "
      "Tensor topk_ids, int top_k, "
      "int type, SymInt row, SymInt tokens) -> Tensor");
  ops.impl("ggml_moe_a8_vec", torch::kCUDA, &ggml_moe_a8_vec);
  ops.def(
      "ggml_moe_a8_vec_out(Tensor X, Tensor W, Tensor topk_ids, "
      "Tensor! output, Tensor! quant_X, int top_k, int type, SymInt row, "
      "SymInt tokens) -> ()");
  ops.impl("ggml_moe_a8_vec_out", torch::kCUDA, &ggml_moe_a8_vec_out);

  ops.def(
      "ggml_moe_q8_vec_indirect(Tensor quant_X, Tensor expert_ptrs, "
      "Tensor topk_ids, int type, SymInt row, SymInt tokens, SymInt col, "
      "ScalarType dtype) -> Tensor");
  ops.impl("ggml_moe_q8_vec_indirect", torch::kCUDA, &ggml_moe_q8_vec_indirect);

  ops.def(
      "ggml_moe_q8_vec(Tensor quant_X, Tensor W, "
      "Tensor topk_ids, int top_k, "
      "int type, SymInt row, SymInt tokens, SymInt col, ScalarType dtype) "
      "-> Tensor");
  ops.impl("ggml_moe_q8_vec", torch::kCUDA, &ggml_moe_q8_vec);

  ops.def(
      "ggml_moe_q8_vec_weighted_sum(Tensor quant_X, Tensor W, "
      "Tensor topk_ids, Tensor topk_weights, int top_k, "
      "int type, SymInt row, SymInt tokens, SymInt col, ScalarType dtype) "
      "-> Tensor");
  ops.impl("ggml_moe_q8_vec_weighted_sum", torch::kCUDA,
           &ggml_moe_q8_vec_weighted_sum);
  ops.def(
      "ggml_moe_q8_vec_weighted_sum_out(Tensor quant_X, Tensor W, "
      "Tensor topk_ids, Tensor topk_weights, Tensor! output, int top_k, "
      "int type, SymInt row, SymInt tokens, SymInt col) -> ()");
  ops.impl("ggml_moe_q8_vec_weighted_sum_out", torch::kCUDA,
           &ggml_moe_q8_vec_weighted_sum_out);

  ops.def(
      "ggml_moe_a8_vec_silu_q8_weighted_sum_out("
      "Tensor X, Tensor W1, Tensor W2, Tensor topk_ids, Tensor topk_weights, "
      "Tensor! w1_output, Tensor! quant_X, Tensor! quant_w1_output, "
      "Tensor! output, int top_k, int w1_type, int w2_type, SymInt w1_row, "
      "SymInt w2_row, SymInt tokens) -> ()");
  ops.impl("ggml_moe_a8_vec_silu_q8_weighted_sum_out", torch::kCUDA,
           &ggml_moe_a8_vec_silu_q8_weighted_sum_out);

  ops.def("ggml_moe_get_block_size", &ggml_moe_get_block_size);

  ops.def(
      "gfx906_prefill_attn_scan("
      "    Tensor q, Tensor key_cache, Tensor value_cache,"
      "    Tensor block_table, Tensor seq_lens,"
      "    Tensor! segm_output, Tensor! segm_max, Tensor! segm_expsum,"
      "    float scale, int q_len, int bs, int k_s0, int k_s1, int k_s2, "
      "    int v_s0, int v_s1, int v_s2, Tensor! dbg)"
      " -> ()");
  ops.impl("gfx906_prefill_attn_scan", torch::kCUDA, &gfx906_prefill_attn_scan);

  ops.def(
      "gfx906_spec_attn_scan("
      "    Tensor q, Tensor key_cache, Tensor value_cache,"
      "    Tensor block_table, Tensor seq_lens,"
      "    Tensor! segm_output, Tensor! segm_max, Tensor! segm_expsum,"
      "    float scale, int q_len, int nseg, int bs, int k_s0, int k_s1, int k_s2, "
      "    int v_s0, int v_s1, int v_s2, Tensor! dbg)"
      " -> ()");
  ops.impl("gfx906_spec_attn_scan", torch::kCUDA, &gfx906_spec_attn_scan);

  ops.def(
      "causal_conv1d_gfx906_decode_update("
      "Tensor x, Tensor conv_state, Tensor weight, Tensor? bias, "
      "Tensor? conv_state_indices, int pad_slot_id, bool silu_activation) "
      "-> Tensor");
  ops.impl("causal_conv1d_gfx906_decode_update", torch::kCUDA,
           &causal_conv1d_gfx906_decode_update);

  ops.def(
      "causal_conv1d_gfx906_mtp_update("
      "Tensor x, Tensor conv_state, Tensor weight, Tensor? bias, "
      "Tensor state_indices, Tensor cu_seqlens, Tensor num_accepted_tokens, "
      "int pad_slot_id, bool silu_activation) -> Tensor");
  ops.impl("causal_conv1d_gfx906_mtp_update", torch::kCUDA,
           &causal_conv1d_gfx906_mtp_update);

  ops.def(
      "fused_sigmoid_gating_delta_rule_gfx906_decode("
      "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, "
      "Tensor v, Tensor state, float beta, float threshold, float scale, "
      "bool use_qk_l2norm_in_kernel) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_gfx906_decode", torch::kCUDA,
           &fused_sigmoid_gating_delta_rule_gfx906_decode);

  ops.def(
      "fused_sigmoid_gating_delta_rule_gfx906_prefill("
      "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, "
      "Tensor v, Tensor state, Tensor cu_seqlens, float beta, "
      "float threshold, float scale, bool use_qk_l2norm_in_kernel) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_gfx906_prefill", torch::kCUDA,
           &fused_sigmoid_gating_delta_rule_gfx906_prefill);

  ops.def(
      "fused_sigmoid_gating_delta_rule_gfx906_indexed_decode("
      "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, "
      "Tensor v, Tensor state, Tensor state_indices, float beta, "
      "float threshold, float scale, bool use_qk_l2norm_in_kernel) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_gfx906_indexed_decode", torch::kCUDA,
           &fused_sigmoid_gating_delta_rule_gfx906_indexed_decode);

  ops.def(
      "fused_sigmoid_gating_delta_rule_gfx906_indexed_decode_kv_state("
      "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, "
      "Tensor v, Tensor state, Tensor state_indices, float beta, "
      "float threshold, float scale, bool use_qk_l2norm_in_kernel) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_gfx906_indexed_decode_kv_state",
           torch::kCUDA,
           &fused_sigmoid_gating_delta_rule_gfx906_indexed_decode_kv_state);

  ops.def(
      "fused_sigmoid_gating_delta_rule_gfx906_mtp_update("
      "Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, Tensor q, Tensor k, "
      "Tensor v, Tensor state, Tensor state_indices, Tensor cu_seqlens, "
      "Tensor num_accepted_tokens, float beta, float threshold, float scale, "
      "bool use_qk_l2norm_in_kernel) -> Tensor");
  ops.impl("fused_sigmoid_gating_delta_rule_gfx906_mtp_update", torch::kCUDA,
           &fused_sigmoid_gating_delta_rule_gfx906_mtp_update);

  ops.def(
      "fused_recurrent_gated_delta_rule_gfx906_packed_decode("
      "Tensor mixed_qkv, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state, Tensor out, Tensor state_indices, float scale, "
      "bool use_qk_l2norm_in_kernel, bool use_tiled_qk_head_mapping, "
      "bool use_transposed_state) -> Tensor");
  ops.impl("fused_recurrent_gated_delta_rule_gfx906_packed_decode", torch::kCUDA,
           &fused_recurrent_gated_delta_rule_gfx906_packed_decode);

  ops.def(
      "causal_conv1d_recurrent_gated_delta_rule_gfx906_packed_decode("
      "Tensor mixed_qkv, Tensor conv_state, Tensor conv_weight, "
      "Tensor? conv_bias, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state, Tensor out, Tensor state_indices, int pad_slot_id, "
      "float scale, bool silu_activation, bool use_qk_l2norm_in_kernel, "
      "bool use_tiled_qk_head_mapping, bool use_transposed_state) -> Tensor");
  ops.impl(
      "causal_conv1d_recurrent_gated_delta_rule_gfx906_packed_decode",
      torch::kCUDA,
      &causal_conv1d_recurrent_gated_delta_rule_gfx906_packed_decode);

  ops.def(
      "causal_conv1d_recurrent_gated_delta_rule_gfx906_ratio2_packed_decode("
      "Tensor mixed_qkv, Tensor conv_state, Tensor conv_weight, "
      "Tensor? conv_bias, Tensor a, Tensor b, Tensor A_log, Tensor dt_bias, "
      "Tensor state, Tensor out, Tensor state_indices, int pad_slot_id, "
      "float scale, bool silu_activation, bool use_qk_l2norm_in_kernel, "
      "bool use_tiled_qk_head_mapping, bool use_transposed_state) -> Tensor");
  ops.impl(
      "causal_conv1d_recurrent_gated_delta_rule_gfx906_ratio2_packed_decode",
      torch::kCUDA,
      &causal_conv1d_recurrent_gated_delta_rule_gfx906_ratio2_packed_decode);
}
TORCH_LIBRARY_FRAGMENT(_C_cache_ops, cache_ops) {
  cache_ops.def(
      "copy_blocks(Tensor(a!)[] key_caches, Tensor[](b!) value_caches, "
      "Tensor block_mapping) -> ()");
  cache_ops.impl("copy_blocks", torch::kCUDA, &copy_blocks);

  cache_ops.def(
      "copy_blocks_mla(Tensor(a!)[] kv_caches, Tensor block_mapping) -> ()");
  cache_ops.impl("copy_blocks_mla", torch::kCUDA, &copy_blocks_mla);
}

TORCH_LIBRARY_FRAGMENT(_rocm_C, rocm_ops) {
  rocm_ops.def(
      "qwen4exp_hc_mix(Tensor residual, Tensor? block, Tensor? injection, "
      "Tensor norm, Tensor down, Tensor up, float eps, int hc_count=4) "
      "-> (Tensor, Tensor, Tensor)");
  rocm_ops.impl("qwen4exp_hc_mix", torch::kCUDA, &qwen4exp_hc_mix);
  rocm_ops.def("gfx906_gemv(Tensor x, Tensor weight) -> Tensor");
  rocm_ops.impl("gfx906_gemv", torch::kCUDA, &gfx906_gemv);
  rocm_ops.def("gfx906_gdn_q8_unpack(Tensor weight) -> Tensor");
  rocm_ops.impl("gfx906_gdn_q8_unpack", torch::kCUDA, &gfx906_gdn_q8_unpack);
  rocm_ops.def(
      "qsa_fp16_prefill_gfx906(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor indices, Tensor block_table, Tensor token_to_req, Tensor! out, "
      "Tensor? query_positions=None, Tensor? window_bounds=None, "
      "Tensor? window_state=None) -> ()");
  rocm_ops.impl("qsa_fp16_prefill_gfx906", torch::kCUDA,
                &qsa_fp16_prefill_gfx906);
}
