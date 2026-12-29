// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <torch/all.h>

void paged_attention_v1(
    torch::Tensor& out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride, const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step);

void paged_attention_v2(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const int64_t tp_rank,
    const int64_t blocksparse_local_blocks,
    const int64_t blocksparse_vert_stride, const int64_t blocksparse_block_size,
    const int64_t blocksparse_head_sliding_step);

torch::Tensor rms_norm_gated_gfx906(torch::Tensor input, torch::Tensor weight,
                                    torch::Tensor gate, double epsilon,
                                    bool norm_before_gate, bool sigmoid_gate);

torch::Tensor gemma_rms_norm_gfx906(torch::Tensor input, torch::Tensor weight,
                                    double epsilon);

std::vector<torch::Tensor> gemma_fused_add_rms_norm_gfx906(
    torch::Tensor input, torch::Tensor residual, torch::Tensor weight,
    double epsilon);

void scalar_sigmoid_mul(torch::Tensor& out, torch::Tensor& input,
                        torch::Tensor& gate);

void shared_expert_gate_mul(torch::Tensor& out, torch::Tensor& input,
                            torch::Tensor& weight);

void shared_expert_gate_add(torch::Tensor& routed_out, torch::Tensor& shared_out,
                            torch::Tensor& input, torch::Tensor& weight);

// gfx906 handwritten prefill attention scan (see
// csrc/attention/gfx906_prefill_attn.cu): writes the fp32 split-KV segment
// workspace for the gated single-sequence shape; the segment reduction
// stays in the Triton reduce_segments kernel.
void gfx906_prefill_attn_scan(torch::Tensor q, torch::Tensor key_cache,
                              torch::Tensor value_cache,
                              torch::Tensor block_table,
                              torch::Tensor seq_lens,
                              torch::Tensor segm_output,
                              torch::Tensor segm_max,
                              torch::Tensor segm_expsum, double scale,
                              int64_t q_len, int64_t bs, int64_t k_s0,
                              int64_t k_s1, int64_t k_s2, int64_t v_s0,
                              int64_t v_s1, int64_t v_s2, torch::Tensor dbg);

// gfx906 handwritten speculative-decode attention scan (see
// csrc/attention/gfx906_prefill_attn.cu): same segment-workspace contract
// for the single-sequence one-token-per-block spec shape; the reduction
// stays in the Triton reduce_segments kernel.
void gfx906_spec_attn_scan(torch::Tensor q, torch::Tensor key_cache,
                           torch::Tensor value_cache, torch::Tensor block_table,
                           torch::Tensor seq_lens, torch::Tensor segm_output,
                           torch::Tensor segm_max, torch::Tensor segm_expsum,
                           double scale, int64_t q_len, int64_t nseg, int64_t bs,
                           int64_t k_s0, int64_t k_s1, int64_t k_s2,
                           int64_t v_s0, int64_t v_s1, int64_t v_s2,
                           torch::Tensor dbg);

torch::Tensor ggml_dequantize(torch::Tensor W, int64_t type, int64_t m,
                              int64_t n,
                              std::optional<at::ScalarType> const& dtype);
torch::Tensor ggml_planar_pack_q6_k(torch::Tensor W, int64_t row, int64_t col);
torch::Tensor ggml_planar_pack(torch::Tensor W, int64_t type, int64_t row,
                               int64_t col);

torch::Tensor ggml_repack_iq4_xs_to_q8_0(torch::Tensor W, int64_t row,
                                         int64_t col);

torch::Tensor ggml_mul_mat_vec_a8(torch::Tensor W, torch::Tensor X,
                                  int64_t type, int64_t row);

torch::Tensor ggml_quantize_row_q8_1(torch::Tensor X);

#ifdef USE_ROCM
std::vector<torch::Tensor> ggml_mul_mat_vec_a8_q8_0_group(
    at::TensorList weights, torch::Tensor X);
#endif
void ggml_quantize_row_q8_1_out(torch::Tensor X, torch::Tensor quant_X);

torch::Tensor ggml_silu_and_mul_quantize_row_q8_1(torch::Tensor X);
void ggml_silu_and_mul_quantize_row_q8_1_out(torch::Tensor X,
                                             torch::Tensor quant_X);

torch::Tensor ggml_sigmoid_and_mul_quantize_row_q8_1(torch::Tensor X,
                                                     torch::Tensor gate);
void ggml_sigmoid_and_mul_quantize_row_q8_1_out(torch::Tensor X,
                                                torch::Tensor gate,
                                                torch::Tensor quant_X);

torch::Tensor ggml_rms_norm_gated_quantize_row_q8_1(
    torch::Tensor X, torch::Tensor weight, torch::Tensor gate, double epsilon,
    bool norm_before_gate);
void ggml_rms_norm_gated_quantize_row_q8_1_out(
    torch::Tensor X, torch::Tensor weight, torch::Tensor gate,
    torch::Tensor quant_X, double epsilon, bool norm_before_gate);

torch::Tensor ggml_mul_mat_vec_q8(torch::Tensor W, torch::Tensor quant_X,
                                  int64_t type, int64_t row, int64_t col,
                                  at::ScalarType dtype);
void ggml_mul_mat_vec_q8_out(torch::Tensor W, torch::Tensor quant_X,
                             torch::Tensor Y, int64_t type, int64_t row,
                             int64_t col);

torch::Tensor ggml_mul_mat_vec_q8_0_fast(torch::Tensor W,
                                         torch::Tensor quant_X, int64_t row,
                                         int64_t col, at::ScalarType dtype);

torch::Tensor ggml_mul_mat_vec_a8_sharded(std::vector<torch::Tensor> W,
                                          torch::Tensor X,
                                          std::vector<int64_t> types);

torch::Tensor ggml_mul_mat_vec_q8_sharded(std::vector<torch::Tensor> W,
                                          torch::Tensor quant_X,
                                          std::vector<int64_t> types,
                                          int64_t col, at::ScalarType dtype);
void ggml_mul_mat_vec_q8_sharded_out(std::vector<torch::Tensor> W,
                                     torch::Tensor quant_X,
                                     torch::Tensor Y,
                                     std::vector<int64_t> types, int64_t col);

torch::Tensor ggml_mul_mat_vec_q8_grouped_same_type(
    std::vector<torch::Tensor> W, torch::Tensor quant_X, int64_t type,
    int64_t col, at::ScalarType dtype);
void ggml_mul_mat_vec_q8_grouped_same_type_out(
    std::vector<torch::Tensor> W, torch::Tensor quant_X, torch::Tensor Y,
    int64_t type, int64_t col);

torch::Tensor ggml_mul_mat_vec_q8_qkv3(torch::Tensor W0, torch::Tensor W1,
                                       torch::Tensor W2,
                                       torch::Tensor quant_X, int64_t type01,
                                       int64_t col, at::ScalarType dtype);

torch::Tensor ggml_mul_mat_a8(torch::Tensor W, torch::Tensor X, int64_t type,
                              int64_t row);

torch::Tensor ggml_moe_a8(torch::Tensor X, torch::Tensor W,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded, int64_t type,
                          int64_t row, int64_t top_k, int64_t tokens,
                          int64_t block_size, bool fused_silu,
                          std::optional<torch::Tensor> quant_x);
void ggml_moe_a8_out(torch::Tensor X, torch::Tensor W,
                     torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
                     torch::Tensor num_tokens_post_padded, torch::Tensor Y,
                     int64_t type, int64_t row, int64_t top_k, int64_t tokens,
                     int64_t block_size, bool fused_silu,
                     std::optional<torch::Tensor> quant_x);

torch::Tensor ggml_moe_a8_vec(torch::Tensor X, torch::Tensor W,
                              torch::Tensor topk_ids, int64_t top_k,
                              int64_t type, int64_t row, int64_t tokens);
torch::Tensor ggml_silu_and_mul_mat_vec_a8(
    torch::Tensor W, torch::Tensor X, int64_t type, int64_t row);
torch::Tensor ggml_moe_decode_silu(
    torch::Tensor X, torch::Tensor W1, torch::Tensor W2,
    torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t w1_type,
    int64_t w2_type, std::optional<torch::Tensor> pointers1,
    std::optional<torch::Tensor> pointers2, bool group_by_expert);
void ggml_moe_a8_vec_out(torch::Tensor X, torch::Tensor W,
                         torch::Tensor topk_ids, torch::Tensor output,
                         torch::Tensor quant_X, int64_t top_k, int64_t type,
                         int64_t row, int64_t tokens);

torch::Tensor ggml_moe_q8_vec_indirect(
    torch::Tensor quant_X, torch::Tensor expert_ptrs, torch::Tensor topk_ids,
    int64_t type, int64_t row, int64_t tokens, int64_t col, at::ScalarType dtype);

torch::Tensor ggml_moe_q8_vec(torch::Tensor quant_X, torch::Tensor W,
                              torch::Tensor topk_ids, int64_t top_k,
                              int64_t type, int64_t row, int64_t tokens,
                              int64_t col, at::ScalarType dtype);

torch::Tensor ggml_moe_q8_vec_weighted_sum(
    torch::Tensor quant_X, torch::Tensor W, torch::Tensor topk_ids,
    torch::Tensor topk_weights, int64_t top_k, int64_t type, int64_t row,
    int64_t tokens, int64_t col, at::ScalarType dtype);
void ggml_moe_q8_vec_weighted_sum_out(
    torch::Tensor quant_X, torch::Tensor W, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor output, int64_t top_k,
    int64_t type, int64_t row, int64_t tokens, int64_t col);

void ggml_moe_a8_vec_silu_q8_weighted_sum_out(
    torch::Tensor X, torch::Tensor W1, torch::Tensor W2,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w1_output, torch::Tensor quant_X,
    torch::Tensor quant_w1_output, torch::Tensor output, int64_t top_k,
    int64_t w1_type, int64_t w2_type, int64_t w1_row, int64_t w2_row,
    int64_t tokens);

int64_t ggml_moe_get_block_size(int64_t type);

torch::Tensor causal_conv1d_gfx906_decode_update(
    torch::Tensor x, torch::Tensor conv_state, torch::Tensor weight,
    std::optional<torch::Tensor> bias,
    std::optional<torch::Tensor> conv_state_indices, int64_t pad_slot_id,
    bool silu_activation);

torch::Tensor causal_conv1d_gfx906_mtp_update(
    torch::Tensor x, torch::Tensor conv_state, torch::Tensor weight,
    std::optional<torch::Tensor> bias, torch::Tensor state_indices,
    torch::Tensor cu_seqlens, torch::Tensor num_accepted_tokens,
    int64_t pad_slot_id, bool silu_activation);

torch::Tensor fused_sigmoid_gating_delta_rule_gfx906_decode(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor b, torch::Tensor dt_bias,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor state,
    double beta, double threshold, double scale,
    bool use_qk_l2norm_in_kernel);

torch::Tensor fused_sigmoid_gating_delta_rule_gfx906_prefill(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor b, torch::Tensor dt_bias,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor state,
    torch::Tensor cu_seqlens, double beta, double threshold, double scale,
    bool use_qk_l2norm_in_kernel);

torch::Tensor fused_sigmoid_gating_delta_rule_gfx906_indexed_decode(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor b, torch::Tensor dt_bias,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor state,
    torch::Tensor state_indices, double beta, double threshold, double scale,
    bool use_qk_l2norm_in_kernel);

torch::Tensor fused_sigmoid_gating_delta_rule_gfx906_indexed_decode_kv_state(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor b, torch::Tensor dt_bias,
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor state,
    torch::Tensor state_indices, double beta, double threshold, double scale,
    bool use_qk_l2norm_in_kernel);

torch::Tensor fused_sigmoid_gating_delta_rule_gfx906_mtp_update(
    torch::Tensor A_log, torch::Tensor a, torch::Tensor b,
    torch::Tensor dt_bias, torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor state, torch::Tensor state_indices,
    torch::Tensor cu_seqlens, torch::Tensor num_accepted_tokens, double beta,
    double threshold, double scale, bool use_qk_l2norm_in_kernel);

torch::Tensor fused_recurrent_gated_delta_rule_gfx906_packed_decode(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor state,
    torch::Tensor out, torch::Tensor state_indices, double scale,
    bool use_qk_l2norm_in_kernel, bool use_tiled_qk_head_mapping,
    bool use_transposed_state);

torch::Tensor causal_conv1d_recurrent_gated_delta_rule_gfx906_packed_decode(
    torch::Tensor mixed_qkv, torch::Tensor conv_state,
    torch::Tensor conv_weight, std::optional<torch::Tensor> conv_bias,
    torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor state, torch::Tensor out,
    torch::Tensor state_indices, int64_t pad_slot_id, double scale,
    bool silu_activation, bool use_qk_l2norm_in_kernel,
    bool use_tiled_qk_head_mapping, bool use_transposed_state);

torch::Tensor
causal_conv1d_recurrent_gated_delta_rule_gfx906_ratio2_packed_decode(
    torch::Tensor mixed_qkv, torch::Tensor conv_state,
    torch::Tensor conv_weight, std::optional<torch::Tensor> conv_bias,
    torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor state, torch::Tensor out,
    torch::Tensor state_indices, int64_t pad_slot_id, double scale,
    bool silu_activation, bool use_qk_l2norm_in_kernel,
    bool use_tiled_qk_head_mapping, bool use_transposed_state);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4exp_hc_mix(
    torch::Tensor residual, std::optional<torch::Tensor> block,
    std::optional<torch::Tensor> injection, torch::Tensor norm,
    torch::Tensor down, torch::Tensor up, double eps, int64_t hc_count);

torch::Tensor gfx906_gemv(const at::Tensor& x, const at::Tensor& weight);

torch::Tensor gfx906_gdn_q8_unpack(const at::Tensor& weight);

void qsa_fp16_prefill_gfx906(
    const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    const at::Tensor& indices, const at::Tensor& block_table,
    const at::Tensor& token_to_req, at::Tensor& out,
    const std::optional<at::Tensor>& query_positions,
    const std::optional<at::Tensor>& window_bounds,
    const std::optional<at::Tensor>& window_state);
