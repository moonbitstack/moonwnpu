// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Proved law: a positive element count times an element width of one to eight bytes yields a byte length within the same bounds.
pub fn tensor_byte_length_positive(
  elements : Int32,
  elem_bytes : Int32,
) -> Int32 where {
  proof_require: elements > 0 &&
  elements <= 1000000 &&
  elem_bytes >= 1 &&
  elem_bytes <= 8,
  proof_ensure: res => res >= elements && res <= elements * 8,
} {
  elements * elem_bytes
}

///|
/// Proved law: a valid `m x k` by `k x n` matmul produces `m * n` positive elements.
pub fn matmul_output_shape_conserves(
  m : Int32,
  k_a : Int32,
  k_b : Int32,
  n : Int32,
) -> Int32 where {
  proof_require: m > 0 &&
  n > 0 &&
  k_a > 0 &&
  k_a == k_b &&
  m <= 4096 &&
  n <= 4096,
  proof_ensure: res => res == m * n && res > 0,
} {
  m * n
}

///|
/// Proved law: an unavailable driver or lost context never supports an operator.
pub fn unavailable_fallback_zero_offload(
  driver_available : Bool,
  context_lost : Bool,
  op_supported_when_ready : Bool,
) -> Bool where {
  proof_require: !driver_available || context_lost,
  proof_ensure: res => !res,
} {
  if !driver_available || context_lost {
    false
  } else {
    op_supported_when_ready
  }
}

///|
/// Proved law: export is permitted only for exportable, non-exported, non-destroyed tensors.
pub fn export_flag_exclusive(
  exportable : Bool,
  already_exported : Bool,
  destroyed : Bool,
) -> Bool where {
  proof_require: !exportable || already_exported || destroyed,
  proof_ensure: res => !res,
} {
  exportable && !already_exported && !destroyed
}

///|
/// Proved law: sub-byte `Int4`/`Uint4` packing uses ceiling division `(n + 1) / 2` and stays positive.
pub fn int4_byte_length_ceil(
  elements : Int32,
) -> Int32 where {
  proof_require: elements > 0 && elements <= 100000000,
  proof_ensure: res => res > 0 && res * 2 >= elements && res * 2 <= elements + 1,
} {
  (elements + 1) / 2
}

///|
/// Proved law: a valid `conv2d` spatial configuration always yields a positive output extent.
pub fn conv2d_output_dim_positive(
  in_size : Int32,
  kernel : Int32,
  stride : Int32,
  pad_sum : Int32,
) -> Int32 where {
  proof_require: in_size > 0 &&
  kernel > 0 &&
  stride > 0 &&
  pad_sum >= 0 &&
  in_size <= 65536 &&
  pad_sum <= 65536 &&
  in_size + pad_sum >= kernel,
  proof_ensure: res => res >= 1,
} {
  (in_size + pad_sum - kernel) / stride + 1
}

///|
/// Proved law: a valid `pool2d` spatial configuration always yields a positive output extent.
pub fn pool2d_output_dim_positive(
  in_size : Int32,
  window : Int32,
  stride : Int32,
  pad_sum : Int32,
) -> Int32 where {
  proof_require: in_size > 0 &&
  window > 0 &&
  stride > 0 &&
  pad_sum >= 0 &&
  in_size <= 65536 &&
  pad_sum <= 65536 &&
  in_size + pad_sum >= window,
  proof_ensure: res => res >= 1,
} {
  (in_size + pad_sum - window) / stride + 1
}

///|
/// Proved law: partition counts conserve the total number of graph operators.
pub fn partition_cover_conserves(
  total_ops : Int32,
  npu_ops : Int32,
) -> Int32 where {
  proof_require: total_ops >= 0 && npu_ops >= 0 && npu_ops <= total_ops,
  proof_ensure: res => res >= 0 && npu_ops + res == total_ops,
} {
  total_ops - npu_ops
}

///|
/// Proved law: candidate NPU islands smaller than `min_offload_ops` are kept on fallback.
pub fn partition_min_offload_threshold(
  slice_len : Int32,
  min_offload_ops : Int32,
) -> Bool where {
  proof_require: slice_len >= 0 &&
  min_offload_ops > 0 &&
  slice_len < min_offload_ops,
  proof_ensure: res => !res,
} {
  slice_len >= min_offload_ops
}

///|
/// Proved law: zero-copy shared buffer handoff never copies host bytes.
pub fn shared_buffer_zero_host_copy(
  zero_copy : Bool,
) -> Int32 where {
  proof_require: zero_copy,
  proof_ensure: res => res == 0,
} {
  if zero_copy {
    0
  } else {
    1
  }
}

///|
/// Proved law: a shared buffer borrow is rejected when destroyed or already exported.
pub fn shared_buffer_exclusive_borrow(
  exportable : Bool,
  exported : Bool,
  destroyed : Bool,
) -> Bool where {
  proof_require: exported || destroyed,
  proof_ensure: res => !res,
} {
  exportable && !exported && !destroyed
}

///|
/// Proved law: an operator accepts a tensor rank only inside `[min_rank, max_rank]`.
pub fn op_rank_within_bounds(
  rank : Int32,
  min_rank : Int32,
  max_rank : Int32,
) -> Bool where {
  proof_require: rank < min_rank || rank > max_rank,
  proof_ensure: res => !res,
} {
  rank >= min_rank && rank <= max_rank
}
