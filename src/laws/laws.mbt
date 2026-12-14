// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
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
