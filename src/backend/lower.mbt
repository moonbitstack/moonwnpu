// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Composite LLM operator decomposition lowering higher-order `moonggml` nodes
// (`Silu`, `SwiGlu`, `RmsNorm`) into primitive WebNN `GraphBuilder` ops.

///|
/// Decomposes `silu(x) = x * sigmoid(x)` into primitive WebNN ops.
fn lower_silu(
  builder : @moonwnpu.GraphBuilder,
  x : @moonwnpu.Operand,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let sig = builder.sigmoid(x)
  builder.mul(x, sig) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
/// Decomposes `swiglu(x, gate) = silu(x) * gate` into primitive WebNN ops.
fn lower_swiglu(
  builder : @moonwnpu.GraphBuilder,
  x : @moonwnpu.Operand,
  gate : @moonwnpu.Operand,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let s = lower_silu(builder, x)
  builder.mul(s, gate) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
/// Decomposes `rms_norm(x, eps) = x / sqrt(mean(x^2) + eps)` into primitive
/// WebNN ops (`mul` -> `reduce_sum` -> `scale` -> `add(eps)` -> `sqrt` -> `div`).
fn lower_rms_norm(
  builder : @moonwnpu.GraphBuilder,
  x : @moonwnpu.Operand,
  eps : Float,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let shape = x.shape()
  let last_dim = shape[shape.length() - 1]
  let sq = builder.mul(x, x) catch {
    err => raise @tensor.Refused(err.message())
  }
  let sum_sq = builder.reduce_sum(sq, axis=-1) catch {
    err => raise @tensor.Refused(err.message())
  }
  let keep_shape = shape.copy()
  keep_shape[keep_shape.length() - 1] = 1
  let mean_sq_sum = builder.reshape(sum_sq, new_shape=keep_shape) catch {
    err => raise @tensor.Refused(err.message())
  }
  let mean_sq = builder.scale(
    mean_sq_sum,
    scale=1.0F / Float::from_int(last_dim),
  )
  let f = eps.reinterpret_as_int()
  let eps_raw = Bytes::from_array([
    (f & 0xFF).to_byte(),
    ((f >> 8) & 0xFF).to_byte(),
    ((f >> 16) & 0xFF).to_byte(),
    ((f >> 24) & 0xFF).to_byte(),
  ])
  let eps_const = builder.constant(
    @moonwnpu.OperandDescriptor::new(
      data_type=@moonwnpu.Float32,
      shape=Array::make(shape.length(), 1),
    ),
    eps_raw,
  ) catch {
    err => raise @tensor.Refused(err.message())
  }
  let denom = builder.add(mean_sq, eps_const) catch {
    err => raise @tensor.Refused(err.message())
  }
  let r = builder.sqrt(denom)
  builder.div(x, r) catch {
    err => raise @tensor.Refused(err.message())
  }
}
