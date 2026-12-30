// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

// Composite LLM operator decomposition lowering higher-order `moonggml` nodes
// into primitive WebNN `GraphBuilder` ops.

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
/// Decomposes `rms_norm(x, eps) = x / sqrt(mean(x^2) + eps)` into primitive WebNN ops.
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

///|
/// Decompose rotary positional embedding (NeoX half-split) into WebNN `slice`/`mul`/`sub`/`add`/`concat`.
pub fn lower_rope(
  builder : @moonwnpu.GraphBuilder,
  x : @moonwnpu.Operand,
  cos_t : @moonwnpu.Operand,
  sin_t : @moonwnpu.Operand,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let shape = x.shape()
  let r = shape.length()
  let last = shape[r - 1]
  if last % 2 != 0 {
    raise @tensor.Refused("lower_rope requires even last dimension")
  }
  let half = last / 2
  let parts = builder.split(x, splits=[half, half], axis=r - 1) catch {
    err => raise @tensor.Refused(err.message())
  }
  let (x0, x1) = (parts[0], parts[1])
  let y0 = try {
    let a = builder.mul(x0, cos_t)
    let b = builder.mul(x1, sin_t)
    builder.sub(a, b)
  } catch {
    err => raise @tensor.Refused(err.message())
  }
  let y1 = try {
    let a = builder.mul(x0, sin_t)
    let b = builder.mul(x1, cos_t)
    builder.add(a, b)
  } catch {
    err => raise @tensor.Refused(err.message())
  }
  builder.concat([y0, y1], axis=r - 1) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
/// Decompose grouped-query attention `softmax(Q @ K^T * scale) @ V` into primitive WebNN ops.
pub fn lower_gqa(
  builder : @moonwnpu.GraphBuilder,
  q : @moonwnpu.Operand,
  k : @moonwnpu.Operand,
  v : @moonwnpu.Operand,
  scale : Float,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let rk = k.shape().length()
  let perm = swap_last_two_perm(rk)
  let kt = builder.transpose(k, permutation=perm) catch {
    err => raise @tensor.Refused(err.message())
  }
  let scores = builder.matmul(q, kt) catch {
    err => raise @tensor.Refused(err.message())
  }
  let scaled = builder.scale(scores, scale~)
  let probs = builder.softmax(scaled, axis=-1) catch {
    err => raise @tensor.Refused(err.message())
  }
  builder.matmul(probs, v) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
/// Decompose quantized `Q4`/`Int4` weight matrix multiplication as `dequantize_tensor + matmul`.
pub fn lower_q4_mulmat(
  builder : @moonwnpu.GraphBuilder,
  x : @moonwnpu.Operand,
  w_q : @moonwnpu.Operand,
  scale : @moonwnpu.Operand,
  zero_point? : @moonwnpu.Operand,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let w_fp = builder.dequantize_tensor(w_q, scale, zero_point?) catch {
    err => raise @tensor.Refused(err.message())
  }
  builder.matmul(x, w_fp) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
fn lower_node(
  builder : @moonwnpu.GraphBuilder,
  node : @graph.Node,
  get_in : (@tensor.Tensor) -> @moonwnpu.Operand raise @tensor.Refused,
) -> @moonwnpu.Operand raise @tensor.Refused {
  let (src, dst) = (node.src(), node.dst())
  match node.op() {
    @graph.Add => {
      let a = get_in(src[0])
      let b = get_in(src[1])
      builder.add(a, b) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Sub => {
      let a = get_in(src[0])
      let b = get_in(src[1])
      builder.sub(a, b) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Mul => {
      let a = get_in(src[0])
      let b = get_in(src[1])
      builder.mul(a, b) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Div => {
      let a = get_in(src[0])
      let b = get_in(src[1])
      builder.div(a, b) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Scale(s) => builder.scale(get_in(src[0]), scale=s)
    @graph.Relu => builder.relu(get_in(src[0]))
    @graph.Gelu => builder.gelu(get_in(src[0]))
    @graph.Silu => lower_silu(builder, get_in(src[0]))
    @graph.SwiGlu => lower_swiglu(builder, get_in(src[0]), get_in(src[1]))
    @graph.RmsNorm(eps) => lower_rms_norm(builder, get_in(src[0]), eps)
    @graph.Tanh => builder.tanh(get_in(src[0]))
    @graph.Exp => builder.exp(get_in(src[0]))
    @graph.Log => builder.log(get_in(src[0]))
    @graph.Neg => builder.neg(get_in(src[0]))
    @graph.Sqrt => builder.sqrt(get_in(src[0]))
    @graph.MulMat => {
      let (a, b) = (get_in(src[0]), get_in(src[1]))
      let perm = swap_last_two_perm(a.shape().length())
      let at = builder.transpose(a, permutation=perm) catch {
        err => raise @tensor.Refused(err.message())
      }
      builder.matmul(b, at) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Norm(eps) => {
      let a = get_in(src[0])
      builder.layer_normalization(a, epsilon=eps) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.SoftMax(scale) => {
      let a = get_in(src[0])
      let scaled = if scale == 1.0F { a } else { builder.scale(a, scale~) }
      builder.softmax(scaled, axis=-1) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Sum(axis) => {
      let a = get_in(src[0])
      let ax = if axis < 0 { 0 } else { a.shape().length() - 1 - axis }
      let reduced = builder.reduce_sum(a, axis=ax) catch {
        err => raise @tensor.Refused(err.message())
      }
      builder.reshape(reduced, new_shape=row_major_shape(dst)) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Transpose => {
      let a = get_in(src[0])
      builder.transpose(a, permutation=swap_last_two_perm(a.shape().length())) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Permute(axes) => {
      let a = get_in(src[0])
      let r = axes.length()
      let perm = Array::make(r, 0)
      for i in 0..<r {
        perm[r - 1 - i] = r - 1 - axes[i]
      }
      builder.transpose(a, permutation=perm) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    @graph.Reshape(_) | @graph.View(_) | @graph.Cpy | @graph.Cont => {
      let a = get_in(src[0])
      builder.reshape(a, new_shape=row_major_shape(dst)) catch {
        err => raise @tensor.Refused(err.message())
      }
    }
    op => raise @tensor.Refused("unsupported op in WnpuBackend::compute: \{op}")
  }
}
