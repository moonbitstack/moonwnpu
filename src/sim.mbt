// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Deterministic Float32 reference driver with device-resident byte storage.
pub struct RefNpuDriver {
  driver_name : String
  is_available : Bool
  op_limits : OpSupportLimits
  store : Map[Int32, Bytes]
}

///|
/// Create a reference driver with a name, availability flag and operator limits.
pub fn RefNpuDriver::new(
  name~ : String = "ref-npu",
  available~ : Bool = true,
  limits~ : OpSupportLimits = OpSupportLimits::default_limits(),
) -> RefNpuDriver {
  {
    driver_name: name,
    is_available: available,
    op_limits: limits,
    store: Map([]),
  }
}

///|
/// Create an unavailable reference driver, useful for exercising fallback paths.
pub fn RefNpuDriver::unavailable(
  name~ : String = "ref-npu-unavailable",
) -> RefNpuDriver {
  {
    driver_name: name,
    is_available: false,
    op_limits: OpSupportLimits::default_limits(),
    store: Map([]),
  }
}

///|
fn eval_binary(
  op : OpKind,
  a : Array[Float],
  sa : Array[Int32],
  b : Array[Float],
  sb : Array[Int32],
  so : Array[Int32],
) -> Array[Float] {
  let n = shape_elements(so)
  Array::makei(n, fn(i) {
    let va = a[broadcast_index(i, so, sa)]
    let vb = b[broadcast_index(i, so, sb)]
    match op {
      Add => va + vb
      Sub => va - vb
      Mul => va * vb
      Div => va / vb
      _ => 0.0F
    }
  })
}

///|
fn eval_unary(op : OpKind, a : Array[Float]) -> Array[Float] {
  let c = 0.7978845608028654
  Array::makei(a.length(), fn(i) {
    let v = a[i]
    let d = v.to_double()
    match op {
      Relu => if v > 0.0F { v } else { 0.0F }
      Gelu =>
        Float::from_double(
          0.5 * d * (1.0 + @math.tanh(c * (d + 0.044715 * d * d * d))),
        )
      Tanh => Float::from_double(@math.tanh(d))
      Sigmoid => Float::from_double(1.0 / (1.0 + @math.exp(-d)))
      Exp => Float::from_double(@math.exp(d))
      Log => Float::from_double(@math.ln(d))
      Neg => -v
      Sqrt => Float::from_double(d.sqrt())
      Scale(s) => v * s
      Clamp(lo, hi) => if v < lo { lo } else if v > hi { hi } else { v }
      Elu(alpha) =>
        if v > 0.0F {
          v
        } else {
          Float::from_double(alpha.to_double() * (@math.exp(d) - 1.0))
        }
      LeakyRelu(alpha) => if v >= 0.0F { v } else { v * alpha }
      HardSigmoid(alpha, beta) => {
        let t = v * alpha + beta
        if t < 0.0F {
          0.0F
        } else if t > 1.0F {
          1.0F
        } else {
          t
        }
      }
      HardSwish => {
        let t = (v + 3.0F) / 6.0F
        let h = if t < 0.0F { 0.0F } else if t > 1.0F { 1.0F } else { t }
        v * h
      }
      Softplus => Float::from_double(@math.ln(1.0 + @math.exp(d)))
      _ => v
    }
  })
}

///|
fn eval_matmul(
  a : Array[Float],
  sa : Array[Int32],
  b : Array[Float],
  sb : Array[Int32],
) -> Array[Float] raise Refused {
  let ra = sa.length()
  let rb = sb.length()
  if ra < 2 || rb < 2 {
    raise Refused("matmul requires rank >= 2")
  }
  let m = sa[ra - 2]
  let k = sa[ra - 1]
  let kb = sb[rb - 2]
  let n = sb[rb - 1]
  if k != kb {
    raise Refused("matmul inner dimension mismatch: \{k} != \{kb}")
  }
  let batch_a = sa[:ra - 2].to_owned()
  let batch_b = sb[:rb - 2].to_owned()
  let batch_out = broadcast_shape(batch_a, batch_b)
  let batches = shape_elements(batch_out)
  let out = Array::make(batches * m * n, 0.0F)
  for bi in 0..<batches {
    let ba = if batch_a.is_empty() {
      0
    } else {
      broadcast_index(bi, batch_out, batch_a)
    }
    let bb = if batch_b.is_empty() {
      0
    } else {
      broadcast_index(bi, batch_out, batch_b)
    }
    let (base_a, base_b, base_o) = (ba * m * k, bb * k * n, bi * m * n)
    for r in 0..<m {
      for c in 0..<n {
        let mut acc = 0.0
        for p in 0..<k {
          acc = acc +
            a[base_a + r * k + p].to_double() *
            b[base_b + p * n + c].to_double()
        }
        out[base_o + r * n + c] = Float::from_double(acc)
      }
    }
  }
  out
}

///|
fn eval_softmax(
  a : Array[Float],
  shape : Array[Int32],
  axis : Int32,
) -> Array[Float] raise Refused {
  let ax = norm_axis(shape.length(), axis)
  let mut outer = 1
  let mut inner = 1
  for i in 0..<ax {
    outer = outer * shape[i]
  }
  let dim = shape[ax]
  for i in (ax + 1)..<shape.length() {
    inner = inner * shape[i]
  }
  let out = Array::make(a.length(), 0.0F)
  for o in 0..<outer {
    for in_i in 0..<inner {
      let mut max_v = a[o * dim * inner + in_i]
      for d in 1..<dim {
        let v = a[(o * dim + d) * inner + in_i]
        if v > max_v {
          max_v = v
        }
      }
      let mut sum_e = 0.0
      let exps = Array::make(dim, 0.0)
      for d in 0..<dim {
        let e = @math.exp((a[(o * dim + d) * inner + in_i] - max_v).to_double())
        exps[d] = e
        sum_e = sum_e + e
      }
      for d in 0..<dim {
        out[(o * dim + d) * inner + in_i] = Float::from_double(exps[d] / sum_e)
      }
    }
  }
  out
}

///|
fn eval_layer_norm(
  a : Array[Float],
  shape : Array[Int32],
  eps : Float,
) -> Array[Float] raise Refused {
  if shape.is_empty() {
    raise Refused("layerNormalization requires rank >= 1")
  }
  let dim = shape[shape.length() - 1]
  if dim <= 0 {
    raise Refused("layerNormalization requires positive last dim")
  }
  let rows = a.length() / dim
  let out = Array::make(a.length(), 0.0F)
  for r in 0..<rows {
    let base = r * dim
    let mut mean = 0.0
    for c in 0..<dim {
      mean = mean + a[base + c].to_double()
    }
    mean = mean / dim.to_double()
    let mut var_acc = 0.0
    for c in 0..<dim {
      let diff = a[base + c].to_double() - mean
      var_acc = var_acc + diff * diff
    }
    let inv_std = 1.0 / (var_acc / dim.to_double() + eps.to_double()).sqrt()
    for c in 0..<dim {
      out[base + c] = Float::from_double(
        (a[base + c].to_double() - mean) * inv_std,
      )
    }
  }
  out
}

///|
fn eval_transpose(
  a : Array[Float],
  in_shape : Array[Int32],
  perm : Array[Int32],
) -> Array[Float] raise Refused {
  let r = in_shape.length()
  if perm.length() != r {
    raise Refused("transpose perm length mismatch")
  }
  let out_shape = Array::makei(r, fn(i) { in_shape[perm[i]] })
  let in_st = row_strides(in_shape)
  let out_st = row_strides(out_shape)
  Array::makei(a.length(), fn(flat) {
    let mut rem = flat
    let mut src = 0
    for i in 0..<r {
      let c = rem / out_st[i]
      rem = rem % out_st[i]
      src = src + c * in_st[perm[i]]
    }
    a[src]
  })
}
