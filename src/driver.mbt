// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open trait implemented by NPU and reference compute backends.
pub(open) trait NpuDriver {
  fn name(Self) -> String
  fn available(Self) -> Bool
  fn limits(Self) -> OpSupportLimits
  fn compile(Self, CompiledGraph) -> CompiledGraph raise Refused
  fn dispatch(Self, CompiledGraph, Map[String, MlTensor], Map[String, MlTensor]) -> Unit raise Refused
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub struct RefNpuDriver {
  driver_name : String
  is_available : Bool
  op_limits : OpSupportLimits
}

///|
/// Create a reference driver with a name, availability flag and operator limits.
pub fn RefNpuDriver::new(
  name~ : String = "ref-npu",
  available~ : Bool = true,
  limits~ : OpSupportLimits = OpSupportLimits::default_limits(),
) -> RefNpuDriver {
  { driver_name: name, is_available: available, op_limits: limits, }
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
  }
}

///|
fn row_strides(shape : Array[Int32]) -> Array[Int32] {
  let rank = shape.length()
  let strides = Array::make(rank, 1)
  let mut acc = 1
  for i = rank - 1; i >= 0; i = i - 1 {
    strides[i] = acc
    acc = acc * shape[i]
  }
  strides
}

///|
fn broadcast_shape(
  a : Array[Int32],
  b : Array[Int32],
) -> Array[Int32] raise Refused {
  let ra = a.length()
  let rb = b.length()
  let r = if ra > rb { ra } else { rb }
  let out = Array::make(r, 1)
  for i in 0..<r {
    let da = if i < r - ra { 1 } else { a[i - (r - ra)] }
    let db = if i < r - rb { 1 } else { b[i - (r - rb)] }
    if da != db && da != 1 && db != 1 {
      raise Refused("incompatible broadcast shapes: \{da} vs \{db}")
    }
    out[i] = if da > db { da } else { db }
  }
  out
}

///|
fn broadcast_index(
  flat : Int32,
  out_shape : Array[Int32],
  in_shape : Array[Int32],
) -> Int32 {
  let ro = out_shape.length()
  let ri = in_shape.length()
  if ri == 0 {
    return 0
  }
  let out_strides = row_strides(out_shape)
  let in_strides = row_strides(in_shape)
  let mut rem = flat
  let mut idx = 0
  for i in 0..<ro {
    let coord = rem / out_strides[i]
    rem = rem % out_strides[i]
    let offset = ro - ri
    if i >= offset {
      let d_in = in_shape[i - offset]
      let c_in = if d_in == 1 { 0 } else { coord }
      idx = idx + c_in * in_strides[i - offset]
    }
  }
  idx
}

///|
fn eval_binary(
  op : OpKind,
  a : Array[Float],
  sa : Array[Int32],
  b : Array[Float],
  sb : Array[Int32],
  so : Array[Int32],
) -> Array[Float] raise Refused {
  let mut n = 1
  for d in so {
    n = n * d
  }
  let out = Array::make(n, 0.0F)
  for i in 0..<n {
    let ia = broadcast_index(i, so, sa)
    let ib = broadcast_index(i, so, sb)
    let va = a[ia]
    let vb = b[ib]
    out[i] = match op {
      Add => va + vb
      Sub => va - vb
      Mul => va * vb
      Div => va / vb
      _ => raise Refused("not a binary op")
    }
  }
  out
}

///|
fn eval_unary(op : OpKind, a : Array[Float]) -> Array[Float] raise Refused {
  let out = Array::make(a.length(), 0.0F)
  let sqrt_2_over_pi = 0.7978845608028654
  for i, v in a {
    let d = v.to_double()
    out[i] = match op {
      Relu => if v > 0.0F { v } else { 0.0F }
      Gelu => {
        let inner = sqrt_2_over_pi * (d + 0.044715 * d * d * d)
        Float::from_double(0.5 * d * (1.0 + @math.tanh(inner)))
      }
      Tanh => Float::from_double(@math.tanh(d))
      Sigmoid => Float::from_double(1.0 / (1.0 + @math.exp(-d)))
      Exp => Float::from_double(@math.exp(d))
      Log => Float::from_double(@math.ln(d))
      Neg => -v
      Sqrt => Float::from_double(d.sqrt())
      Scale(s) => v * s
      _ => raise Refused("not a unary op")
    }
  }
  out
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
  let mut batches = 1
  for d in batch_out {
    batches = batches * d
  }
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
    let base_a = ba * m * k
    let base_b = bb * k * n
    let base_o = bi * m * n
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
  let r = shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("softmax axis out of bounds: \{axis}")
  }
  let mut outer = 1
  for i in 0..<ax {
    outer = outer * shape[i]
  }
  let dim = shape[ax]
  let mut inner = 1
  for i in (ax + 1)..<r {
    inner = inner * shape[i]
  }
  let out = Array::make(a.length(), 0.0F)
  for o in 0..<outer {
    for in_idx in 0..<inner {
      let mut max_v = a[(o * dim + 0) * inner + in_idx]
      for d in 1..<dim {
        let v = a[(o * dim + d) * inner + in_idx]
        if v > max_v {
          max_v = v
        }
      }
      let mut sum_e = 0.0
      let exps = Array::make(dim, 0.0)
      for d in 0..<dim {
        let e = @math.exp(
          (a[(o * dim + d) * inner + in_idx] - max_v).to_double(),
        )
        exps[d] = e
        sum_e = sum_e + e
      }
      for d in 0..<dim {
        out[(o * dim + d) * inner + in_idx] = Float::from_double(
          exps[d] / sum_e,
        )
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
  let out_shape = Array::make(r, 1)
  for i in 0..<r {
    out_shape[i] = in_shape[perm[i]]
  }
  let in_strides = row_strides(in_shape)
  let out_strides = row_strides(out_shape)
  let out = Array::make(a.length(), 0.0F)
  for flat in 0..<a.length() {
    let mut rem = flat
    let mut src_idx = 0
    for i in 0..<r {
      let coord = rem / out_strides[i]
      rem = rem % out_strides[i]
      src_idx = src_idx + coord * in_strides[perm[i]]
    }
    out[flat] = a[src_idx]
  }
  out
}

///|
fn eval_reduce_sum(
  a : Array[Float],
  shape : Array[Int32],
  axis : Int32,
) -> Array[Float] raise Refused {
  let r = shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("reduceSum axis out of bounds: \{axis}")
  }
  let mut outer = 1
  for i in 0..<ax {
    outer = outer * shape[i]
  }
  let dim = shape[ax]
  let mut inner = 1
  for i in (ax + 1)..<r {
    inner = inner * shape[i]
  }
  let out = Array::make(outer * inner, 0.0F)
  for o in 0..<outer {
    for in_idx in 0..<inner {
      let mut acc = 0.0
      for d in 0..<dim {
        acc = acc + a[(o * dim + d) * inner + in_idx].to_double()
      }
      out[o * inner + in_idx] = Float::from_double(acc)
    }
  }
  out
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub impl NpuDriver for RefNpuDriver with fn name(self) {
  self.driver_name
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub impl NpuDriver for RefNpuDriver with fn available(self) {
  self.is_available
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub impl NpuDriver for RefNpuDriver with fn limits(self) {
  self.op_limits
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub impl NpuDriver for RefNpuDriver with fn compile(self, graph) {
  if !self.is_available {
    raise Refused("driver \"\{self.driver_name}\" is unavailable")
  }
  graph
}

///|
/// Deterministic Float32 reference driver used when no hardware NPU is present.
pub impl NpuDriver for RefNpuDriver with fn dispatch(
  self,
  graph,
  inputs,
  outputs,
) {
  if !self.is_available {
    raise Refused("driver \"\{self.driver_name}\" is unavailable")
  }
  let values : Map[Int32, Array[Float]] = Map([])
  let shapes : Map[Int32, Array[Int32]] = Map([])
  for inp in graph.inputs {
    let t = match inputs.get(inp.name) {
      Some(t) => t
      None => raise Refused("missing graph input \"\{inp.name}\"")
    }
    if t.destroyed {
      raise Refused("input tensor \"\{inp.name}\" is destroyed")
    }
    if t.descriptor.data_type != Float32 {
      raise Refused("RefNpuDriver currently executes Float32 tensors")
    }
    values[inp.id] = f32_from_bytes(t.data)
    shapes[inp.id] = t.descriptor.shape.copy()
  }
  for cst in graph.constants {
    if cst.descriptor.data_type != Float32 {
      raise Refused("RefNpuDriver currently executes Float32 constants")
    }
    values[cst.id] = f32_from_bytes(cst.data)
    shapes[cst.id] = cst.descriptor.shape.copy()
  }
  for node in graph.nodes {
    let out_vals = match node.op {
      Add | Sub | Mul | Div => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        let b = values.get(node.inputs[1]).unwrap()
        let sb = shapes.get(node.inputs[1]).unwrap()
        eval_binary(node.op, a, sa, b, sb, node.descriptor.shape)
      }
      MatMul => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        let b = values.get(node.inputs[1]).unwrap()
        let sb = shapes.get(node.inputs[1]).unwrap()
        eval_matmul(a, sa, b, sb)
      }
      Relu | Gelu | Tanh | Sigmoid | Exp | Log | Neg | Sqrt | Scale(_) => {
        let a = values.get(node.inputs[0]).unwrap()
        eval_unary(node.op, a)
      }
      Softmax(axis) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        eval_softmax(a, sa, axis)
      }
      LayerNormalization(eps) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        eval_layer_norm(a, sa, eps)
      }
      Reshape(_) => values.get(node.inputs[0]).unwrap().copy()
      Transpose(perm) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        eval_transpose(a, sa, perm)
      }
      ReduceSum(axis) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        eval_reduce_sum(a, sa, axis)
      }
      Where => {
        let c = values.get(node.inputs[0]).unwrap()
        let a = values.get(node.inputs[1]).unwrap()
        let b = values.get(node.inputs[2]).unwrap()
        let n = a.length()
        Array::makei(n, fn(i) {
          let ci = if i < c.length() { c[i] } else { 0.0F }
          if ci > 0.0F {
            a[i]
          } else {
            b[i]
          }
        })
      }
      Clamp(lo, hi) => {
        let a = values.get(node.inputs[0]).unwrap()
        Array::makei(a.length(), fn(i) {
          let v = a[i]
          if v < lo {
            lo
          } else if v > hi {
            hi
          } else {
            v
          }
        })
      }
      ReduceMean(axis) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        let r = sa.length()
        let ax = if axis < 0 { r + axis } else { axis }
        let denom = Float::from_int(sa[ax])
        let sums = eval_reduce_sum(a, sa, ax)
        Array::makei(sums.length(), fn(i) { sums[i] / denom })
      }
      ReduceMax(axis) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        let r = sa.length()
        let ax = if axis < 0 { r + axis } else { axis }
        let mut outer = 1
        for i in 0..<ax {
          outer = outer * sa[i]
        }
        let dim = sa[ax]
        let mut inner = 1
        for i in (ax + 1)..<r {
          inner = inner * sa[i]
        }
        let out = Array::make(outer * inner, 0.0F)
        for o in 0..<outer {
          for in_idx in 0..<inner {
            let mut best = a[o * dim * inner + in_idx]
            for d in 1..<dim {
              let v = a[(o * dim + d) * inner + in_idx]
              if v > best {
                best = v
              }
            }
            out[o * inner + in_idx] = best
          }
        }
        out
      }
      ArgMax(axis) => {
        let a = values.get(node.inputs[0]).unwrap()
        let sa = shapes.get(node.inputs[0]).unwrap()
        let r = sa.length()
        let ax = if axis < 0 { r + axis } else { axis }
        let mut outer = 1
        for i in 0..<ax {
          outer = outer * sa[i]
        }
        let dim = sa[ax]
        let mut inner = 1
        for i in (ax + 1)..<r {
          inner = inner * sa[i]
        }
        let out = Array::make(outer * inner, 0.0F)
        for o in 0..<outer {
          for in_idx in 0..<inner {
            let mut best = a[o * dim * inner + in_idx]
            let mut best_i = 0
            for d in 1..<dim {
              let v = a[(o * dim + d) * inner + in_idx]
              if v > best {
                best = v
                best_i = d
              }
            }
            out[o * inner + in_idx] = Float::reinterpret_from_int(best_i)
          }
        }
        out
      }
      QuantizeLinear(scale, zp) => {
        let a = values.get(node.inputs[0]).unwrap()
        let zpf = Float::from_int(zp)
        Array::makei(a.length(), fn(i) {
          let q = (a[i] / scale).round() + zpf
          if q < -128.0F {
            -128.0F
          } else if q > 127.0F {
            127.0F
          } else {
            q
          }
        })
      }
      DequantizeLinear(scale, zp) => {
        let a = values.get(node.inputs[0]).unwrap()
        let zpf = Float::from_int(zp)
        Array::makei(a.length(), fn(i) { (a[i] - zpf) * scale })
      }
    }
    values[node.output] = out_vals
    shapes[node.output] = node.descriptor.shape.copy()
  }
  for out in graph.outputs {
    let dst = match outputs.get(out.name) {
      Some(t) => t
      None => raise Refused("missing graph output \"\{out.name}\"")
    }
    if dst.destroyed {
      raise Refused("output tensor \"\{out.name}\" is destroyed")
    }
    let vals = values.get(out.id).unwrap()
    let bytes = bytes_from_f32(vals)
    let want_len = dst.descriptor.byte_length()
    if bytes.length() != want_len {
      raise Refused(
        "output \"\{out.name}\" byte mismatch: got \{bytes.length()}, expected \{want_len}",
      )
    }
    dst.data = bytes
  }
}
