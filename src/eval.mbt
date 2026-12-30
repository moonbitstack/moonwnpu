// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_node(
  node : GraphNode,
  values : Map[Int32, Array[Float]],
  shapes : Map[Int32, Array[Int32]],
) -> Array[Float] raise Refused {
  let get_v = fn(i : Int32) -> Array[Float] {
    values.get(node.inputs[i]).unwrap()
  }
  let get_s = fn(i : Int32) -> Array[Int32] {
    shapes.get(node.inputs[i]).unwrap()
  }
  match node.op {
    Add | Sub | Mul | Div =>
      eval_binary(
        node.op,
        get_v(0),
        get_s(0),
        get_v(1),
        get_s(1),
        node.descriptor.shape,
      )
    MatMul => eval_matmul(get_v(0), get_s(0), get_v(1), get_s(1))
    Relu
    | Gelu
    | Tanh
    | Sigmoid
    | Exp
    | Log
    | Neg
    | Sqrt
    | Scale(_)
    | Clamp(_, _)
    | Elu(_)
    | LeakyRelu(_)
    | HardSigmoid(_, _)
    | HardSwish
    | Softplus => eval_unary(node.op, get_v(0))
    Prelu => {
      let (a, sa, sl, ss) = (get_v(0), get_s(0), get_v(1), get_s(1))
      Array::makei(a.length(), fn(i) {
        let v = a[i]
        if v >= 0.0F {
          v
        } else {
          v * sl[broadcast_index(i, sa, ss)]
        }
      })
    }
    Softmax(axis) => eval_softmax(get_v(0), get_s(0), axis)
    LayerNormalization(eps) => eval_layer_norm(get_v(0), get_s(0), eps)
    Reshape(_) | Cast(_) => get_v(0).copy()
    Transpose(perm) => eval_transpose(get_v(0), get_s(0), perm)
    ReduceSum(ax)
    | ReduceMean(ax)
    | ReduceMax(ax)
    | ReduceMin(ax)
    | ReduceProd(ax)
    | ReduceL1(ax)
    | ReduceL2(ax)
    | ReduceLogSumExp(ax)
    | ArgMax(ax)
    | ArgMin(ax) => eval_reduce(node.op, get_v(0), get_s(0), ax)
    Where => {
      let (c, a, b) = (get_v(0), get_v(1), get_v(2))
      Array::makei(a.length(), fn(i) {
        let ci = if i < c.length() { c[i] } else { 0.0F }
        if ci > 0.0F {
          a[i]
        } else {
          b[i]
        }
      })
    }
    QuantizeLinear(scale, zp) => {
      let (a, zpf) = (get_v(0), Float::from_int(zp))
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
      let (a, zpf) = (get_v(0), Float::from_int(zp))
      Array::makei(a.length(), fn(i) { (a[i] - zpf) * scale })
    }
    QuantizeTensor => {
      let (a, sa, s, ss) = (get_v(0), get_s(0), get_v(1), get_s(1))
      let has_zp = node.inputs.length() > 2
      Array::makei(a.length(), fn(i) {
        let sc = s[broadcast_index(i, sa, ss)]
        let zp = if has_zp {
          get_v(2)[broadcast_index(i, sa, get_s(2))]
        } else {
          0.0F
        }
        let q = (a[i] / sc).round() + zp
        if q < -128.0F {
          -128.0F
        } else if q > 127.0F {
          127.0F
        } else {
          q
        }
      })
    }
    DequantizeTensor => {
      let (a, sa, s, ss) = (get_v(0), get_s(0), get_v(1), get_s(1))
      let has_zp = node.inputs.length() > 2
      Array::makei(a.length(), fn(i) {
        let sc = s[broadcast_index(i, sa, ss)]
        let zp = if has_zp {
          get_v(2)[broadcast_index(i, sa, get_s(2))]
        } else {
          0.0F
        }
        (a[i] - zp) * sc
      })
    }
    Concat(axis) => eval_concat(node, values, shapes, axis)
    Expand(_) => {
      let (a, sa, so) = (get_v(0), get_s(0), node.descriptor.shape)
      Array::makei(shape_elements(so), fn(i) { a[broadcast_index(i, so, sa)] })
    }
    Slice(starts, _sizes) =>
      eval_slice(get_v(0), get_s(0), starts, node.descriptor.shape)
    Tile(_reps) => {
      let (a, sa, so) = (get_v(0), get_s(0), node.descriptor.shape)
      let in_st = row_strides(sa)
      let out_st = row_strides(so)
      Array::makei(shape_elements(so), fn(flat) {
        let mut rem = flat
        let mut src = 0
        for d in 0..<so.length() {
          let c = rem / out_st[d]
          rem = rem % out_st[d]
          src = src + c % sa[d] * in_st[d]
        }
        a[src]
      })
    }
    Pad(pads, mode, val) =>
      eval_pad(get_v(0), get_s(0), node.descriptor.shape, pads, mode, val)
    Conv2d(opts) =>
      eval_conv2d(
        get_v(0),
        get_s(0),
        get_v(1),
        get_s(1),
        node.descriptor.shape,
        opts,
      )
    Pool2d(kind, opts) =>
      eval_pool2d(get_v(0), get_s(0), node.descriptor.shape, kind, opts)
    Gemm(alpha, beta, trans_a, trans_b) => {
      let a = if trans_a {
        eval_transpose(get_v(0), get_s(0), [1, 0])
      } else {
        get_v(0)
      }
      let sa = if trans_a { [get_s(0)[1], get_s(0)[0]] } else { get_s(0) }
      let b = if trans_b {
        eval_transpose(get_v(1), get_s(1), [1, 0])
      } else {
        get_v(1)
      }
      let sb = if trans_b { [get_s(1)[1], get_s(1)[0]] } else { get_s(1) }
      let mm = eval_matmul(a, sa, b, sb)
      let has_c = node.inputs.length() > 2
      Array::makei(mm.length(), fn(i) {
        let base = mm[i] * alpha
        if has_c {
          base +
          beta * get_v(2)[broadcast_index(i, node.descriptor.shape, get_s(2))]
        } else {
          base
        }
      })
    }
    Triangular(upper, diagonal) => {
      let (a, sa) = (get_v(0), get_s(0))
      let r = sa.length()
      let (rows, cols) = (sa[r - 2], sa[r - 1])
      let rc = rows * cols
      Array::makei(a.length(), fn(i) {
        let pos = i % rc
        let (row, col) = (pos / cols, pos % cols)
        let keep = if upper {
          col >= row + diagonal
        } else {
          col <= row + diagonal
        }
        if keep {
          a[i]
        } else {
          0.0F
        }
      })
    }
    _ =>
      raise Refused("RefNpuDriver does not execute op \{op_limit_key(node.op)}")
  }
}

///|
fn eval_concat(
  node : GraphNode,
  values : Map[Int32, Array[Float]],
  shapes : Map[Int32, Array[Int32]],
  axis : Int32,
) -> Array[Float] {
  let out_s = node.descriptor.shape
  let mut outer = 1
  let mut inner = 1
  for d in 0..<axis {
    outer = outer * out_s[d]
  }
  for d in (axis + 1)..<out_s.length() {
    inner = inner * out_s[d]
  }
  let out : Array[Float] = []
  for o in 0..<outer {
    for id in node.inputs {
      let vals = values.get(id).unwrap()
      let s = shapes.get(id).unwrap()
      let span = s[axis] * inner
      let base = o * span
      for j in 0..<span {
        out.push(vals[base + j])
      }
    }
  }
  out
}

///|
fn eval_slice(
  a : Array[Float],
  in_s : Array[Int32],
  starts : Array[Int32],
  out_s : Array[Int32],
) -> Array[Float] {
  let in_st = row_strides(in_s)
  let out_st = row_strides(out_s)
  Array::makei(shape_elements(out_s), fn(flat) {
    let mut rem = flat
    let mut src = 0
    for d in 0..<out_s.length() {
      let c = rem / out_st[d]
      rem = rem % out_st[d]
      src = src + (starts[d] + c) * in_st[d]
    }
    a[src]
  })
}

///|
fn eval_pad(
  a : Array[Float],
  in_s : Array[Int32],
  out_s : Array[Int32],
  pads : Array[Int32],
  mode : PadMode,
  val : Float,
) -> Array[Float] {
  let in_st = row_strides(in_s)
  let out_st = row_strides(out_s)
  Array::makei(shape_elements(out_s), fn(flat) {
    let mut rem = flat
    let mut src = 0
    let mut oob = false
    for d in 0..<out_s.length() {
      let c = rem / out_st[d]
      rem = rem % out_st[d]
      let raw = c - pads[d * 2]
      let max_i = in_s[d] - 1
      let idx = if raw >= 0 && raw <= max_i {
        raw
      } else {
        match mode {
          Constant => {
            oob = true
            0
          }
          Edge => if raw < 0 { 0 } else { max_i }
          Reflection => {
            let mut m = raw
            if m < 0 {
              m = -m
            }
            if m > max_i {
              m = max_i - (m - max_i)
            }
            if m < 0 {
              0
            } else if m > max_i {
              max_i
            } else {
              m
            }
          }
        }
      }
      src = src + idx * in_st[d]
    }
    if oob {
      val
    } else {
      a[src]
    }
  })
}
