// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Record a reshape, refusing a new shape with a different element count.
pub fn GraphBuilder::reshape(
  self : GraphBuilder,
  x : Operand,
  new_shape~ : Array[Int32],
) -> Operand raise Refused {
  let old_n = x.descriptor.element_count()
  let desc = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=new_shape,
  )
  let new_n = desc.element_count()
  if old_n != new_n {
    raise Refused("reshape element count mismatch: \{old_n} != \{new_n}")
  }
  let id = self.alloc_id()
  self.nodes.push({
    op: Reshape(new_shape.copy()),
    inputs: [x.id],
    output: id,
    descriptor: desc,
  })
  { id, descriptor: desc, }
}

///|
/// Record a transpose for the given permutation.
pub fn GraphBuilder::transpose(
  self : GraphBuilder,
  x : Operand,
  permutation~ : Array[Int32],
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  if permutation.length() != r {
    raise Refused(
      "transpose permutation length \{permutation.length()} != rank \{r}",
    )
  }
  let seen = Array::make(r, false)
  let out_shape = Array::make(r, 1)
  for i in 0..<r {
    let p = permutation[i]
    if p < 0 || p >= r || seen[p] {
      raise Refused("invalid transpose permutation")
    }
    seen[p] = true
    out_shape[i] = x.descriptor.shape[p]
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Transpose(permutation.copy()),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Elementwise select: chooses `a` where `cond > 0`, otherwise `b`.
pub fn GraphBuilder::where_(
  self : GraphBuilder,
  cond : Operand,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  let out_shape = broadcast_shape(a.descriptor.shape, b.descriptor.shape)
  let descriptor = OperandDescriptor::new(
    data_type=a.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Where,
    inputs: [cond.id, a.id, b.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Clamps elements of `x` into `[lo, hi]`.
pub fn GraphBuilder::clamp(
  self : GraphBuilder,
  x : Operand,
  lo~ : Float,
  hi~ : Float,
) -> Operand {
  self.push_unary(Clamp(lo, hi), x)
}

///|
/// Record a sum reduction over `axis`.
pub fn GraphBuilder::reduce_sum(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceSum(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record a mean reduction over `axis`.
pub fn GraphBuilder::reduce_mean(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceMean(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record a max reduction over `axis`.
pub fn GraphBuilder::reduce_max(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceMax(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record a min reduction over `axis`.
pub fn GraphBuilder::reduce_min(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceMin(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record a product reduction over `axis`.
pub fn GraphBuilder::reduce_prod(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceProd(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record an L1-norm reduction over `axis`.
pub fn GraphBuilder::reduce_l1(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceL1(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record an L2-norm reduction over `axis`.
pub fn GraphBuilder::reduce_l2(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ReduceL2(ax) }, x, axis, x.descriptor.data_type)
}

///|
/// Record a log-sum-exp reduction over `axis`.
pub fn GraphBuilder::reduce_log_sum_exp(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(
    fn(ax) { ReduceLogSumExp(ax) },
    x,
    axis,
    x.descriptor.data_type,
  )
}

///|
/// Record an argMax reduction along `axis`, returning `Int32` indices.
pub fn GraphBuilder::arg_max(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ArgMax(ax) }, x, axis, Int32)
}

///|
/// Record an argMin reduction along `axis`, returning `Int32` indices.
pub fn GraphBuilder::arg_min(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  self.push_reduce(fn(ax) { ArgMin(ax) }, x, axis, Int32)
}

///|
/// Affine quantization `clamp(round(x / scale) + zero_point, -128, 127)`.
pub fn GraphBuilder::quantize_linear(
  self : GraphBuilder,
  x : Operand,
  scale~ : Float,
  zero_point~ : Int32 = 0,
) -> Operand raise Refused {
  if scale <= 0.0F {
    raise Refused("quantizeLinear scale must be positive")
  }
  self.push_unary(QuantizeLinear(scale, zero_point), x)
}

///|
/// Affine dequantization `(x - zero_point) * scale`.
pub fn GraphBuilder::dequantize_linear(
  self : GraphBuilder,
  x : Operand,
  scale~ : Float,
  zero_point~ : Int32 = 0,
) -> Operand raise Refused {
  if scale <= 0.0F {
    raise Refused("dequantizeLinear scale must be positive")
  }
  self.push_unary(DequantizeLinear(scale, zero_point), x)
}

///|
/// Per-channel / block-wise quantization driven by operand `scale` and optional `zero_point`.
pub fn GraphBuilder::quantize_tensor(
  self : GraphBuilder,
  x : Operand,
  scale : Operand,
  zero_point? : Operand,
) -> Operand raise Refused {
  ignore(broadcast_shape(x.descriptor.shape, scale.descriptor.shape))
  let inputs : Array[Int32] = [x.id, scale.id]
  match zero_point {
    Some(zp) => {
      ignore(broadcast_shape(x.descriptor.shape, zp.descriptor.shape))
      inputs.push(zp.id)
    }
    None => ()
  }
  let descriptor = x.descriptor
  let id = self.alloc_id()
  self.nodes.push({ op: QuantizeTensor, inputs, output: id, descriptor, })
  { id, descriptor, }
}

///|
/// Per-channel / block-wise dequantization driven by operand `scale` and optional `zero_point`.
pub fn GraphBuilder::dequantize_tensor(
  self : GraphBuilder,
  x : Operand,
  scale : Operand,
  zero_point? : Operand,
) -> Operand raise Refused {
  ignore(broadcast_shape(x.descriptor.shape, scale.descriptor.shape))
  let inputs : Array[Int32] = [x.id, scale.id]
  match zero_point {
    Some(zp) => {
      ignore(broadcast_shape(x.descriptor.shape, zp.descriptor.shape))
      inputs.push(zp.id)
    }
    None => ()
  }
  let descriptor = OperandDescriptor::new(
    data_type=scale.descriptor.data_type,
    shape=x.descriptor.shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op: DequantizeTensor, inputs, output: id, descriptor, })
  { id, descriptor, }
}
