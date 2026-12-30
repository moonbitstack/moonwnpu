// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Concatenate tensors along `axis`.
pub fn GraphBuilder::concat(
  self : GraphBuilder,
  operands : Array[Operand],
  axis~ : Int32,
) -> Operand raise Refused {
  if operands.is_empty() {
    raise Refused("concat requires at least one operand")
  }
  let first = operands[0].descriptor
  let ax = norm_axis(first.shape.length(), axis)
  let out_shape = first.shape.copy()
  let mut sum_dim = first.shape[ax]
  let ids : Array[Int32] = [operands[0].id]
  for i in 1..<operands.length() {
    let d = operands[i].descriptor
    if d.data_type != first.data_type ||
      d.shape.length() != first.shape.length() {
      raise Refused("concat operands must match dtype and rank")
    }
    for j in 0..<d.shape.length() {
      if j != ax && d.shape[j] != first.shape[j] {
        raise Refused("concat non-axis dimension mismatch at \{j}")
      }
    }
    sum_dim = sum_dim + d.shape[ax]
    ids.push(operands[i].id)
  }
  out_shape[ax] = sum_dim
  let descriptor = OperandDescriptor::new(
    data_type=first.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op: Concat(ax), inputs: ids, output: id, descriptor, })
  { id, descriptor, }
}

///|
/// Split `x` along `axis` into `splits` contiguous slices.
pub fn GraphBuilder::split(
  self : GraphBuilder,
  x : Operand,
  splits~ : Array[Int32],
  axis~ : Int32 = 0,
) -> Array[Operand] raise Refused {
  let ax = norm_axis(x.descriptor.shape.length(), axis)
  let mut total = 0
  for s in splits {
    if s <= 0 {
      raise Refused("split size must be positive")
    }
    total = total + s
  }
  if total != x.descriptor.shape[ax] {
    raise Refused(
      "split sizes sum to \{total}, expected \{x.descriptor.shape[ax]}",
    )
  }
  let out : Array[Operand] = []
  let mut offset = 0
  for s in splits {
    let starts = Array::make(x.descriptor.shape.length(), 0)
    let sizes = x.descriptor.shape.copy()
    starts[ax] = offset
    sizes[ax] = s
    out.push(self.slice(x, starts~, sizes~))
    offset = offset + s
  }
  out
}

///|
/// Slice a contiguous region starting at `starts` with extent `sizes`.
pub fn GraphBuilder::slice(
  self : GraphBuilder,
  x : Operand,
  starts~ : Array[Int32],
  sizes~ : Array[Int32],
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  if starts.length() != r || sizes.length() != r {
    raise Refused("slice starts/sizes length must equal rank \{r}")
  }
  for i in 0..<r {
    if starts[i] < 0 ||
      sizes[i] < 0 ||
      starts[i] + sizes[i] > x.descriptor.shape[i] {
      raise Refused("slice bounds out of range at axis \{i}")
    }
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=sizes,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Slice(starts.copy(), sizes.copy()),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Broadcast `x` to `new_shape`.
pub fn GraphBuilder::expand(
  self : GraphBuilder,
  x : Operand,
  new_shape~ : Array[Int32],
) -> Operand raise Refused {
  let out_shape = broadcast_shape(x.descriptor.shape, new_shape)
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Expand(out_shape.copy()),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Gather slices along `axis` indexed by `indices`.
pub fn GraphBuilder::gather(
  self : GraphBuilder,
  x : Operand,
  indices : Operand,
  axis~ : Int32 = 0,
) -> Operand raise Refused {
  let ax = norm_axis(x.descriptor.shape.length(), axis)
  let out_shape : Array[Int32] = []
  for i in 0..<ax {
    out_shape.push(x.descriptor.shape[i])
  }
  for d in indices.descriptor.shape {
    out_shape.push(d)
  }
  for i in (ax + 1)..<x.descriptor.shape.length() {
    out_shape.push(x.descriptor.shape[i])
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Gather(ax),
    inputs: [x.id, indices.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Gather elements along `axis` using elementwise `indices`.
pub fn GraphBuilder::gather_elements(
  self : GraphBuilder,
  x : Operand,
  indices : Operand,
  axis~ : Int32 = 0,
) -> Operand raise Refused {
  let ax = norm_axis(x.descriptor.shape.length(), axis)
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=indices.descriptor.shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: GatherElements(ax),
    inputs: [x.id, indices.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Gather N-dimensional slices using the last axis of `indices`.
pub fn GraphBuilder::gather_nd(
  self : GraphBuilder,
  x : Operand,
  indices : Operand,
) -> Operand raise Refused {
  let idx_s = indices.descriptor.shape
  if idx_s.is_empty() {
    raise Refused("gatherNd requires indices rank >= 1")
  }
  let k = idx_s[idx_s.length() - 1]
  if k < 0 || k > x.descriptor.shape.length() {
    raise Refused("gatherNd index tuple size exceeds input rank")
  }
  let out_shape : Array[Int32] = []
  for i in 0..<(idx_s.length() - 1) {
    out_shape.push(idx_s[i])
  }
  for i in k..<x.descriptor.shape.length() {
    out_shape.push(x.descriptor.shape[i])
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: GatherNd,
    inputs: [x.id, indices.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Scatter `updates` into a copy of `x` along `axis` at `indices`.
pub fn GraphBuilder::scatter_elements(
  self : GraphBuilder,
  x : Operand,
  indices : Operand,
  updates : Operand,
  axis~ : Int32 = 0,
) -> Operand raise Refused {
  let ax = norm_axis(x.descriptor.shape.length(), axis)
  let descriptor = x.descriptor
  let id = self.alloc_id()
  self.nodes.push({
    op: ScatterElements(ax),
    inputs: [x.id, indices.id, updates.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Scatter N-dimensional `updates` into a copy of `x` at `indices`.
pub fn GraphBuilder::scatter_nd(
  self : GraphBuilder,
  x : Operand,
  indices : Operand,
  updates : Operand,
) -> Operand {
  let descriptor = x.descriptor
  let id = self.alloc_id()
  self.nodes.push({
    op: ScatterNd,
    inputs: [x.id, indices.id, updates.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Pad `x` with `pads` = `[begin0, end0, begin1, end1, ...]`.
pub fn GraphBuilder::pad(
  self : GraphBuilder,
  x : Operand,
  pads~ : Array[Int32],
  mode~ : PadMode = Constant,
  value~ : Float = 0.0F,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  if pads.length() != r * 2 {
    raise Refused(
      "pad length must be 2 * rank (\{r * 2}), got \{pads.length()}",
    )
  }
  let out_shape = Array::make(r, 0)
  for i in 0..<r {
    let b = pads[i * 2]
    let e = pads[i * 2 + 1]
    if b < 0 || e < 0 {
      raise Refused("negative padding is not allowed")
    }
    out_shape[i] = x.descriptor.shape[i] + b + e
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Pad(pads.copy(), mode, value),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Repeat `x` along each axis by `repetitions`.
pub fn GraphBuilder::tile(
  self : GraphBuilder,
  x : Operand,
  repetitions~ : Array[Int32],
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  if repetitions.length() != r {
    raise Refused("tile repetitions length must equal rank \{r}")
  }
  let out_shape = Array::make(r, 1)
  for i in 0..<r {
    if repetitions[i] <= 0 {
      raise Refused("tile repetition must be positive")
    }
    out_shape[i] = x.descriptor.shape[i] * repetitions[i]
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Tile(repetitions.copy()),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Return the upper or lower triangular part of the last two dimensions of `x`.
pub fn GraphBuilder::triangular(
  self : GraphBuilder,
  x : Operand,
  upper~ : Bool = true,
  diagonal~ : Int32 = 0,
) -> Operand raise Refused {
  if x.descriptor.shape.length() < 2 {
    raise Refused("triangular requires rank >= 2")
  }
  self.push_unary(Triangular(upper, diagonal), x)
}

///|
/// Cast `x` to a target `DataType`.
pub fn GraphBuilder::cast(
  self : GraphBuilder,
  x : Operand,
  data_type~ : DataType,
) -> Operand {
  let descriptor = OperandDescriptor::new(data_type~, shape=x.descriptor.shape)
  let id = self.alloc_id()
  self.nodes.push({
    op: Cast(data_type),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}
