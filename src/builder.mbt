// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A graph operand reference carrying its id and descriptor.
pub struct Operand {
  id : Int32
  descriptor : OperandDescriptor
}

///|
/// Return the operand id.
pub fn Operand::id(self : Operand) -> Int32 {
  self.id
}

///|
/// Return the operand descriptor.
pub fn Operand::descriptor(self : Operand) -> OperandDescriptor {
  self.descriptor
}

///|
/// Return the operand shape.
pub fn Operand::shape(self : Operand) -> Array[Int32] {
  self.descriptor.shape
}

///|
/// Return the operand data type.
pub fn Operand::data_type(self : Operand) -> DataType {
  self.descriptor.data_type
}

///|
/// Builder that records WebNN operators into a graph for a context.
pub struct GraphBuilder {
  ctx : Context
  mut next_id : Int32
  inputs : Array[GraphInput]
  constants : Array[GraphConstant]
  nodes : Array[GraphNode]
}

///|
/// Create an empty graph builder bound to `ctx`.
pub fn GraphBuilder::new(ctx : Context) -> GraphBuilder {
  { ctx, next_id: 1, inputs: [], constants: [], nodes: [], }
}

///|
fn GraphBuilder::alloc_id(self : GraphBuilder) -> Int32 {
  let id = self.next_id
  self.next_id = self.next_id + 1
  id
}

///|
/// Declare a named graph input and return its operand.
pub fn GraphBuilder::input(
  self : GraphBuilder,
  name : String,
  descriptor : OperandDescriptor,
) -> Operand raise Refused {
  ignore(descriptor.byte_length())
  let id = self.alloc_id()
  self.inputs.push({ id, name, descriptor, })
  { id, descriptor, }
}

///|
/// Add a constant operand, refusing a payload whose length does not match the descriptor.
pub fn GraphBuilder::constant(
  self : GraphBuilder,
  descriptor : OperandDescriptor,
  data : Bytes,
) -> Operand raise Refused {
  let expected = descriptor.byte_length()
  if data.length() != expected {
    raise Refused(
      "constant byte length mismatch: expected \{expected}, got \{data.length()}",
    )
  }
  let id = self.alloc_id()
  self.constants.push({ id, descriptor, data, })
  { id, descriptor, }
}

///|
fn GraphBuilder::push_binary(
  self : GraphBuilder,
  op : OpKind,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  if a.descriptor.data_type != b.descriptor.data_type {
    raise Refused("binary op requires matching data types")
  }
  let out_shape = broadcast_shape(a.descriptor.shape, b.descriptor.shape)
  let descriptor = OperandDescriptor::new(
    data_type=a.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op, inputs: [a.id, b.id], output: id, descriptor, })
  { id, descriptor, }
}

///|
fn GraphBuilder::push_unary(
  self : GraphBuilder,
  op : OpKind,
  x : Operand,
) -> Operand {
  let id = self.alloc_id()
  let descriptor = x.descriptor
  self.nodes.push({ op, inputs: [x.id], output: id, descriptor, })
  { id, descriptor, }
}

///|
/// Record elementwise addition with broadcasting.
pub fn GraphBuilder::add(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  self.push_binary(Add, a, b)
}

///|
/// Record elementwise subtraction with broadcasting.
pub fn GraphBuilder::sub(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  self.push_binary(Sub, a, b)
}

///|
/// Record elementwise multiplication with broadcasting.
pub fn GraphBuilder::mul(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  self.push_binary(Mul, a, b)
}

///|
/// Record elementwise division with broadcasting.
pub fn GraphBuilder::div(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  self.push_binary(Div, a, b)
}

///|
/// Record matrix multiplication, refusing mismatched inner dimensions or rank below two.
pub fn GraphBuilder::matmul(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
) -> Operand raise Refused {
  if a.descriptor.data_type != b.descriptor.data_type {
    raise Refused("matmul requires matching data types")
  }
  let sa = a.descriptor.shape
  let sb = b.descriptor.shape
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
  let batch = broadcast_shape(sa[:ra - 2].to_owned(), sb[:rb - 2].to_owned())
  let out_shape = batch.copy()
  out_shape.push(m)
  out_shape.push(n)
  let descriptor = OperandDescriptor::new(
    data_type=a.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op: MatMul, inputs: [a.id, b.id], output: id, descriptor, })
  { id, descriptor, }
}

///|
/// Record a rectified linear unit.
pub fn GraphBuilder::relu(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Relu, x)
}

///|
/// Record a Gaussian error linear unit.
pub fn GraphBuilder::gelu(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Gelu, x)
}

///|
/// Record a hyperbolic tangent.
pub fn GraphBuilder::tanh(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Tanh, x)
}

///|
/// Record a logistic sigmoid.
pub fn GraphBuilder::sigmoid(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Sigmoid, x)
}

///|
/// Record an elementwise exponential.
pub fn GraphBuilder::exp(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Exp, x)
}

///|
/// Record an elementwise natural logarithm.
pub fn GraphBuilder::log(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Log, x)
}

///|
/// Record an elementwise negation.
pub fn GraphBuilder::neg(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Neg, x)
}

///|
/// Record an elementwise square root.
pub fn GraphBuilder::sqrt(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Sqrt, x)
}

///|
/// Record an elementwise multiplication by a scalar.
pub fn GraphBuilder::scale(
  self : GraphBuilder,
  x : Operand,
  scale~ : Float,
) -> Operand {
  self.push_unary(Scale(scale), x)
}

///|
/// Record a softmax over `axis`, refusing axes outside the operand rank.
pub fn GraphBuilder::softmax(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("softmax axis out of bounds: \{axis}")
  }
  self.push_unary(Softmax(ax), x)
}

///|
/// Record layer normalization over the last dimension with `epsilon`.
pub fn GraphBuilder::layer_normalization(
  self : GraphBuilder,
  x : Operand,
  epsilon~ : Float = 1.0e-5F,
) -> Operand raise Refused {
  if x.descriptor.shape.is_empty() {
    raise Refused("layerNormalization requires rank >= 1")
  }
  self.push_unary(LayerNormalization(epsilon), x)
}

///|
/// Record a reshape, refusing a new shape with a different element count.
pub fn GraphBuilder::reshape(
  self : GraphBuilder,
  x : Operand,
  new_shape~ : Array[Int32],
) -> Operand raise Refused {
  let old_n = x.descriptor.element_count()
  let new_desc = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=new_shape,
  )
  let new_n = new_desc.element_count()
  if old_n != new_n {
    raise Refused("reshape element count mismatch: \{old_n} != \{new_n}")
  }
  let id = self.alloc_id()
  self.nodes.push({
    op: Reshape(new_shape.copy()),
    inputs: [x.id],
    output: id,
    descriptor: new_desc,
  })
  { id, descriptor: new_desc, }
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
/// Record a sum reduction over `axis`, keeping reduced axes as size one.
pub fn GraphBuilder::reduce_sum(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("reduceSum axis out of bounds: \{axis}")
  }
  let out_shape : Array[Int32] = []
  for i, d in x.descriptor.shape {
    if i != ax {
      out_shape.push(d)
    }
  }
  if out_shape.is_empty() {
    out_shape.push(1)
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op: ReduceSum(ax), inputs: [x.id], output: id, descriptor, })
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
/// Record a mean reduction over `axis`.
pub fn GraphBuilder::reduce_mean(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("reduceMean axis out of bounds: \{axis}")
  }
  let out_shape : Array[Int32] = []
  for i, d in x.descriptor.shape {
    if i != ax {
      out_shape.push(d)
    }
  }
  if out_shape.is_empty() {
    out_shape.push(1)
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: ReduceMean(ax),
    inputs: [x.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record a max reduction over `axis`.
pub fn GraphBuilder::reduce_max(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("reduceMax axis out of bounds: \{axis}")
  }
  let out_shape : Array[Int32] = []
  for i, d in x.descriptor.shape {
    if i != ax {
      out_shape.push(d)
    }
  }
  if out_shape.is_empty() {
    out_shape.push(1)
  }
  let descriptor = OperandDescriptor::new(
    data_type=x.descriptor.data_type,
    shape=out_shape,
  )
  let id = self.alloc_id()
  self.nodes.push({ op: ReduceMax(ax), inputs: [x.id], output: id, descriptor, })
  { id, descriptor, }
}

///|
/// Record an argMax reduction along `axis`, returning `Int32` indices.
pub fn GraphBuilder::arg_max(
  self : GraphBuilder,
  x : Operand,
  axis~ : Int32 = -1,
) -> Operand raise Refused {
  let r = x.descriptor.shape.length()
  let ax = if axis < 0 { r + axis } else { axis }
  if ax < 0 || ax >= r {
    raise Refused("argMax axis out of bounds: \{axis}")
  }
  let out_shape : Array[Int32] = []
  for i, d in x.descriptor.shape {
    if i != ax {
      out_shape.push(d)
    }
  }
  if out_shape.is_empty() {
    out_shape.push(1)
  }
  let descriptor = OperandDescriptor::new(data_type=Int32, shape=out_shape)
  let id = self.alloc_id()
  self.nodes.push({ op: ArgMax(ax), inputs: [x.id], output: id, descriptor, })
  { id, descriptor, }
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
/// Finalize the graph for the named outputs and compile it through the context's driver.
pub fn GraphBuilder::build(
  self : GraphBuilder,
  outputs : Map[String, Operand],
) -> CompiledGraph raise Refused {
  if self.ctx.is_lost() {
    raise Refused("cannot build graph on lost context")
  }
  if outputs.is_empty() {
    raise Refused("graph must declare at least one output")
  }
  let graph_outputs : Array[GraphOutput] = []
  for entry in outputs {
    graph_outputs.push({
      id: entry.1.id,
      name: entry.0,
      descriptor: entry.1.descriptor,
    })
  }
  let raw : CompiledGraph = {
    inputs: self.inputs.copy(),
    constants: self.constants.copy(),
    nodes: self.nodes.copy(),
    outputs: graph_outputs,
    driver_name: self.ctx.driver_name(),
  }
  self.ctx.driver.compile(raw)
}
