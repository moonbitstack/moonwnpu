// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Record a 2D convolution (`NCHW` input `[N, C, H, W]`, `OIHW` filter `[O, C/g, kH, kW]`).
pub fn GraphBuilder::conv2d(
  self : GraphBuilder,
  input : Operand,
  filter : Operand,
  options~ : ConvOptions = ConvOptions::new(),
) -> Operand raise Refused {
  let sx = input.descriptor.shape
  let sw = filter.descriptor.shape
  if sx.length() != 4 || sw.length() != 4 {
    raise Refused("conv2d requires rank-4 input and filter")
  }
  if options.groups <= 0 || sx[1] % options.groups != 0 {
    raise Refused("conv2d groups must divide input channels")
  }
  if sw[1] != sx[1] / options.groups {
    raise Refused("conv2d filter channel count mismatch")
  }
  let oh = conv_out_dim(
    sx[2],
    sw[2],
    options.strides[0],
    options.padding[0],
    options.padding[1],
    options.dilations[0],
  )
  let ow = conv_out_dim(
    sx[3],
    sw[3],
    options.strides[1],
    options.padding[2],
    options.padding[3],
    options.dilations[1],
  )
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[sx[0], sw[0], oh, ow],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Conv2d(options),
    inputs: [input.id, filter.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record a 2D transposed convolution (`NCHW` input, `IOHW` filter).
pub fn GraphBuilder::conv_transpose2d(
  self : GraphBuilder,
  input : Operand,
  filter : Operand,
  options~ : ConvOptions = ConvOptions::new(),
) -> Operand raise Refused {
  let sx = input.descriptor.shape
  let sw = filter.descriptor.shape
  if sx.length() != 4 || sw.length() != 4 {
    raise Refused("convTranspose2d requires rank-4 input and filter")
  }
  if options.groups <= 0 || sx[1] != sw[0] {
    raise Refused("convTranspose2d input channels must match filter dim 0")
  }
  let oh = (sx[2] - 1) * options.strides[0] -
    options.padding[0] -
    options.padding[1] +
    options.dilations[0] * (sw[2] - 1) +
    1
  let ow = (sx[3] - 1) * options.strides[1] -
    options.padding[2] -
    options.padding[3] +
    options.dilations[1] * (sw[3] - 1) +
    1
  if oh <= 0 || ow <= 0 {
    raise Refused("convTranspose2d output dimensions must be positive")
  }
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[sx[0], sw[1] * options.groups, oh, ow],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: ConvTranspose2d(options),
    inputs: [input.id, filter.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record a 2D spatial pooling layer (`Max`, `Average`, or `L2`).
pub fn GraphBuilder::pool2d(
  self : GraphBuilder,
  input : Operand,
  kind~ : PoolKind = Max,
  options~ : PoolOptions = PoolOptions::new(),
) -> Operand raise Refused {
  let sx = input.descriptor.shape
  if sx.length() != 4 {
    raise Refused("pool2d requires rank-4 NCHW input")
  }
  let oh = conv_out_dim(
    sx[2],
    options.window[0],
    options.strides[0],
    options.padding[0],
    options.padding[1],
    options.dilations[0],
  )
  let ow = conv_out_dim(
    sx[3],
    options.window[1],
    options.strides[1],
    options.padding[2],
    options.padding[3],
    options.dilations[1],
  )
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[sx[0], sx[1], oh, ow],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Pool2d(kind, options),
    inputs: [input.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record a 2D spatial resampling (`NearestNeighbor` or `Linear`) to `sizes = [out_h, out_w]`.
pub fn GraphBuilder::resample2d(
  self : GraphBuilder,
  input : Operand,
  sizes~ : Array[Int32],
  mode~ : ResampleMode = NearestNeighbor,
) -> Operand raise Refused {
  let sx = input.descriptor.shape
  if sx.length() != 4 || sizes.length() != 2 || sizes[0] <= 0 || sizes[1] <= 0 {
    raise Refused("resample2d requires rank-4 input and positive [H, W] sizes")
  }
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[sx[0], sx[1], sizes[0], sizes[1]],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Resample2d(mode, sizes.copy()),
    inputs: [input.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record general matrix multiplication `alpha * op(A) @ op(B) + beta * C`.
pub fn GraphBuilder::gemm(
  self : GraphBuilder,
  a : Operand,
  b : Operand,
  c? : Operand,
  alpha~ : Float = 1.0F,
  beta~ : Float = 1.0F,
  a_transpose~ : Bool = false,
  b_transpose~ : Bool = false,
) -> Operand raise Refused {
  let (sa, sb) = (a.descriptor.shape, b.descriptor.shape)
  if sa.length() != 2 || sb.length() != 2 {
    raise Refused("gemm requires rank-2 inputs")
  }
  let (m, ka) = if a_transpose { (sa[1], sa[0]) } else { (sa[0], sa[1]) }
  let (kb, n) = if b_transpose { (sb[1], sb[0]) } else { (sb[0], sb[1]) }
  if ka != kb {
    raise Refused("gemm inner dimension mismatch: \{ka} != \{kb}")
  }
  let inputs : Array[Int32] = [a.id, b.id]
  match c {
    Some(cv) => {
      ignore(broadcast_shape([m, n], cv.descriptor.shape))
      inputs.push(cv.id)
    }
    None => ()
  }
  let descriptor = OperandDescriptor::new(data_type=a.descriptor.data_type, shape=[
    m, n,
  ])
  let id = self.alloc_id()
  self.nodes.push({
    op: Gemm(alpha, beta, a_transpose, b_transpose),
    inputs,
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record batch normalization over `axis`.
pub fn GraphBuilder::batch_normalization(
  self : GraphBuilder,
  input : Operand,
  mean : Operand,
  variance : Operand,
  scale? : Operand,
  bias? : Operand,
  axis~ : Int32 = 1,
  epsilon~ : Float = 1.0e-5F,
) -> Operand raise Refused {
  let ax = norm_axis(input.descriptor.shape.length(), axis)
  let inputs : Array[Int32] = [input.id, mean.id, variance.id]
  match scale {
    Some(s) => inputs.push(s.id)
    None => ()
  }
  match bias {
    Some(b) => inputs.push(b.id)
    None => ()
  }
  let descriptor = input.descriptor
  let id = self.alloc_id()
  self.nodes.push({
    op: BatchNormalization(epsilon, ax),
    inputs,
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record instance normalization over spatial dimensions of a rank-4 tensor.
pub fn GraphBuilder::instance_normalization(
  self : GraphBuilder,
  input : Operand,
  scale? : Operand,
  bias? : Operand,
  epsilon~ : Float = 1.0e-5F,
) -> Operand raise Refused {
  if input.descriptor.shape.length() != 4 {
    raise Refused("instanceNormalization requires rank-4 input")
  }
  let inputs : Array[Int32] = [input.id]
  match scale {
    Some(s) => inputs.push(s.id)
    None => ()
  }
  match bias {
    Some(b) => inputs.push(b.id)
    None => ()
  }
  let descriptor = input.descriptor
  let id = self.alloc_id()
  self.nodes.push({
    op: InstanceNormalization(epsilon),
    inputs,
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record an ELU activation with slope `alpha`.
pub fn GraphBuilder::elu(
  self : GraphBuilder,
  x : Operand,
  alpha~ : Float = 1.0F,
) -> Operand {
  self.push_unary(Elu(alpha), x)
}

///|
/// Record a leaky ReLU activation with negative slope `alpha`.
pub fn GraphBuilder::leaky_relu(
  self : GraphBuilder,
  x : Operand,
  alpha~ : Float = 0.01F,
) -> Operand {
  self.push_unary(LeakyRelu(alpha), x)
}

///|
/// Record a hard-sigmoid activation `clamp(alpha * x + beta, 0, 1)`.
pub fn GraphBuilder::hard_sigmoid(
  self : GraphBuilder,
  x : Operand,
  alpha~ : Float = 0.2F,
  beta~ : Float = 0.5F,
) -> Operand {
  self.push_unary(HardSigmoid(alpha, beta), x)
}

///|
/// Record a hard-swish activation `x * clamp((x + 3) / 6, 0, 1)`.
pub fn GraphBuilder::hard_swish(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(HardSwish, x)
}

///|
/// Record a softplus activation `ln(1 + exp(x))`.
pub fn GraphBuilder::softplus(self : GraphBuilder, x : Operand) -> Operand {
  self.push_unary(Softplus, x)
}

///|
/// Record a parametric ReLU activation with broadcastable `slope`.
pub fn GraphBuilder::prelu(
  self : GraphBuilder,
  x : Operand,
  slope : Operand,
) -> Operand raise Refused {
  ignore(broadcast_shape(x.descriptor.shape, slope.descriptor.shape))
  let descriptor = x.descriptor
  let id = self.alloc_id()
  self.nodes.push({
    op: Prelu,
    inputs: [x.id, slope.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record an LSTM recurrent layer returning `[steps, dirs, batch, hidden_size]`.
pub fn GraphBuilder::lstm(
  self : GraphBuilder,
  input : Operand,
  weight : Operand,
  recurrent_weight : Operand,
  hidden_size~ : Int32,
  bidirectional~ : Bool = false,
) -> Operand raise Refused {
  let s = input.descriptor.shape
  if s.length() != 3 || hidden_size <= 0 {
    raise Refused(
      "lstm requires rank-3 [steps, batch, input] and positive hidden_size",
    )
  }
  let dirs = if bidirectional { 2 } else { 1 }
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[s[0], dirs, s[1], hidden_size],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Lstm(hidden_size, bidirectional),
    inputs: [input.id, weight.id, recurrent_weight.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}

///|
/// Record a GRU recurrent layer returning `[steps, dirs, batch, hidden_size]`.
pub fn GraphBuilder::gru(
  self : GraphBuilder,
  input : Operand,
  weight : Operand,
  recurrent_weight : Operand,
  hidden_size~ : Int32,
  bidirectional~ : Bool = false,
) -> Operand raise Refused {
  let s = input.descriptor.shape
  if s.length() != 3 || hidden_size <= 0 {
    raise Refused(
      "gru requires rank-3 [steps, batch, input] and positive hidden_size",
    )
  }
  let dirs = if bidirectional { 2 } else { 1 }
  let descriptor = OperandDescriptor::new(
    data_type=input.descriptor.data_type,
    shape=[s[0], dirs, s[1], hidden_size],
  )
  let id = self.alloc_id()
  self.nodes.push({
    op: Gru(hidden_size, bidirectional),
    inputs: [input.id, weight.id, recurrent_weight.id],
    output: id,
    descriptor,
  })
  { id, descriptor, }
}
