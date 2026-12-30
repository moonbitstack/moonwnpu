// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Preferred compute device class for a WebNN context.
#derive(Eq, @debug.Debug)
pub(all) enum DeviceType {
  Npu
  Gpu
  Cpu
}

///|
/// Hint for choosing between power profiles when a device is requested.
#derive(Eq, @debug.Debug)
pub(all) enum PowerPreference {
  Default
  HighPerformance
  LowPower
}

///|
/// Options describing the preferred device class and power profile.
#derive(Eq, @debug.Debug)
pub(all) struct ContextOptions {
  device_type : DeviceType
  power_preference : PowerPreference
}

///|
/// Create context options with the given device type and power preference.
pub fn ContextOptions::new(
  device_type~ : DeviceType = Npu,
  power_preference~ : PowerPreference = Default,
) -> ContextOptions {
  { device_type, power_preference, }
}

///|
/// Resolve a base `ContextOptions` against flat overrides using `@moonknob` precedence.
#callsite(autofill(loc))
pub fn ContextOptions::resolve(
  config~ : ContextOptions = ContextOptions::new(),
  device_type? : DeviceType,
  power_preference? : PowerPreference,
  wins~ : @moonknob.Wins = Extra,
  clash~ : @moonknob.OnClash[ContextOptions] = Ignore,
  loc~ : SourceLoc,
) -> ContextOptions {
  let names : Array[String] = []
  let next_dev = match device_type {
    Some(v) => {
      names.push("device_type")
      match wins {
        Extra => v
        Base => config.device_type
      }
    }
    None => config.device_type
  }
  let next_pwr = match power_preference {
    Some(v) => {
      names.push("power_preference")
      match wins {
        Extra => v
        Base => config.power_preference
      }
    }
    None => config.power_preference
  }
  let merged : ContextOptions = {
    device_type: next_dev,
    power_preference: next_pwr,
  }
  clash.settle(
    config,
    merged,
    names,
    "ContextOptions::resolve: config and arguments",
    loc~,
  )
}

///|
/// Element data types supported by WebNN operands and tensors.
#derive(Eq, @debug.Debug)
pub(all) enum DataType {
  Float32
  Float16
  Int32
  Uint32
  Int64
  Uint64
  Int8
  Uint8
  Int4
  Uint4
}

///|
/// Return the bit width of one element of this data type.
pub fn DataType::bit_width(self : DataType) -> Int32 {
  match self {
    Float32 | Int32 | Uint32 => 32
    Float16 => 16
    Int64 | Uint64 => 64
    Int8 | Uint8 => 8
    Int4 | Uint4 => 4
  }
}

///|
/// Return the byte width of one element (1 for sub-byte `Int4`/`Uint4` packing unit).
pub fn DataType::byte_size(self : DataType) -> Int32 {
  match self {
    Float32 | Int32 | Uint32 => 4
    Float16 => 2
    Int64 | Uint64 => 8
    Int8 | Uint8 | Int4 | Uint4 => 1
  }
}

///|
/// Return the stable numeric code for this data type.
pub fn DataType::code(self : DataType) -> Int32 {
  match self {
    Float32 => 0
    Float16 => 1
    Int32 => 2
    Uint32 => 3
    Int64 => 4
    Uint64 => 5
    Int8 => 6
    Uint8 => 7
    Int4 => 8
    Uint4 => 9
  }
}

///|
/// Decode a `DataType` from its stable numeric code.
pub fn DataType::of(code : Int32) -> DataType raise Refused {
  match code {
    0 => Float32
    1 => Float16
    2 => Int32
    3 => Uint32
    4 => Int64
    5 => Uint64
    6 => Int8
    7 => Uint8
    8 => Int4
    9 => Uint4
    _ => raise Refused("unknown DataType code: \{code}")
  }
}

///|
/// Data type and shape of a graph operand.
#derive(Eq, @debug.Debug)
pub(all) struct OperandDescriptor {
  data_type : DataType
  shape : Array[Int32]
}

///|
/// Create an operand descriptor, copying the shape array.
pub fn OperandDescriptor::new(
  data_type~ : DataType,
  shape~ : Array[Int32],
) -> OperandDescriptor {
  { data_type, shape: shape.copy(), }
}

///|
/// Return the product of the dimensions, refusing negative or overflowing shapes.
pub fn OperandDescriptor::element_count(
  self : OperandDescriptor,
) -> Int32 raise Refused {
  let mut acc : Int64 = 1L
  for d in self.shape {
    if d < 0 {
      raise Refused("negative dimension in operand shape: \{d}")
    }
    acc = acc * d.to_int64()
    if acc > 2147483647L {
      raise Refused("operand element count overflows Int32")
    }
  }
  acc.to_int()
}

///|
/// Return the tensor size in bytes, using ceiling packing `(n + 1) / 2` for `Int4`/`Uint4`.
pub fn OperandDescriptor::byte_length(
  self : OperandDescriptor,
) -> Int32 raise Refused {
  let count = self.element_count().to_int64()
  let bytes = match self.data_type {
    Int4 | Uint4 => (count + 1L) / 2L
    _ => count * self.data_type.byte_size().to_int64()
  }
  if bytes > 2147483647L {
    raise Refused("operand byte length overflows Int32")
  }
  bytes.to_int()
}

///|
/// Descriptor of an `MlTensor`, including its access and export flags.
#derive(Eq, @debug.Debug)
pub(all) struct TensorDescriptor {
  data_type : DataType
  shape : Array[Int32]
  readable : Bool
  writable : Bool
  exportable_to_gpu : Bool
}

///|
/// Create a tensor descriptor with the given flags and a copied shape.
pub fn TensorDescriptor::new(
  data_type~ : DataType,
  shape~ : Array[Int32],
  readable~ : Bool = true,
  writable~ : Bool = true,
  exportable_to_gpu~ : Bool = false,
) -> TensorDescriptor {
  { data_type, shape: shape.copy(), readable, writable, exportable_to_gpu, }
}

///|
/// Convert to an operand descriptor with the same data type and shape.
pub fn TensorDescriptor::to_operand(
  self : TensorDescriptor,
) -> OperandDescriptor {
  { data_type: self.data_type, shape: self.shape.copy(), }
}

///|
/// Return the number of elements described by this descriptor.
pub fn TensorDescriptor::element_count(
  self : TensorDescriptor,
) -> Int32 raise Refused {
  self.to_operand().element_count()
}

///|
/// Return the byte length described by this descriptor.
pub fn TensorDescriptor::byte_length(
  self : TensorDescriptor,
) -> Int32 raise Refused {
  self.to_operand().byte_length()
}

///|
/// Padding mode for `pad`.
#derive(Eq, @debug.Debug)
pub(all) enum PadMode {
  Constant
  Edge
  Reflection
}

///|
/// Pooling reduction kind for `pool2d`.
#derive(Eq, @debug.Debug)
pub(all) enum PoolKind {
  Max
  Average
  L2
}

///|
/// Interpolation mode for `resample2d`.
#derive(Eq, @debug.Debug)
pub(all) enum ResampleMode {
  NearestNeighbor
  Linear
}

///|
/// Options for `conv2d` and `conv_transpose2d` (NCHW layout).
#derive(Eq, @debug.Debug)
pub(all) struct ConvOptions {
  strides : Array[Int32]
  padding : Array[Int32]
  dilations : Array[Int32]
  groups : Int32
}

///|
/// Create convolution options with default unit stride, zero padding, unit dilation and 1 group.
pub fn ConvOptions::new(
  strides~ : Array[Int32] = [1, 1],
  padding~ : Array[Int32] = [0, 0, 0, 0],
  dilations~ : Array[Int32] = [1, 1],
  groups~ : Int32 = 1,
) -> ConvOptions {
  {
    strides: strides.copy(),
    padding: padding.copy(),
    dilations: dilations.copy(),
    groups,
  }
}

///|
/// Options for `pool2d` (NCHW layout).
#derive(Eq, @debug.Debug)
pub(all) struct PoolOptions {
  window : Array[Int32]
  strides : Array[Int32]
  padding : Array[Int32]
  dilations : Array[Int32]
}

///|
/// Create pooling options for a spatial window, stride, padding and dilation.
pub fn PoolOptions::new(
  window~ : Array[Int32] = [2, 2],
  strides~ : Array[Int32] = [1, 1],
  padding~ : Array[Int32] = [0, 0, 0, 0],
  dilations~ : Array[Int32] = [1, 1],
) -> PoolOptions {
  {
    window: window.copy(),
    strides: strides.copy(),
    padding: padding.copy(),
    dilations: dilations.copy(),
  }
}

///|
/// Operator kinds a compiled WebNN graph may contain.
#derive(Eq, @debug.Debug)
pub(all) enum OpKind {
  Add
  Sub
  Mul
  Div
  MatMul
  Relu
  Gelu
  Tanh
  Sigmoid
  Softmax(Int32)
  LayerNormalization(Float)
  Reshape(Array[Int32])
  Transpose(Array[Int32])
  ReduceSum(Int32)
  Exp
  Log
  Neg
  Sqrt
  Scale(Float)
  Where
  Clamp(Float, Float)
  ReduceMean(Int32)
  ReduceMax(Int32)
  ArgMax(Int32)
  QuantizeLinear(Float, Int32)
  DequantizeLinear(Float, Int32)
  QuantizeTensor
  DequantizeTensor
  Concat(Int32)
  Split(Int32, Array[Int32])
  Slice(Array[Int32], Array[Int32])
  Expand(Array[Int32])
  Gather(Int32)
  GatherElements(Int32)
  GatherNd
  ScatterElements(Int32)
  ScatterNd
  Pad(Array[Int32], PadMode, Float)
  Tile(Array[Int32])
  Triangular(Bool, Int32)
  Cast(DataType)
  ArgMin(Int32)
  ReduceMin(Int32)
  ReduceProd(Int32)
  ReduceL1(Int32)
  ReduceL2(Int32)
  ReduceLogSumExp(Int32)
  Conv2d(ConvOptions)
  ConvTranspose2d(ConvOptions)
  Pool2d(PoolKind, PoolOptions)
  Resample2d(ResampleMode, Array[Int32])
  Gemm(Float, Float, Bool, Bool)
  BatchNormalization(Float, Int32)
  InstanceNormalization(Float)
  Elu(Float)
  LeakyRelu(Float)
  HardSigmoid(Float, Float)
  HardSwish
  Softplus
  Prelu
  Lstm(Int32, Bool)
  Gru(Int32, Bool)
}
