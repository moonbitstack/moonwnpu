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
}

///|
/// Return the byte width of one element of this data type.
pub fn DataType::byte_size(self : DataType) -> Int32 {
  match self {
    Float32 | Int32 | Uint32 => 4
    Float16 => 2
    Int64 | Uint64 => 8
    Int8 | Uint8 => 1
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
/// Return the tensor size in bytes, refusing shapes that overflow Int32.
pub fn OperandDescriptor::byte_length(
  self : OperandDescriptor,
) -> Int32 raise Refused {
  let count = self.element_count().to_int64()
  let bytes = count * self.data_type.byte_size().to_int64()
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
/// Supported data types and maximum rank for a category of operators.
#derive(Eq, @debug.Debug)
pub(all) struct OpLimits {
  data_types : Array[DataType]
  max_rank : Int32
}

///|
/// Create operator limits with default Float32/Float16/Int32 support and rank 8.
pub fn OpLimits::new(
  data_types~ : Array[DataType] = [Float32, Float16, Int32],
  max_rank~ : Int32 = 8,
) -> OpLimits {
  { data_types: data_types.copy(), max_rank, }
}

///|
/// Operator support limits reported by an `NpuDriver`.
#derive(Eq, @debug.Debug)
pub(all) struct OpSupportLimits {
  preferred_input_layout : String
  max_tensor_byte_length : Int64
  input : OpLimits
  output : OpLimits
  add : OpLimits
  matmul : OpLimits
  softmax : OpLimits
  layer_normalization : OpLimits
}

///|
/// Return the default WebNN-style limits: NCHW layout, Float32/Float16 operators, rank 4 softmax and normalization.
pub fn OpSupportLimits::default_limits() -> OpSupportLimits {
  let common = OpLimits::new()
  {
    preferred_input_layout: "nchw",
    max_tensor_byte_length: 2147483647L,
    input: common,
    output: common,
    add: common,
    matmul: common,
    softmax: OpLimits::new(data_types=[Float32, Float16], max_rank=4),
    layer_normalization: OpLimits::new(
      data_types=[Float32, Float16],
      max_rank=4,
    ),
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
}

///|
/// A named graph input and its operand descriptor.
#derive(Eq, @debug.Debug)
pub struct GraphInput {
  id : Int32
  name : String
  descriptor : OperandDescriptor
}

///|
/// Return the operand id assigned to this input.
pub fn GraphInput::id(self : GraphInput) -> Int32 {
  self.id
}

///|
/// Return the input name used when binding tensors.
pub fn GraphInput::name(self : GraphInput) -> String {
  self.name
}

///|
/// Return the operand descriptor of this input.
pub fn GraphInput::descriptor(self : GraphInput) -> OperandDescriptor {
  self.descriptor
}

///|
/// A constant operand and its raw little-endian bytes.
#derive(Eq, @debug.Debug)
pub struct GraphConstant {
  id : Int32
  descriptor : OperandDescriptor
  data : Bytes
}

///|
/// Return the operand id assigned to this constant.
pub fn GraphConstant::id(self : GraphConstant) -> Int32 {
  self.id
}

///|
/// Return the operand descriptor of this constant.
pub fn GraphConstant::descriptor(self : GraphConstant) -> OperandDescriptor {
  self.descriptor
}

///|
/// Return the constant payload bytes.
pub fn GraphConstant::data(self : GraphConstant) -> Bytes {
  self.data
}

///|
/// One operator node in a compiled graph.
#derive(Eq, @debug.Debug)
pub struct GraphNode {
  op : OpKind
  inputs : Array[Int32]
  output : Int32
  descriptor : OperandDescriptor
}

///|
/// Return the operator executed by this node.
pub fn GraphNode::op(self : GraphNode) -> OpKind {
  self.op
}

///|
/// Return the operand ids consumed by this node.
pub fn GraphNode::inputs(self : GraphNode) -> Array[Int32] {
  self.inputs
}

///|
/// Return the operand id produced by this node.
pub fn GraphNode::output(self : GraphNode) -> Int32 {
  self.output
}

///|
/// Return the output descriptor of this node.
pub fn GraphNode::descriptor(self : GraphNode) -> OperandDescriptor {
  self.descriptor
}

///|
/// A named graph output and its operand descriptor.
#derive(Eq, @debug.Debug)
pub struct GraphOutput {
  id : Int32
  name : String
  descriptor : OperandDescriptor
}

///|
/// Return the operand id of this output.
pub fn GraphOutput::id(self : GraphOutput) -> Int32 {
  self.id
}

///|
/// Return the output name used when binding tensors.
pub fn GraphOutput::name(self : GraphOutput) -> String {
  self.name
}

///|
/// Return the operand descriptor of this output.
pub fn GraphOutput::descriptor(self : GraphOutput) -> OperandDescriptor {
  self.descriptor
}

///|
/// A compiled, driver-approved graph ready for dispatch.
pub struct CompiledGraph {
  inputs : Array[GraphInput]
  constants : Array[GraphConstant]
  nodes : Array[GraphNode]
  outputs : Array[GraphOutput]
  driver_name : String
}

///|
/// Return the graph inputs in declaration order.
pub fn CompiledGraph::inputs(self : CompiledGraph) -> Array[GraphInput] {
  self.inputs
}

///|
/// Return the graph constants in declaration order.
pub fn CompiledGraph::constants(self : CompiledGraph) -> Array[GraphConstant] {
  self.constants
}

///|
/// Return the operator nodes in topological order.
pub fn CompiledGraph::nodes(self : CompiledGraph) -> Array[GraphNode] {
  self.nodes
}

///|
/// Return the declared graph outputs.
pub fn CompiledGraph::outputs(self : CompiledGraph) -> Array[GraphOutput] {
  self.outputs
}

///|
/// Return the name of the driver that compiled this graph.
pub fn CompiledGraph::driver_name(self : CompiledGraph) -> String {
  self.driver_name
}
