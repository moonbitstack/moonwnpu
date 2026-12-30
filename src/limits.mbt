// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Supported data types and rank bounds for a category of operators.
#derive(Eq, @debug.Debug)
pub(all) struct OpLimits {
  data_types : Array[DataType]
  min_rank : Int32
  max_rank : Int32
}

///|
/// Create operator limits with default Float32/Float16/Int32 support and rank `[0, 8]`.
pub fn OpLimits::new(
  data_types~ : Array[DataType] = [Float32, Float16, Int32],
  min_rank~ : Int32 = 0,
  max_rank~ : Int32 = 8,
) -> OpLimits {
  { data_types: data_types.copy(), min_rank, max_rank, }
}

///|
/// Return whether this limit accepts the given `data_type` and tensor `rank`.
pub fn OpLimits::supports(
  self : OpLimits,
  data_type : DataType,
  rank : Int32,
) -> Bool {
  if rank < self.min_rank || rank > self.max_rank {
    return false
  }
  for dt in self.data_types {
    if dt == data_type {
      return true
    }
  }
  false
}

///|
/// Return a stable string key for an operator kind used in limit lookup tables.
pub fn op_limit_key(op : OpKind) -> String {
  match op {
    Add => "add"
    Sub => "sub"
    Mul => "mul"
    Div => "div"
    MatMul => "matmul"
    Relu => "relu"
    Gelu => "gelu"
    Tanh => "tanh"
    Sigmoid => "sigmoid"
    Softmax(_) => "softmax"
    LayerNormalization(_) => "layerNormalization"
    Reshape(_) => "reshape"
    Transpose(_) => "transpose"
    ReduceSum(_) => "reduceSum"
    Exp => "exp"
    Log => "log"
    Neg => "neg"
    Sqrt => "sqrt"
    Scale(_) => "scale"
    Where => "where"
    Clamp(_, _) => "clamp"
    ReduceMean(_) => "reduceMean"
    ReduceMax(_) => "reduceMax"
    ArgMax(_) => "argMax"
    QuantizeLinear(_, _) | QuantizeTensor => "quantizeLinear"
    DequantizeLinear(_, _) | DequantizeTensor => "dequantizeLinear"
    Concat(_) => "concat"
    Split(_, _) => "split"
    Slice(_, _) => "slice"
    Expand(_) => "expand"
    Gather(_) => "gather"
    GatherElements(_) => "gatherElements"
    GatherNd => "gatherND"
    ScatterElements(_) => "scatterElements"
    ScatterNd => "scatterND"
    Pad(_, _, _) => "pad"
    Tile(_) => "tile"
    Triangular(_, _) => "triangular"
    Cast(_) => "cast"
    ArgMin(_) => "argMin"
    ReduceMin(_) => "reduceMin"
    ReduceProd(_) => "reduceProd"
    ReduceL1(_) => "reduceL1"
    ReduceL2(_) => "reduceL2"
    ReduceLogSumExp(_) => "reduceLogSumExp"
    Conv2d(_) => "conv2d"
    ConvTranspose2d(_) => "convTranspose2d"
    Pool2d(_, _) => "pool2d"
    Resample2d(_, _) => "resample2d"
    Gemm(_, _, _, _) => "gemm"
    BatchNormalization(_, _) => "batchNormalization"
    InstanceNormalization(_) => "instanceNormalization"
    Elu(_) => "elu"
    LeakyRelu(_) => "leakyRelu"
    HardSigmoid(_, _) => "hardSigmoid"
    HardSwish => "hardSwish"
    Softplus => "softplus"
    Prelu => "prelu"
    Lstm(_, _) => "lstm"
    Gru(_, _) => "gru"
  }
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
  table : Map[String, OpLimits]
}

///|
/// Return the default WebNN-style limits across all operators.
pub fn OpSupportLimits::default_limits() -> OpSupportLimits {
  let common = OpLimits::new()
  let quant_types : Array[DataType] = [
    Float32,
    Float16,
    Int32,
    Int8,
    Uint8,
    Int4,
    Uint4,
  ]
  let table : Map[String, OpLimits] = Map([])
  table["softmax"] = OpLimits::new(data_types=[Float32, Float16], max_rank=4)
  table["layerNormalization"] = OpLimits::new(
    data_types=[Float32, Float16],
    max_rank=4,
  )
  table["quantizeLinear"] = OpLimits::new(data_types=quant_types, max_rank=8)
  table["dequantizeLinear"] = OpLimits::new(data_types=quant_types, max_rank=8)
  table["conv2d"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=4,
    max_rank=4,
  )
  table["convTranspose2d"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=4,
    max_rank=4,
  )
  table["pool2d"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=4,
    max_rank=4,
  )
  table["resample2d"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=4,
    max_rank=4,
  )
  table["batchNormalization"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=1,
    max_rank=5,
  )
  table["instanceNormalization"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=4,
    max_rank=4,
  )
  table["gemm"] = OpLimits::new(
    data_types=[Float32, Float16],
    min_rank=2,
    max_rank=2,
  )
  table["cast"] = OpLimits::new(
    data_types=[
      Float32,
      Float16,
      Int32,
      Uint32,
      Int64,
      Uint64,
      Int8,
      Uint8,
      Int4,
      Uint4,
    ],
    max_rank=8,
  )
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
    table,
  }
}

///|
/// Return a copy of `self` with a custom limit registered for `op`.
pub fn OpSupportLimits::with_op_limit(
  self : OpSupportLimits,
  op : OpKind,
  limit : OpLimits,
) -> OpSupportLimits {
  let table = self.table.copy()
  table[op_limit_key(op)] = limit
  {
    preferred_input_layout: self.preferred_input_layout,
    max_tensor_byte_length: self.max_tensor_byte_length,
    input: self.input,
    output: self.output,
    add: match op {
      Add => limit
      _ => self.add
    },
    matmul: match op {
      MatMul => limit
      _ => self.matmul
    },
    softmax: match op {
      Softmax(_) => limit
      _ => self.softmax
    },
    layer_normalization: match op {
      LayerNormalization(_) => limit
      _ => self.layer_normalization
    },
    table,
  }
}

///|
/// Query the effective `OpLimits` for an operator kind.
pub fn OpSupportLimits::query_op(
  self : OpSupportLimits,
  op : OpKind,
) -> OpLimits {
  match self.table.get(op_limit_key(op)) {
    Some(lim) => lim
    None =>
      match op {
        Add => self.add
        MatMul => self.matmul
        Softmax(_) => self.softmax
        LayerNormalization(_) => self.layer_normalization
        _ => self.input
      }
  }
}

///|
/// Return whether `op` is supported for all provided operand descriptors under these limits.
pub fn OpSupportLimits::supports_node(
  self : OpSupportLimits,
  op : OpKind,
  operands : ArrayView[OperandDescriptor],
) -> Bool {
  let lim = self.query_op(op)
  for desc in operands {
    let rank = desc.shape.length()
    if !lim.supports(desc.data_type, rank) {
      return false
    }
    let bytes = desc.byte_length() catch { _ => return false }
    if bytes.to_int64() > self.max_tensor_byte_length {
      return false
    }
  }
  true
}
