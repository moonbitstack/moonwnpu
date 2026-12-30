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
  fn create_tensor(Self, DriverTensorHandle, TensorDescriptor) -> Unit raise Refused = _
  fn write_tensor(Self, DriverTensorHandle, BytesView) -> Unit raise Refused = _
  fn read_tensor(Self, DriverTensorHandle, Int32) -> Bytes raise Refused = _
  fn destroy_tensor(Self, DriverTensorHandle) -> Unit = _
}

///|
/// Default no-op device tensor allocation for custom drivers managing handles externally.
impl NpuDriver with fn create_tensor(_self, _handle, _desc) {
  ()
}

///|
/// Default host write rejection for custom drivers without resident tensor storage.
impl NpuDriver with fn write_tensor(_self, _handle, _data) {
  raise Refused("driver does not implement resident write_tensor")
}

///|
/// Default host read rejection for custom drivers without resident tensor storage.
impl NpuDriver with fn read_tensor(_self, _handle, _byte_len) {
  raise Refused("driver does not implement resident read_tensor")
}

///|
/// Default no-op device tensor release for custom drivers.
impl NpuDriver with fn destroy_tensor(_self, _handle) {
  ()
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
fn shape_elements(shape : Array[Int32]) -> Int32 {
  let mut acc = 1
  for d in shape {
    acc = acc * d
  }
  acc
}

///|
fn norm_axis(rank : Int32, axis : Int32) -> Int32 raise Refused {
  let ax = if axis < 0 { rank + axis } else { axis }
  if ax < 0 || ax >= rank {
    raise Refused("axis out of bounds: \{axis} for rank \{rank}")
  }
  ax
}

///|
fn conv_out_dim(
  in_size : Int32,
  k : Int32,
  stride : Int32,
  pad_before : Int32,
  pad_after : Int32,
  dilation : Int32,
) -> Int32 raise Refused {
  if stride <= 0 || dilation <= 0 || k <= 0 {
    raise Refused("conv/pool kernel, stride and dilation must be positive")
  }
  let eff_k = dilation * (k - 1) + 1
  let num = in_size + pad_before + pad_after - eff_k
  if num < 0 {
    raise Refused("conv/pool output dimension would be negative")
  }
  num / stride + 1
}
