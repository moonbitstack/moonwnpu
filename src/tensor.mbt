// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// An owned device-resident tensor backed by host bytes until exported.
pub struct MlTensor {
  id : Int32
  descriptor : TensorDescriptor
  mut data : Bytes
  mut exported : Bool
  mut destroyed : Bool
  mut wgpu_buf : @moonwgpu.Buffer?
}

///|
/// Return the context-assigned identifier of this tensor.
pub fn MlTensor::id(self : MlTensor) -> Int32 {
  self.id
}

///|
/// Return the descriptor this tensor was created from.
pub fn MlTensor::descriptor(self : MlTensor) -> TensorDescriptor {
  self.descriptor
}

///|
/// Return whether the tensor is currently exported to a GPU buffer.
pub fn MlTensor::is_exported(self : MlTensor) -> Bool {
  self.exported
}

///|
/// Return whether the tensor has been destroyed.
pub fn MlTensor::is_destroyed(self : MlTensor) -> Bool {
  self.destroyed
}

///|
/// Release the tensor and drop any exported GPU buffer reference.
pub fn MlTensor::destroy(self : MlTensor) -> Unit {
  self.destroyed = true
  self.wgpu_buf = None
}

///|
/// Encode Float32 values as little-endian bytes.
pub fn bytes_from_f32(values : Array[Float]) -> Bytes {
  let buf = Buffer(capacity=values.length() * 4)
  for v in values {
    @fixed.write_f32(buf, v, order=@fixed.Little)
  }
  buf.to_bytes()
}

///|
/// Decode little-endian bytes into Float32 values; refuses lengths that are not a multiple of four.
pub fn f32_from_bytes(bytes : Bytes) -> Array[Float] raise Refused {
  if bytes.length() % 4 != 0 {
    raise Refused("Float32 byte length must be a multiple of 4")
  }
  let count = bytes.length() / 4
  let cur = @slice.Cursor::of(bytes[:])
  let out : Array[Float] = []
  for _ in 0..<count {
    let v = cur.read_f32(order=@fixed.Little) catch {
      err => raise Refused(Show::to_string(err))
    }
    out.push(v)
  }
  out
}
