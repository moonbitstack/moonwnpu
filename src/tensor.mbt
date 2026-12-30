// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Opaque device-resident handle managed by an `NpuDriver`.
#derive(Eq, @debug.Debug)
pub struct DriverTensorHandle {
  id : Int32
  driver_name : String
  mut alive : Bool
}

///|
/// Create a live driver tensor handle.
pub fn DriverTensorHandle::new(
  id~ : Int32,
  driver_name~ : String,
) -> DriverTensorHandle {
  { id, driver_name, alive: true, }
}

///|
/// Return the driver-scoped identifier of this handle.
pub fn DriverTensorHandle::id(self : DriverTensorHandle) -> Int32 {
  self.id
}

///|
/// Return whether the backing device allocation is still live.
pub fn DriverTensorHandle::is_alive(self : DriverTensorHandle) -> Bool {
  self.alive
}

///|
/// An owned persistent device-resident tensor (`MLTensor`).
/// Payload bytes stay inside the bound `NpuDriver` rather than on the host struct.
pub struct MlTensor {
  id : Int32
  descriptor : TensorDescriptor
  handle : DriverTensorHandle
  mut exported : Bool
  mut destroyed : Bool
  mut wgpu_buf : @moonwgpu.Buffer?
  mut shared : @interop.SharedBufferHandle?
}

///|
/// Return the context-assigned identifier of this tensor.
pub fn MlTensor::id(self : MlTensor) -> Int32 {
  self.id
}

///|
/// Return the opaque driver handle backing this tensor.
pub fn MlTensor::handle(self : MlTensor) -> DriverTensorHandle {
  self.handle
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
/// Return the active shared GPU interop handle, if exported.
pub fn MlTensor::shared_handle(self : MlTensor) -> @interop.SharedBufferHandle? {
  self.shared
}

///|
/// Release the tensor handle and drop any exported GPU buffer reference.
pub fn MlTensor::destroy(self : MlTensor) -> Unit {
  self.destroyed = true
  self.handle.alive = false
  self.wgpu_buf = None
  match self.shared {
    Some(h) => {
      ignore(h.reclaim())
      self.shared = None
    }
    None => ()
  }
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
