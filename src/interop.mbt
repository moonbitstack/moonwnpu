// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Export an `exportable_to_gpu` resident tensor to a `@moonwgpu.Buffer` and mark it exported.
pub fn Context::export_to_wgpu(
  self : Context,
  tensor : MlTensor,
) -> @moonwgpu.Buffer raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if tensor.destroyed {
    raise Refused("cannot export destroyed MlTensor")
  }
  if !tensor.descriptor.exportable_to_gpu {
    raise Refused("MlTensor does not have exportable_to_gpu=true")
  }
  if tensor.exported {
    raise Refused("MlTensor is already exported to GPU")
  }
  let device = match self.wgpu {
    Some(d) => d
    None => raise Refused("Context has no WGPU device; use Context::from_wgpu")
  }
  let raw_len = tensor.descriptor.byte_length()
  let size = if raw_len < 4 { 4 } else { raw_len }
  let buf = device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size~,
      usage=@types.BufferUsages::storage() |
        @types.BufferUsages::copy_src() |
        @types.BufferUsages::copy_dst(),
    ),
  ) catch {
    err => raise Refused(err.message())
  }
  let raw_data = self.driver.read_tensor(tensor.handle, raw_len)
  let upload_bytes = if raw_len == size {
    raw_data
  } else {
    let padded = FixedArray::make(size, b'\x00')
    for i in 0..<raw_len {
      padded[i] = raw_data[i]
    }
    Bytes::from_array(padded[:])
  }
  device.queue().write_buffer(buffer=buf, offset=0, data=upload_bytes) catch {
    err => raise Refused(err.message())
  }
  tensor.exported = true
  tensor.wgpu_buf = Some(buf)
  self.zero_copy_exports = self.zero_copy_exports + 1
  buf
}

///|
/// Import a `@moonwgpu.Buffer` into a new resident tensor by reading through a staging buffer.
pub fn Context::from_wgpu_buffer(
  self : Context,
  buffer : @moonwgpu.Buffer,
  descriptor : TensorDescriptor,
) -> MlTensor raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  let device = match self.wgpu {
    Some(d) => d
    None => raise Refused("Context has no WGPU device; use Context::from_wgpu")
  }
  let raw_len = descriptor.byte_length()
  let size = if raw_len < 4 { 4 } else { raw_len }
  let staging = device.create_buffer(
    descriptor=@types.BufferDescriptor::new(
      size~,
      usage=@types.BufferUsages::copy_dst() | @types.BufferUsages::map_read(),
    ),
  ) catch {
    err => raise Refused(err.message())
  }
  let enc = device.create_command_encoder(label="moonwnpu_import")
  enc.copy_buffer_to_buffer(
    source=buffer,
    source_offset=0,
    destination=staging,
    destination_offset=0,
    size~,
  ) catch {
    err => raise Refused(err.message())
  }
  let cmd = enc.finish() catch { err => raise Refused(err.message()) }
  device.queue().submit(command_buffers=[cmd]) catch {
    err => raise Refused(err.message())
  }
  staging.map_read() catch {
    err => raise Refused(err.message())
  }
  let mapped = staging.get_mapped_range() catch {
    err => raise Refused(err.message())
  }
  staging.unmap()
  let bytes = if raw_len == size { mapped } else { mapped[:raw_len].to_owned() }
  let tensor = self.create_tensor(descriptor)
  self.driver.write_tensor(tensor.handle, bytes[:])
  tensor
}

///|
/// Export a resident `MlTensor` as a zero-copy `@moonwgpu/interop.SharedBufferHandle`.
/// Rejects destroyed, non-exportable, or already-exported tensors.
pub fn Context::export_shared_buffer(
  self : Context,
  tensor : MlTensor,
  backing? : @interop.SharedBacking,
) -> @interop.SharedBufferHandle raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if tensor.destroyed {
    raise Refused("cannot export destroyed MlTensor")
  }
  if !tensor.descriptor.exportable_to_gpu {
    raise Refused("MlTensor does not have exportable_to_gpu=true")
  }
  if tensor.exported {
    raise Refused("MlTensor is already exported to GPU")
  }
  let buf = self.export_to_wgpu(tensor)
  let byte_len = tensor.descriptor.byte_length().to_int64()
  let chosen = match backing {
    Some(b) => b
    None => @interop.WebGpuBuffer(id=buf.id().raw())
  }
  let handle = @interop.SharedBufferHandle::new(
    buffer=buf.id(),
    backing=chosen,
    byte_length=byte_len,
    usage=@types.BufferUsages::storage() |
      @types.BufferUsages::copy_src() |
      @types.BufferUsages::copy_dst(),
  )
  ignore(handle.mark_exported())
  tensor.shared = Some(handle)
  handle
}

///|
/// Reclaim a previously exported shared handle and return control of the tensor to the NPU context.
pub fn Context::reclaim_shared_buffer(
  self : Context,
  tensor : MlTensor,
) -> Unit raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if tensor.destroyed {
    raise Refused("cannot reclaim destroyed MlTensor")
  }
  match tensor.shared {
    Some(h) => {
      ignore(h.reclaim())
      tensor.shared = None
      tensor.exported = false
      tensor.wgpu_buf = None
    }
    None => raise Refused("MlTensor has no active shared buffer handle")
  }
}

///|
/// Import a `@moonwgpu/interop.SharedBufferHandle` into a new resident `MlTensor` with zero host copy metadata.
pub fn Context::import_shared_buffer(
  self : Context,
  handle : @interop.SharedBufferHandle,
  descriptor : TensorDescriptor,
) -> MlTensor raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if !handle.is_zero_copy() {
    raise Refused("shared buffer handle reports non-zero host_copy_bytes")
  }
  let want = descriptor.byte_length().to_int64()
  if handle.byte_length < want {
    raise Refused(
      "shared buffer too small: have \{handle.byte_length}, need \{want}",
    )
  }
  let tensor = self.create_tensor(descriptor)
  tensor.shared = Some(handle)
  tensor
}
