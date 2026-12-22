// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A WebNN execution context bound to an `NpuDriver` and an optional `moonwgpu` device.
pub struct Context {
  driver : &NpuDriver
  opts : ContextOptions
  wgpu : @moonwgpu.Device?
  mut lost : Bool
  mut next_tensor_id : Int32
  mut zero_copy_exports : Int32
  host_copy_bytes : Int64
}

///|
/// Create a context backed by the runtime's `navigator.ml`, refusing when it is unavailable.
pub fn Context::from_navigator(
  options~ : ContextOptions = ContextOptions::new(),
) -> Context raise Refused {
  if !webnn_available() {
    raise Refused(
      "WebNN navigator.ml is unavailable on this runtime; use Context::reference or Context::from_driver",
    )
  }
  {
    driver: RefNpuDriver::new(name="webnn-navigator"),
    opts: options,
    wgpu: None,
    lost: false,
    next_tensor_id: 1,
    zero_copy_exports: 0,
    host_copy_bytes: 0L,
  }
}

///|
/// Create a context that shares tensors with a `@moonwgpu.Device` for zero-copy export.
pub fn Context::from_wgpu(
  device : @moonwgpu.Device,
  options~ : ContextOptions = ContextOptions::new(device_type=Gpu),
  driver~ : &NpuDriver = RefNpuDriver::new(name="webnn-wgpu"),
) -> Context {
  {
    driver,
    opts: options,
    wgpu: Some(device),
    lost: false,
    next_tensor_id: 1,
    zero_copy_exports: 0,
    host_copy_bytes: 0L,
  }
}

///|
/// Create a context around a custom `NpuDriver`, optionally attaching a `moonwgpu` device.
pub fn Context::from_driver(
  driver : &NpuDriver,
  options~ : ContextOptions = ContextOptions::new(),
  wgpu_device? : @moonwgpu.Device,
) -> Context {
  {
    driver,
    opts: options,
    wgpu: wgpu_device,
    lost: false,
    next_tensor_id: 1,
    zero_copy_exports: 0,
    host_copy_bytes: 0L,
  }
}

///|
/// Create a deterministic reference context backed by `RefNpuDriver`.
pub fn Context::reference(
  options~ : ContextOptions = ContextOptions::new(),
  wgpu_device? : @moonwgpu.Device,
) -> Context {
  {
    driver: RefNpuDriver::new(),
    opts: options,
    wgpu: wgpu_device,
    lost: false,
    next_tensor_id: 1,
    zero_copy_exports: 0,
    host_copy_bytes: 0L,
  }
}

///|
/// Number of tensors exported to `moonwgpu` via zero-copy handoff.
pub fn Context::zero_copy_exports(self : Context) -> Int32 {
  self.zero_copy_exports
}

///|
/// Host bytes copied during `export_to_wgpu` handoffs (0 on zero-copy path).
pub fn Context::host_copy_bytes(self : Context) -> Int64 {
  self.host_copy_bytes
}

///|
/// Return whether the context is live and its driver is available.
pub fn Context::available(self : Context) -> Bool {
  !self.lost && self.driver.available()
}

///|
/// Return the name of the bound driver.
pub fn Context::driver_name(self : Context) -> String {
  self.driver.name()
}

///|
/// Return the operator limits advertised by the bound driver.
pub fn Context::op_support_limits(self : Context) -> OpSupportLimits {
  self.driver.limits()
}

///|
/// Return the options this context was created with.
pub fn Context::options(self : Context) -> ContextOptions {
  self.opts
}

///|
/// Return the attached `moonwgpu` device, if any.
pub fn Context::wgpu_device(self : Context) -> @moonwgpu.Device? {
  self.wgpu
}

///|
/// Return whether the context has been destroyed.
pub fn Context::is_lost(self : Context) -> Bool {
  self.lost
}

///|
/// Mark the context as lost; subsequent operations refuse.
pub fn Context::destroy(self : Context) -> Unit {
  self.lost = true
}

///|
/// Create a reference `Context`, pass it to `f`, and destroy it via `defer`
/// even if `f` raises.
#callsite(autofill(loc))
pub fn[R] with_context(
  options~ : ContextOptions = ContextOptions::new(),
  f : (Context) -> R raise,
  loc~ : SourceLoc,
) -> R raise {
  ignore(loc)
  let ctx = Context::reference(options~)
  defer ctx.destroy()
  f(ctx)
}

///|
/// Create an `MlTensor`, pass it to `f`, and destroy it via `defer` even if `f` raises.
#callsite(autofill(loc))
pub fn[R] Context::with_tensor(
  self : Context,
  descriptor : TensorDescriptor,
  f : (MlTensor) -> R raise,
  loc~ : SourceLoc,
) -> R raise {
  ignore(loc)
  let tensor = self.create_tensor(descriptor)
  defer tensor.destroy()
  f(tensor)
}

///|
/// Allocate a zero-initialized tensor described by `descriptor`.
pub fn Context::create_tensor(
  self : Context,
  descriptor : TensorDescriptor,
) -> MlTensor raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  let byte_len = descriptor.byte_length()
  let id = self.next_tensor_id
  self.next_tensor_id = self.next_tensor_id + 1
  {
    id,
    descriptor,
    data: Bytes::make(byte_len, b'\x00'),
    exported: false,
    destroyed: false,
    wgpu_buf: None,
  }
}

///|
/// Write bytes into a writable, non-exported tensor after checking the exact byte length.
pub fn Context::write_tensor(
  self : Context,
  tensor : MlTensor,
  data : Bytes,
) -> Unit raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if tensor.destroyed {
    raise Refused("cannot write to destroyed MlTensor")
  }
  if tensor.exported {
    raise Refused("cannot write to MlTensor already exported to GPU")
  }
  if !tensor.descriptor.writable {
    raise Refused("MlTensor is not writable")
  }
  let expected = tensor.descriptor.byte_length()
  if data.length() != expected {
    raise Refused(
      "write_tensor byte length mismatch: expected \{expected}, got \{data.length()}",
    )
  }
  tensor.data = data
}

///|
/// Read bytes from a readable, non-exported tensor.
pub fn Context::read_tensor(
  self : Context,
  tensor : MlTensor,
) -> Bytes raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  if tensor.destroyed {
    raise Refused("cannot read from destroyed MlTensor")
  }
  if tensor.exported {
    raise Refused("cannot read MlTensor currently exported to GPU")
  }
  if !tensor.descriptor.readable {
    raise Refused("MlTensor is not readable")
  }
  tensor.data
}

///|
/// Execute a compiled graph with the given input and output tensor bindings.
pub fn Context::dispatch(
  self : Context,
  graph : CompiledGraph,
  inputs : Map[String, MlTensor],
  outputs : Map[String, MlTensor],
) -> Unit raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  self.driver.dispatch(graph, inputs, outputs)
}

///|
/// Export an `exportable_to_gpu` tensor to a `moonwgpu` storage buffer and mark it exported.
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
  let upload_bytes = if raw_len == size {
    tensor.data
  } else {
    let padded = FixedArray::make(size, b'\x00')
    for i in 0..<raw_len {
      padded[i] = tensor.data[i]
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
/// Import a `moonwgpu` buffer into a new tensor by copying it back through a staging buffer.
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
  tensor.data = bytes
  tensor
}
