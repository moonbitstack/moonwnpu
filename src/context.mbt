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
  mut host_readback_bytes : Int64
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
  let driver = navigator_driver(options)
  {
    driver,
    opts: options,
    wgpu: None,
    lost: false,
    next_tensor_id: 1,
    zero_copy_exports: 0,
    host_copy_bytes: 0L,
    host_readback_bytes: 0L,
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
    host_readback_bytes: 0L,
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
    host_readback_bytes: 0L,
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
    host_readback_bytes: 0L,
  }
}

///|
/// Number of tensors exported to `moonwgpu` via zero-copy handoff.
pub fn Context::zero_copy_exports(self : Context) -> Int32 {
  self.zero_copy_exports
}

///|
/// Host bytes copied during `export_to_wgpu` / `export_shared_buffer` handoffs (0 on zero-copy path).
pub fn Context::host_copy_bytes(self : Context) -> Int64 {
  self.host_copy_bytes
}

///|
/// Host bytes read back from device-resident tensors via `read_tensor` / `read_tensor_into`.
pub fn Context::host_readback_bytes(self : Context) -> Int64 {
  self.host_readback_bytes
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
  defer self.destroy_tensor(tensor)
  f(tensor)
}

///|
/// Allocate a zero-initialized device-resident tensor described by `descriptor`.
pub fn Context::create_tensor(
  self : Context,
  descriptor : TensorDescriptor,
) -> MlTensor raise Refused {
  if self.lost {
    raise Refused("context is lost")
  }
  ignore(descriptor.byte_length())
  let id = self.next_tensor_id
  self.next_tensor_id = self.next_tensor_id + 1
  let handle = DriverTensorHandle::new(id~, driver_name=self.driver.name())
  self.driver.create_tensor(handle, descriptor)
  {
    id,
    descriptor,
    handle,
    exported: false,
    destroyed: false,
    wgpu_buf: None,
    shared: None,
  }
}

///|
/// Destroy a tensor and notify the bound driver to release its device allocation.
pub fn Context::destroy_tensor(self : Context, tensor : MlTensor) -> Unit {
  if !tensor.destroyed {
    self.driver.destroy_tensor(tensor.handle)
    tensor.destroy()
  }
}

///|
/// Write bytes into a writable, non-exported resident tensor after checking the exact byte length.
pub fn Context::write_tensor(
  self : Context,
  tensor : MlTensor,
  data : Bytes,
) -> Unit raise Refused {
  self.write_tensor_view(tensor, data[:])
}

///|
/// Write a `BytesView` into a writable, non-exported resident tensor with zero extra slicing copy.
pub fn Context::write_tensor_view(
  self : Context,
  tensor : MlTensor,
  data : BytesView,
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
  self.driver.write_tensor(tensor.handle, data)
}

///|
/// Read bytes from a readable, non-exported resident tensor.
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
  let byte_len = tensor.descriptor.byte_length()
  let bytes = self.driver.read_tensor(tensor.handle, byte_len)
  self.host_readback_bytes = self.host_readback_bytes +
    bytes.length().to_int64()
  bytes
}

///|
/// Read a resident tensor into a caller-owned mutable byte slice.
pub fn Context::read_tensor_into(
  self : Context,
  tensor : MlTensor,
  dst : @slice.MutByteSlice,
) -> Int32 raise Refused {
  let bytes = self.read_tensor(tensor)
  if dst.length() < bytes.length() {
    raise Refused(
      "read_tensor_into destination too small: need \{bytes.length()}, got \{dst.length()}",
    )
  }
  for i in 0..<bytes.length() {
    dst[i] = bytes[i]
  }
  bytes.length()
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
