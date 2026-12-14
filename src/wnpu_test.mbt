// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
struct CustomTagDriver {
  inner : @moonwnpu.RefNpuDriver
}

///|
impl @moonwnpu.NpuDriver for CustomTagDriver with fn name(_self) {
  "custom-tag-npu"
}

///|
impl @moonwnpu.NpuDriver for CustomTagDriver with fn available(self) {
  @moonwnpu.NpuDriver::available(self.inner)
}

///|
impl @moonwnpu.NpuDriver for CustomTagDriver with fn limits(self) {
  @moonwnpu.NpuDriver::limits(self.inner)
}

///|
impl @moonwnpu.NpuDriver for CustomTagDriver with fn compile(self, g) {
  @moonwnpu.NpuDriver::compile(self.inner, g)
}

///|
impl @moonwnpu.NpuDriver for CustomTagDriver with fn dispatch(
  self,
  g,
  inputs,
  outputs,
) {
  @moonwnpu.NpuDriver::dispatch(self.inner, g, inputs, outputs)
}

///|
test "GraphBuilder and Context::reference execute matmul+add+gelu+softmax" {
  let ctx = @moonwnpu.Context::reference()
  assert_eq(ctx.available(), true)
  let builder = @moonwnpu.GraphBuilder::new(ctx)
  let x = builder.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let w = builder.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
    @moonwnpu.bytes_from_f32([1.0F, 0.0F, 0.0F, 2.0F]),
  )
  let b = builder.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
    @moonwnpu.bytes_from_f32([0.5F, -1.0F]),
  )
  let y = builder.softmax(builder.gelu(builder.add(builder.matmul(x, w), b)))
  let graph = builder.build({ "y": y })

  let in_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let out_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([1.0F, 1.0F]))
  ctx.dispatch(graph, { "x": in_t }, { "y": out_t })
  let got = @moonwnpu.f32_from_bytes(ctx.read_tensor(out_t))
  assert_eq(got.length(), 2)
  assert_true((got[0] + got[1] - 1.0F).abs() < 1.0e-5F)
  assert_true(got[0] > 0.5F && got[1] > 0.0F)
}

///|
test "export_to_wgpu and from_wgpu_buffer round-trip on Memory HAL and enforce flags" {
  let mem = @memory.Backend::new()
  let device = @moonwgpu.Instance::new(backend=mem)
    .request_adapter()
    .request_device()
  let ctx = @moonwnpu.Context::from_wgpu(device)

  let t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(
      data_type=@moonwnpu.Float32,
      shape=[4],
      exportable_to_gpu=true,
    ),
  )
  ctx.write_tensor(t, @moonwnpu.bytes_from_f32([1.5F, -2.5F, 3.25F, 4.0F]))
  let gpu_buf = ctx.export_to_wgpu(t)
  assert_eq(t.is_exported(), true)

  // Double export and host read while exported must refuse.
  let double_exp = try {
    ignore(ctx.export_to_wgpu(t))
    false
  } catch {
    @moonwnpu.Refused(_) => true
  }
  assert_true(double_exp)

  let read_exported = try {
    ignore(ctx.read_tensor(t))
    false
  } catch {
    @moonwnpu.Refused(_) => true
  }
  assert_true(read_exported)

  let imported = ctx.from_wgpu_buffer(
    gpu_buf,
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  let vals = @moonwnpu.f32_from_bytes(ctx.read_tensor(imported))
  assert_eq(vals, [1.5F, -2.5F, 3.25F, 4.0F])

  // Non-exportable, non-readable, non-writable, destroyed refusals.
  let non_exp = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(
      data_type=@moonwnpu.Float32,
      shape=[2],
      readable=false,
      writable=false,
      exportable_to_gpu=false,
    ),
  )
  let exp_refused = try {
    ignore(ctx.export_to_wgpu(non_exp))
    false
  } catch {
    @moonwnpu.Refused(_) => true
  }
  assert_true(exp_refused)

  let read_refused = try {
    ignore(ctx.read_tensor(non_exp))
    false
  } catch {
    @moonwnpu.Refused(_) => true
  }
  assert_true(read_refused)

  let write_refused = try {
    ctx.write_tensor(non_exp, @moonwnpu.bytes_from_f32([1.0F, 2.0F]))
    false
  } catch {
    @moonwnpu.Refused(_) => true
  }
  assert_true(write_refused)

  t.destroy()
  assert_eq(t.is_destroyed(), true)
}

///|
test "custom NpuDriver seam and unavailable from_navigator refusal" {
  let custom : CustomTagDriver = { inner: @moonwnpu.RefNpuDriver::new(), }
  let ctx = @moonwnpu.Context::from_driver(custom)
  assert_eq(ctx.driver_name(), "custom-tag-npu")
  assert_eq(ctx.available(), true)

  // On non-browser runtimes, from_navigator refuses cleanly.
  if !@moonwnpu.webnn_available() {
    let refused = try {
      ignore(@moonwnpu.Context::from_navigator())
      false
    } catch {
      @moonwnpu.Refused(_) => true
    }
    assert_true(refused)
  }
}
