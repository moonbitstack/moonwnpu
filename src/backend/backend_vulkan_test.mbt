// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "WnpuBackend + Context::from_wgpu live Vulkan lavapipe interop and heterogeneous execution" {
  let live = @env.get_env_var("MOONWNPU_VULKAN_LIVE") is Some(_)
  let vk = @vulkan.open()
  if !vk.available() {
    if live {
      abort(
        "MOONWNPU_VULKAN_LIVE is set but Vulkan is unavailable: " + vk.reason(),
      )
    }
    return
  }
  let adapter = @moonwgpu.Instance::new(backend=vk).request_adapter()
  println("Vulkan adapter: \{adapter.info().device}")
  let device = adapter.request_device()

  try {
    // 1. Live Vulkan buffer export/import round-trip through Context::from_wgpu
    let ctx = @moonwnpu.Context::from_wgpu(device)
    let t = ctx.create_tensor(
      @moonwnpu.TensorDescriptor::new(
        data_type=@moonwnpu.Float32,
        shape=[2, 2],
        exportable_to_gpu=true,
      ),
    )
    ctx.write_tensor(t, @moonwnpu.bytes_from_f32([0.5F, -1.25F, 2.75F, 4.5F]))
    let vk_buf = ctx.export_to_wgpu(t)
    let roundtrip = ctx.from_wgpu_buffer(
      vk_buf,
      @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
    )
    let got_rt = @moonwnpu.f32_from_bytes(ctx.read_tensor(roundtrip))
    assert_eq(got_rt, [0.5F, -1.25F, 2.75F, 4.5F])

    // 2. Heterogeneous [WnpuBackend, Wgpu, Cpu] graph matching Cpu
    let wnpu : &@ggml_backend.Backend = @backend.WnpuBackend::new(ctx)
    let gpu : &@ggml_backend.Backend = @wgpu.Wgpu::new(
      device,
      adapter_name=adapter.info().device,
    )
    let cpu : &@ggml_backend.Backend = @cpu.cpu

    let build = fn() -> (@graph.Graph, @tensor.Tensor, @tensor.Tensor) raise @tensor.Refused {
      let gctx = @graph.Ctx::new()
      let a = gctx.input(
        @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, 2.0F, -0.5F, 1.5F]),
      )
      let b = gctx.input(
        @tensor.Tensor::from_f32(ne=[2, 2], data=[0.5F, -1.0F, 2.0F, 0.25F]),
      )
      let probs = gctx.output(
        gctx.soft_max(gctx.gelu(gctx.mul_mat(a, b)), scale=1.0F),
      )
      let top = gctx.output(gctx.argmax(probs))
      (gctx.graph(), probs, top)
    }

    let (g_het, p_het, t_het) = build()
    let s_het = @sched.Sched::fresh(backends=[wnpu, gpu, cpu])
    s_het.compute(graph=g_het)
    let got_p = @tensor.Tensor::of_bytes(
      dtype=@tensor.F32,
      ne=p_het.ne(),
      bytes=s_het.read_back(p_het),
    ).to_f32()
    let got_t = @tensor.Tensor::of_bytes(
      dtype=@tensor.I32,
      ne=t_het.ne(),
      bytes=s_het.read_back(t_het),
    ).to_i32()

    let (g_cpu, p_cpu, t_cpu) = build()
    let s_cpu = @sched.Sched::fresh(backends=[cpu])
    s_cpu.compute(graph=g_cpu)
    let want_p = p_cpu.to_f32()
    for i in 0..<want_p.length() {
      assert_true((got_p[i] - want_p[i]).abs() < 1.0e-4F)
    }
    assert_eq(got_t, t_cpu.to_i32())
  } catch {
    err => abort("live Vulkan test failed: " + Show::to_string(err))
  }
}
