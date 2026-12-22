// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "NP06/NP08/NP10: composite Silu/SwiGlu/RmsNorm match CPU and extended WebNN ops run" {
  let ctx = @moonwnpu.Context::reference()
  let wnpu = @backend.WnpuBackend::new(ctx)

  // Compare Silu, SwiGlu, RmsNorm on WnpuBackend vs @cpu.cpu
  let c1 = @graph.Ctx::new()
  let x = c1.input(
    @tensor.Tensor::from_f32(ne=[4], data=[-1.0F, 0.5F, 1.5F, 2.0F]),
  )
  let gate = c1.input(
    @tensor.Tensor::from_f32(ne=[4], data=[2.0F, -1.0F, 0.5F, 3.0F]),
  )
  let y_silu = c1.output(c1.silu(x))
  let y_swiglu = c1.output(c1.swiglu(x, gate))
  let y_rms = c1.output(c1.rms_norm(x, eps=1.0e-5F))
  let s_wnpu = @sched.Sched::fresh(backends=[wnpu])
  s_wnpu.compute(graph=c1.graph())
  let w_silu = @moonwnpu.f32_from_bytes(
    @ggml_backend.Backend::read_back(wnpu, y_silu),
  )
  let w_swiglu = @moonwnpu.f32_from_bytes(
    @ggml_backend.Backend::read_back(wnpu, y_swiglu),
  )
  let w_rms = @moonwnpu.f32_from_bytes(
    @ggml_backend.Backend::read_back(wnpu, y_rms),
  )

  let c2 = @graph.Ctx::new()
  let x2 = c2.input(
    @tensor.Tensor::from_f32(ne=[4], data=[-1.0F, 0.5F, 1.5F, 2.0F]),
  )
  let gate2 = c2.input(
    @tensor.Tensor::from_f32(ne=[4], data=[2.0F, -1.0F, 0.5F, 3.0F]),
  )
  let r_silu = c2.output(c2.silu(x2))
  let r_swiglu = c2.output(c2.swiglu(x2, gate2))
  let r_rms = c2.output(c2.rms_norm(x2, eps=1.0e-5F))
  let s_cpu = @sched.Sched::fresh(backends=[@cpu.cpu])
  s_cpu.compute(graph=c2.graph())
  for i in 0..<4 {
    assert_true((w_silu[i] - r_silu.to_f32()[i]).abs() < 1.0e-5F)
    assert_true((w_swiglu[i] - r_swiglu.to_f32()[i]).abs() < 1.0e-5F)
    assert_true((w_rms[i] - r_rms.to_f32()[i]).abs() < 1.0e-5F)
  }

  // Extended GraphBuilder ops on RefNpuDriver
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let in_a = b.input(
    "a",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  let clamped = b.clamp(in_a, lo=0.0F, hi=2.0F)
  let q = b.quantize_linear(clamped, scale=0.5F, zero_point=1)
  let dq = b.dequantize_linear(q, scale=0.5F, zero_point=1)
  let mean_op = b.reduce_mean(clamped, axis=0)
  let max_op = b.reduce_max(clamped, axis=0)
  let graph = b.build(Map([("dq", dq), ("mean", mean_op), ("max", max_op)]))
  let ta = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  ctx.write_tensor(ta, @moonwnpu.bytes_from_f32([-3.0F, 0.5F, 1.5F, 5.0F]))
  let t_dq = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  let t_mean = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1]),
  )
  let t_max = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1]),
  )
  ctx.dispatch(
    graph,
    Map([("a", ta)]),
    Map([("dq", t_dq), ("mean", t_mean), ("max", t_max)]),
  )
  let dq_vals = @moonwnpu.f32_from_bytes(ctx.read_tensor(t_dq))
  assert_eq(dq_vals, [0.0F, 0.5F, 1.5F, 2.0F])
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t_mean)), [1.0F])
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t_max)), [2.0F])
  assert_eq(ctx.host_copy_bytes(), 0L)
}
