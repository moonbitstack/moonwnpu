// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn build_mlp_argmax_graph() -> (@graph.Graph, @tensor.Tensor, @tensor.Tensor) raise @tensor.Refused {
  let ctx = @graph.Ctx::new()
  // a: [K=3, M=2], b: [K=3, N=2] -> MulMat(a, b): [M=2, N=2]
  let a = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2], data=[
      1.0F,
      0.5F,
      -0.5F,
      0.25F,
      1.5F,
      0.0F,
    ]),
  )
  let b = ctx.input(
    @tensor.Tensor::from_f32(ne=[3, 2], data=[
      0.5F,
      1.0F,
      -1.0F,
      2.0F,
      -0.5F,
      0.25F,
    ]),
  )
  let bias = ctx.input(
    @tensor.Tensor::from_f32(ne=[2, 2], data=[0.1F, -0.2F, 0.3F, 0.4F]),
  )
  let probs = ctx.output(
    ctx.soft_max(ctx.gelu(ctx.add(ctx.mul_mat(a, b), bias)), scale=1.0F),
  )
  let top = ctx.output(ctx.argmax(probs))
  (ctx.graph(), probs, top)
}

///|
test "WnpuBackend offloads supported subgraph, falls back to Cpu for ArgMax, and matches Cpu" {
  let wnpu : &@ggml_backend.Backend = @backend.WnpuBackend::new(
    @moonwnpu.Context::reference(),
  )
  let cpu : &@ggml_backend.Backend = @cpu.cpu

  let (g_wnpu, probs_wnpu, top_wnpu) = build_mlp_argmax_graph()
  let s_wnpu = @sched.Sched::fresh(backends=[wnpu, cpu])
  let slices = s_wnpu.split(graph=g_wnpu)
  assert_eq(slices.length(), 2)
  assert_eq(slices[0].backend().name(), "wnpu")
  assert_eq(slices[1].backend().name(), "cpu")

  s_wnpu.compute(graph=g_wnpu)
  let got_probs = @tensor.Tensor::of_bytes(
    dtype=@tensor.F32,
    ne=probs_wnpu.ne(),
    bytes=s_wnpu.read_back(probs_wnpu),
  ).to_f32()
  let got_top = @tensor.Tensor::of_bytes(
    dtype=@tensor.I32,
    ne=top_wnpu.ne(),
    bytes=s_wnpu.read_back(top_wnpu),
  ).to_i32()

  let (g_cpu, probs_cpu, top_cpu) = build_mlp_argmax_graph()
  let s_cpu = @sched.Sched::fresh(backends=[cpu])
  s_cpu.compute(graph=g_cpu)
  let want_probs = probs_cpu.to_f32()
  let want_top = top_cpu.to_i32()

  assert_eq(got_probs.length(), want_probs.length())
  for i in 0..<want_probs.length() {
    assert_true((got_probs[i] - want_probs[i]).abs() < 1.0e-4F)
  }
  assert_eq(got_top, want_top)
}

///|
test "WnpuBackend unavailable driver transparently falls back 100% to Cpu" {
  let unavail_ctx = @moonwnpu.Context::from_driver(
    @moonwnpu.RefNpuDriver::unavailable(),
  )
  let wnpu_unavail : &@ggml_backend.Backend = @backend.WnpuBackend::new(
    unavail_ctx,
  )
  let cpu : &@ggml_backend.Backend = @cpu.cpu

  let (g, probs, top) = build_mlp_argmax_graph()
  let sched = @sched.Sched::fresh(backends=[wnpu_unavail, cpu])
  let slices = sched.split(graph=g)
  assert_eq(slices.length(), 1)
  assert_eq(slices[0].backend().name(), "cpu")

  sched.compute(graph=g)
  let (g_cpu, probs_cpu, top_cpu) = build_mlp_argmax_graph()
  let s_cpu = @sched.Sched::fresh(backends=[cpu])
  s_cpu.compute(graph=g_cpu)

  let got_probs = probs.to_f32()
  let want_probs = probs_cpu.to_f32()
  for i in 0..<want_probs.length() {
    assert_true((got_probs[i] - want_probs[i]).abs() < 1.0e-5F)
  }
  assert_eq(top.to_i32(), top_cpu.to_i32())
}

///|
test "WnpuBackend Norm + Tanh + Transpose + Sum matches Cpu" {
  let build = fn() -> (@graph.Graph, @tensor.Tensor) raise @tensor.Refused {
    let ctx = @graph.Ctx::new()
    let x = ctx.input(
      @tensor.Tensor::from_f32(ne=[3, 2], data=[
        1.0F,
        2.0F,
        4.0F,
        -1.0F,
        0.0F,
        3.0F,
      ]),
    )
    let y = ctx.output(
      ctx.sum(ctx.transpose(ctx.tanh(ctx.norm(x, eps=1.0e-5F))), axis=0),
    )
    (ctx.graph(), y)
  }
  let wnpu : &@ggml_backend.Backend = @backend.WnpuBackend::new(
    @moonwnpu.Context::reference(),
  )
  let cpu : &@ggml_backend.Backend = @cpu.cpu

  let (g_w, y_w) = build()
  let sw = @sched.Sched::fresh(backends=[wnpu, cpu])
  sw.compute(graph=g_w)
  let got = @tensor.Tensor::of_bytes(
    dtype=@tensor.F32,
    ne=y_w.ne(),
    bytes=sw.read_back(y_w),
  ).to_f32()

  let (g_c, y_c) = build()
  let sc = @sched.Sched::fresh(backends=[cpu])
  sc.compute(graph=g_c)
  let want = y_c.to_f32()

  assert_eq(got.length(), want.length())
  for i in 0..<want.length() {
    assert_true((got[i] - want[i]).abs() < 1.0e-4F)
  }
}
