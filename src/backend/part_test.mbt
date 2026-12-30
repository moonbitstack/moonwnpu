// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "WnpuBackend caches CompiledGraph across repeated dispatches" {
  let ctx = @moonwnpu.Context::reference()
  let wnpu = @backend.WnpuBackend::new(ctx)
  let build = fn() -> @graph.Graph raise @tensor.Refused {
    let gc = @graph.Ctx::new()
    let x = gc.input(
      @tensor.Tensor::from_f32(ne=[4], data=[1.0F, 2.0F, 3.0F, 4.0F]),
    )
    ignore(gc.output(gc.relu(gc.scale(x, scale=2.0F))))
    gc.graph()
  }
  let s = @sched.Sched::fresh(backends=[wnpu])
  s.compute(graph=build())
  assert_eq(wnpu.cache_misses(), 1)
  assert_eq(wnpu.cache_hits(), 0)
  s.compute(graph=build())
  assert_eq(wnpu.cache_misses(), 1)
  assert_eq(wnpu.cache_hits(), 1)
}

///|
test "GraphPartitioner conserves node cover and respects min_offload_ops" {
  let (g, _, _) = build_mlp_argmax_graph()
  let lims = @moonwnpu.OpSupportLimits::default_limits()
  let part = @backend.GraphPartitioner::new(
    lims,
    config=@backend.PartitionConfig::new(min_offload_ops=2),
  )
  let plan = part.partition(g)
  assert_eq(plan.npu_ops() + plan.fallback_ops(), g.len())
  assert_true(plan.npu_ops() > 0)
  assert_true(plan.fallback_ops() > 0)

  let strict_part = @backend.GraphPartitioner::new(
    lims,
    config=@backend.PartitionConfig::new(min_offload_ops=100),
  )
  let strict_plan = strict_part.partition(g)
  assert_eq(strict_plan.npu_ops(), 0)
  assert_eq(strict_plan.fallback_ops(), g.len())
}

///|
test "lower_rope, lower_gqa, and lower_q4_mulmat compile and execute cleanly" {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 4]),
  )
  let cos_t = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
    @moonwnpu.bytes_from_f32([1.0F, 1.0F]),
  )
  let sin_t = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
    @moonwnpu.bytes_from_f32([0.0F, 0.0F]),
  )
  let roped = @backend.lower_rope(b, x, cos_t, sin_t)
  let gqa = @backend.lower_gqa(b, x, x, x, 0.5F)
  let w_q = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[4, 2]),
    @moonwnpu.bytes_from_f32(Array::make(8, 2.0F)),
  )
  let sc = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1]),
    @moonwnpu.bytes_from_f32([0.5F]),
  )
  let qmm = @backend.lower_q4_mulmat(b, x, w_q, sc)
  let g = b.build({ "rope": roped, "gqa": gqa, "qmm": qmm })

  let tx = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 4]),
  )
  let t_rope = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 4]),
  )
  let t_gqa = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 4]),
  )
  let t_qmm = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  ctx.write_tensor(tx, @moonwnpu.bytes_from_f32([1.0F, 2.0F, 3.0F, 4.0F]))
  ctx.dispatch(g, { "x": tx }, { "rope": t_rope, "gqa": t_gqa, "qmm": t_qmm })
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t_rope)), [
    1.0F, 2.0F, 3.0F, 4.0F,
  ])
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t_gqa)), [
    1.0F, 2.0F, 3.0F, 4.0F,
  ])
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t_qmm)), [10.0F, 10.0F])
}
