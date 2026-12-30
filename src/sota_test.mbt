// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "DataType Int4/Uint4 ceiling bytes, codes, and moonward ErrorClassified" {
  assert_eq(@moonwnpu.Int4.bit_width(), 4)
  assert_eq(@moonwnpu.Uint4.bit_width(), 4)
  assert_eq(@moonwnpu.DataType::of(@moonwnpu.Int4.code()), @moonwnpu.Int4)
  assert_eq(@moonwnpu.DataType::of(@moonwnpu.Uint4.code()), @moonwnpu.Uint4)
  let odd_i4 = @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Int4, shape=[
    5,
  ])
  assert_eq(odd_i4.byte_length(), 3)
  let even_u4 = @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Uint4, shape=[
    6,
  ])
  assert_eq(even_u4.byte_length(), 3)
  let r : Error = @moonwnpu.Refused("bad")
  let e : Error = @moonwnpu.Exceeded("too big")
  let b : Error = @moonwnpu.Broken("lost")
  assert_true(r is @moonwnpu.Refused(_))
  assert_true(e is @moonwnpu.Exceeded(_))
  assert_true(b is @moonwnpu.Broken(_))
  assert_eq(
    @moonward.ErrorClassified::error_class(@moonwnpu.Refused("x")),
    @moonward.Refused,
  )
  assert_eq(
    @moonward.ErrorClassified::error_class(@moonwnpu.Exceeded("x")),
    @moonward.Exceeded,
  )
  assert_eq(
    @moonward.ErrorClassified::error_class(@moonwnpu.Broken("x")),
    @moonward.Broken,
  )
}

///|
test "OpSupportLimits query_op, with_op_limit, and supports_node" {
  let lims = @moonwnpu.OpSupportLimits::default_limits().with_op_limit(
    @moonwnpu.MatMul,
    @moonwnpu.OpLimits::new(
      data_types=[@moonwnpu.Float16],
      min_rank=2,
      max_rank=4,
    ),
  )
  let ok_desc = @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float16, shape=[
    2, 2,
  ])
  let bad_dtype = @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Int64, shape=[
    2, 2,
  ])
  let bad_rank = @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float16, shape=[
    1, 1, 1, 2, 2,
  ])
  assert_true(lims.supports_node(@moonwnpu.MatMul, [ok_desc]))
  assert_true(!lims.supports_node(@moonwnpu.MatMul, [bad_dtype]))
  assert_true(!lims.supports_node(@moonwnpu.MatMul, [bad_rank]))
  assert_eq(
    lims.query_op(@moonwnpu.Conv2d(@moonwnpu.ConvOptions::new())).min_rank,
    4,
  )
}

///|
test "persistent device-resident MlTensor loops with zero CPU readback" {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  let y = b.add(x, b.scale(x, scale=0.0F))
  let one = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
    @moonwnpu.bytes_from_f32([1.0F, 1.0F, 1.0F, 1.0F]),
  )
  let next = b.add(y, one)
  let g = b.build({ "y": next })

  let t0 = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  let t1 = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
  )
  ctx.write_tensor(t0, @moonwnpu.bytes_from_f32([0.0F, 1.0F, 2.0F, 3.0F]))
  for step in 0..<8 {
    if step % 2 == 0 {
      ctx.dispatch(g, { "x": t0 }, { "y": t1 })
    } else {
      ctx.dispatch(g, { "x": t1 }, { "y": t0 })
    }
  }
  assert_eq(ctx.host_readback_bytes(), 0L)
  let out = @moonwnpu.f32_from_bytes(ctx.read_tensor(t0))
  assert_eq(out, [8.0F, 9.0F, 10.0F, 11.0F])
  assert_eq(ctx.host_readback_bytes(), 16L)
}

///|
test "zero-copy SharedBufferHandle export, reclaim, and import" {
  let mem = @memory.Backend::new()
  let device = @moonwgpu.Instance::new(backend=mem)
    .request_adapter()
    .request_device()
  let ctx = @moonwnpu.Context::from_wgpu(device)
  let desc = @moonwnpu.TensorDescriptor::new(
    data_type=@moonwnpu.Float32,
    shape=[4],
    exportable_to_gpu=true,
  )
  let t = ctx.create_tensor(desc)
  ctx.write_tensor_view(
    t,
    @moonwnpu.bytes_from_f32([1.0F, 2.0F, 3.0F, 4.0F])[:],
  )
  let handle = ctx.export_shared_buffer(t)
  assert_true(handle.is_zero_copy())
  assert_eq(ctx.host_copy_bytes(), 0L)
  assert_eq(ctx.zero_copy_exports(), 1)
  assert_true(t.is_exported())

  let imported = ctx.import_shared_buffer(handle, desc)
  assert_true(imported.shared_handle() is Some(_))
  ctx.reclaim_shared_buffer(t)
  assert_true(!t.is_exported())
  assert_eq(@moonwnpu.f32_from_bytes(ctx.read_tensor(t)), [
    1.0F, 2.0F, 3.0F, 4.0F,
  ])
}

///|
test "conv2d, pool2d, gemm, concat, slice, pad, tile, and tensor QDQ execute" {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let img = b.input(
    "img",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[
      1, 1, 4, 4,
    ]),
  )
  let k = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[
      1, 1, 2, 2,
    ]),
    @moonwnpu.bytes_from_f32([1.0F, 1.0F, 1.0F, 1.0F]),
  )
  let conv = b.conv2d(img, k)
  let pool = b.pool2d(
    img,
    kind=@moonwnpu.Max,
    options=@moonwnpu.PoolOptions::new(window=[2, 2], strides=[2, 2]),
  )
  let a = b.input(
    "a",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  )
  let gemm = b.gemm(a, a, alpha=2.0F)
  let cat = b.concat([a, a], axis=0)
  let parts = b.split(cat, splits=[2, 2], axis=0)
  let sl = b.slice(parts[1], starts=[0, 0], sizes=[1, 2])
  let padded = b.pad(sl, pads=[0, 0, 1, 1], value=-1.0F)
  let tiled = b.tile(sl, repetitions=[2, 1])
  let tri = b.triangular(a, upper=true)
  let sc = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1]),
    @moonwnpu.bytes_from_f32([0.5F]),
  )
  let qt = b.quantize_tensor(sl, sc)
  let dqt = b.dequantize_tensor(qt, sc)
  let l1 = b.reduce_l1(b.neg(sl), axis=1)
  let l2 = b.reduce_l2(sl, axis=1)
  let lse = b.reduce_log_sum_exp(sl, axis=1)
  let prod = b.reduce_prod(sl, axis=1)
  let mn = b.reduce_min(sl, axis=1)
  let hs = b.hard_swish(b.leaky_relu(sl))
  let g = b.build({
    "conv": conv,
    "pool": pool,
    "gemm": gemm,
    "padded": padded,
    "tiled": tiled,
    "tri": tri,
    "dqt": dqt,
    "l1": l1,
    "l2": l2,
    "lse": lse,
    "prod": prod,
    "mn": mn,
    "hs": hs,
  })
  let mk = fn(
    shape : Array[Int32],
  ) -> @moonwnpu.MlTensor raise @moonwnpu.Refused {
    ctx.create_tensor(
      @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape~),
    )
  }
  let t_img = mk([1, 1, 4, 4])
  ctx.write_tensor(t_img, @moonwnpu.bytes_from_f32(Array::make(16, 1.0F)))
  let t_a = mk([2, 2])
  ctx.write_tensor(t_a, @moonwnpu.bytes_from_f32([1.0F, 2.0F, 3.0F, 4.0F]))
  let outs : Map[String, @moonwnpu.MlTensor] = {
    "conv": mk([1, 1, 3, 3]),
    "pool": mk([1, 1, 2, 2]),
    "gemm": mk([2, 2]),
    "padded": mk([1, 4]),
    "tiled": mk([2, 2]),
    "tri": mk([2, 2]),
    "dqt": mk([1, 2]),
    "l1": mk([1]),
    "l2": mk([1]),
    "lse": mk([1]),
    "prod": mk([1]),
    "mn": mk([1]),
    "hs": mk([1, 2]),
  }
  ctx.dispatch(g, { "img": t_img, "a": t_a }, outs)
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("conv").unwrap()))[0],
    4.0F,
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("pool").unwrap()))[0],
    1.0F,
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("gemm").unwrap()))[0],
    14.0F,
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("padded").unwrap())),
    [-1.0F, 1.0F, 2.0F, -1.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("tiled").unwrap())),
    [1.0F, 2.0F, 1.0F, 2.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("tri").unwrap())),
    [1.0F, 2.0F, 0.0F, 4.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("dqt").unwrap())),
    [1.0F, 2.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("l1").unwrap())),
    [3.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("prod").unwrap())),
    [2.0F],
  )
  assert_eq(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("mn").unwrap())),
    [1.0F],
  )
  assert_true(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("l2").unwrap()))[0] > 2.2F,
  )
  assert_true(
    @moonwnpu.f32_from_bytes(ctx.read_tensor(outs.get("lse").unwrap()))[0] >
    2.3F,
  )
}
