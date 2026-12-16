// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
priv suberror WnpuBoom

///|
test "ContextOptions::resolve, with_context, and Context::with_tensor defer cleanup" {
  let opts = @moonwnpu.ContextOptions::resolve(
    device_type=Gpu,
    power_preference=HighPerformance,
  )
  assert_eq(opts.device_type, Gpu)
  assert_eq(opts.power_preference, HighPerformance)
  let opts_base = @moonwnpu.ContextOptions::resolve(
    config=opts,
    device_type=Cpu,
    wins=Base,
  )
  assert_eq(opts_base.device_type, Gpu)

  let mut ctx_seen : @moonwnpu.Context? = None
  let out = @moonwnpu.with_context(options=opts, fn(ctx) raise {
    ctx_seen = Some(ctx)
    let mut ten_seen : @moonwnpu.MlTensor? = None
    let thrown = try {
      let _ : Unit = ctx.with_tensor(
        @moonwnpu.TensorDescriptor::new(
          data_type=Float32,
          shape=[4],
          readable=true,
          writable=true,
        ),
        fn(t) raise {
          ten_seen = Some(t)
          raise WnpuBoom
        },
      )
      false
    } catch {
      WnpuBoom => true
      _ => false
    }
    assert_true(thrown)
    assert_true(ten_seen.unwrap().is_destroyed())
    42
  })
  assert_eq(out, 42)
  assert_true(ctx_seen.unwrap().is_lost())
}
