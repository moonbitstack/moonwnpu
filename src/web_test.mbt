// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
extern "js" fn js_install_mock_navigator(with_ml_tensor : Bool) -> Unit =
  #| (withMlTensor) => {
  #|   if (!globalThis.__moonwnpu_saved_nav_set) {
  #|     globalThis.__moonwnpu_saved_nav_set = true;
  #|     globalThis.__moonwnpu_saved_nav_desc = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  #|     globalThis.__moonwnpu_saved_mlctx_desc = Object.getOwnPropertyDescriptor(globalThis, "MLContext");
  #|   }
  #|   Object.defineProperty(globalThis, "navigator", {
  #|     value: { ml: { createContext: async () => ({}) } },
  #|     configurable: true,
  #|     writable: true,
  #|   });
  #|   if (withMlTensor) {
  #|     function MockMLContext() {}
  #|     MockMLContext.prototype.createTensor = async () => ({});
  #|     Object.defineProperty(globalThis, "MLContext", {
  #|       value: MockMLContext,
  #|       configurable: true,
  #|       writable: true,
  #|     });
  #|   } else {
  #|     Object.defineProperty(globalThis, "MLContext", {
  #|       value: undefined,
  #|       configurable: true,
  #|       writable: true,
  #|     });
  #|   }
  #| }

///|
extern "js" fn js_restore_navigator() -> Unit =
  #| () => {
  #|   if (!globalThis.__moonwnpu_saved_nav_set) return;
  #|   const navDesc = globalThis.__moonwnpu_saved_nav_desc;
  #|   if (navDesc) {
  #|     Object.defineProperty(globalThis, "navigator", navDesc);
  #|   } else {
  #|     delete globalThis.navigator;
  #|   }
  #|   const mlCtxDesc = globalThis.__moonwnpu_saved_mlctx_desc;
  #|   if (mlCtxDesc) {
  #|     Object.defineProperty(globalThis, "MLContext", mlCtxDesc);
  #|   } else {
  #|     delete globalThis.MLContext;
  #|   }
  #|   globalThis.__moonwnpu_saved_nav_set = false;
  #| }

///|
test "Context::from_navigator binds WebNnDriver and dispatches on js runtime" {
  js_install_mock_navigator(true)
  defer js_restore_navigator()
  assert_true(@moonwnpu.webnn_available())

  let opts = @moonwnpu.ContextOptions::new(
    device_type=@moonwnpu.Gpu,
    power_preference=@moonwnpu.HighPerformance,
  )
  let drv = @moonwnpu.WebNnDriver::new(options=opts)
  assert_eq(drv.device_type(), "gpu")
  assert_eq(drv.power_preference(), "high-performance")
  assert_true(drv.has_ml_tensor())

  let ctx = @moonwnpu.Context::from_navigator(options=opts)
  defer ctx.destroy()
  assert_eq(ctx.driver_name(), "webnn-native")
  assert_true(ctx.available())

  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let w = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
    @moonwnpu.bytes_from_f32([2.0F, 0.0F, 0.0F, -1.0F]),
  )
  let y = b.relu(b.matmul(x, w))
  let g = b.build({ "y": y })

  let in_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let out_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  defer ctx.destroy_tensor(in_t)
  defer ctx.destroy_tensor(out_t)

  ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([3.0F, 4.0F]))
  ctx.dispatch(g, { "x": in_t }, { "y": out_t })
  assert_eq(ctx.host_readback_bytes(), 0L)
  let got = @moonwnpu.f32_from_bytes(ctx.read_tensor(out_t))
  assert_eq(got, [6.0F, 0.0F])
  assert_eq(ctx.host_readback_bytes(), 8L)
}

///|
test "WebNnDriver reports device options when MLContext.createTensor is absent" {
  js_install_mock_navigator(false)
  defer js_restore_navigator()
  let opts = @moonwnpu.ContextOptions::new(
    device_type=@moonwnpu.Cpu,
    power_preference=@moonwnpu.LowPower,
  )
  let drv = @moonwnpu.WebNnDriver::new(options=opts)
  assert_eq(drv.device_type(), "cpu")
  assert_eq(drv.power_preference(), "low-power")
  assert_true(!drv.has_ml_tensor())
}
