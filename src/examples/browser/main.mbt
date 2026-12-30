// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn run_mlp(x0 : Float, x1 : Float) -> String raise {
  let ctx = @moonwnpu.Context::reference(
    options=@moonwnpu.ContextOptions::new(
      device_type=@moonwnpu.Npu,
      power_preference=@moonwnpu.HighPerformance,
    ),
  )
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let w = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
    @moonwnpu.bytes_from_f32([1.0F, 0.0F, 0.0F, 2.0F]),
  )
  let bias = b.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
    @moonwnpu.bytes_from_f32([0.5F, -1.0F]),
  )
  let pre = b.add(b.matmul(x, w), bias)
  let y = b.softmax(b.gelu(pre))
  let graph = b.build({ "y": y })
  let descriptor = describe_graph(graph)

  let in_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let out_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  )
  let input_vals : Array[Float] = [x0, x1]
  ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32(input_vals))
  ctx.dispatch(graph, { "x": in_t }, { "y": out_t })
  let out = @moonwnpu.f32_from_bytes(ctx.read_tensor(out_t))

  let binding_b = StringBuilder()
  binding_b.write_string(
    "context: driver=\{ctx.driver_name()} available=\{ctx.available()}\n",
  )
  binding_b.write_string(
    "options: device_type=\{device_name(ctx.options().device_type)} power=\{power_name(ctx.options().power_preference)}\n",
  )
  let wgpu_note = match ctx.wgpu_device() {
    Some(_) => "device bound"
    None => "none (reference context)"
  }
  binding_b.write_string("wgpu attachment: \{wgpu_note}\n")
  let gpu_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(
      data_type=@moonwnpu.Float32,
      shape=[1, 2],
      exportable_to_gpu=true,
    ),
  )
  ctx.write_tensor(gpu_t, @moonwnpu.bytes_from_f32(input_vals))
  let export_msg = try {
    let buf = ctx.export_to_wgpu(gpu_t)
    ignore(buf)
    "exported buffer ok"
  } catch {
    @moonwnpu.Refused(msg) => "Refused: \{msg}"
  }
  binding_b.write_string("export_to_wgpu(tensor): \{export_msg}\n")
  let limits = ctx.op_support_limits()
  binding_b.write_string(
    "max_tensor_byte_length: \{limits.max_tensor_byte_length}, matmul max_rank: \{limits.matmul.max_rank}",
  )

  let trace_b = StringBuilder()
  trace_b.write_string("dispatch(graph, { x: ")
  trace_b.write_string(fmt_values(input_vals))
  trace_b.write_string(" }, { y: tensor })\n")
  trace_b.write_string("output y = \{fmt_values(out)}\n")
  if out.length() == 2 {
    trace_b.write_string("sum(y) = \{fmt_f(out[0] + out[1])}")
  }
  report_json(
    true,
    "WebNN graph · MLP head",
    descriptor,
    binding_b.to_string(),
    trace_b.to_string(),
    "Executed · ref-npu",
  )
}

///|
fn run_binding(x0 : Float, x1 : Float) -> String raise {
  let resolved = @moonwnpu.ContextOptions::resolve(
    config=@moonwnpu.ContextOptions::new(
      device_type=@moonwnpu.Npu,
      power_preference=@moonwnpu.LowPower,
    ),
    device_type=@moonwnpu.Gpu,
    power_preference=@moonwnpu.HighPerformance,
  )
  let ctx = @moonwnpu.Context::reference(options=resolved)
  let descriptor_b = StringBuilder()
  descriptor_b.write_string(
    "ContextOptions::resolve(config=Npu/LowPower, device_type=Gpu, power_preference=HighPerformance)\n",
  )
  descriptor_b.write_string(
    "  -> device_type=\{device_name(resolved.device_type)} power_preference=\{power_name(resolved.power_preference)}\n",
  )
  descriptor_b.write_string(
    "TensorDescriptor::new(f32, [1, 2], exportable_to_gpu=true)\n",
  )
  let td = @moonwnpu.TensorDescriptor::new(
    data_type=@moonwnpu.Float32,
    shape=[1, 2],
    exportable_to_gpu=true,
  )
  descriptor_b.write_string(
    "  -> readable=\{td.readable} writable=\{td.writable} exportable_to_gpu=\{td.exportable_to_gpu} bytes=\{td.byte_length()} elements=\{td.element_count()}\n",
  )
  let limits = ctx.op_support_limits()
  descriptor_b.write_string(
    "OpSupportLimits(ref)\n  preferred_input_layout=\{limits.preferred_input_layout} max_tensor_byte_length=\{limits.max_tensor_byte_length}\n  matmul: types=\{limits.matmul.data_types.length()} max_rank=\{limits.matmul.max_rank}, softmax max_rank=\{limits.softmax.max_rank}",
  )

  let binding_b = StringBuilder()
  binding_b.write_string(
    "NPU  Context::from_navigator(options) -> navigator.ml MLContext\n",
  )
  binding_b.write_string(
    "GPU  Context::from_wgpu(device, options) -> moonwgpu.Buffer <-> MLTensor\n",
  )
  binding_b.write_string(
    "FB   Context::reference() -> RefNpuDriver -> WnpuBackend -> moonggml.Sched\n",
  )
  binding_b.write_string(
    "runtime navigator.ml: \{@moonwnpu.webnn_available()} (live probe in this browser)\n",
  )
  binding_b.write_string("driver bound: \{ctx.driver_name()}\n")
  binding_b.write_string(
    "effective device_type: \{device_name(ctx.options().device_type)}\n",
  )
  let wgpu_note = match ctx.wgpu_device() {
    Some(_) => "Some(device)"
    None => "None"
  }
  binding_b.write_string("wgpu_device: \{wgpu_note}")

  let trace_b = StringBuilder()
  let nav_msg = try {
    let nav = @moonwnpu.Context::from_navigator(options=resolved)
    ignore(nav)
    "from_navigator -> context created"
  } catch {
    @moonwnpu.Refused(msg) => "from_navigator -> Refused: \{msg}"
  }
  trace_b.write_string("\{nav_msg}\n")
  let t = ctx.create_tensor(td)
  ctx.write_tensor(t, @moonwnpu.bytes_from_f32([x0, x1]))
  let exp_msg = try {
    let buf = ctx.export_to_wgpu(t)
    ignore(buf)
    "export_to_wgpu -> buffer ok"
  } catch {
    @moonwnpu.Refused(msg) => "export_to_wgpu -> Refused: \{msg}"
  }
  trace_b.write_string("\{exp_msg}\n")
  let read_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[2]),
  )
  ctx.write_tensor(read_t, @moonwnpu.bytes_from_f32([x0, x1]))
  trace_b.write_string(
    "tensor round-trip = \{fmt_values(@moonwnpu.f32_from_bytes(ctx.read_tensor(read_t)))}\n",
  )
  trace_b.write_string(
    "exported flag after refusal: \{t.is_exported()} (stays false, retryable)",
  )

  report_json(
    true,
    "Context options · NPU / GPU binding",
    descriptor_b.to_string(),
    binding_b.to_string(),
    trace_b.to_string(),
    "Bound · options resolved",
  )
}

///|
fn run_fallback(x0 : Float, x1 : Float) -> String raise {
  let (a0, a1) = (x0, x1)
  let build = fn() -> (@graph.Graph, @tensor.Tensor, @tensor.Tensor) raise @tensor.Refused {
    let gc = @graph.Ctx::new()
    let a = gc.input(
      @tensor.Tensor::from_f32(ne=[2, 2], data=[a0, 1.0F, a1, 1.0F]),
    )
    let b = gc.input(
      @tensor.Tensor::from_f32(ne=[2, 2], data=[1.0F, -0.5F, 0.5F, 1.5F]),
    )
    let bias = gc.input(
      @tensor.Tensor::from_f32(ne=[2, 2], data=[0.1F, -0.2F, 0.3F, 0.4F]),
    )
    let probs = gc.output(
      gc.soft_max(gc.gelu(gc.add(gc.mul_mat(a, b), bias)), scale=1.0F),
    )
    let top = gc.output(gc.argmax(probs))
    (gc.graph(), probs, top)
  }

  let (g_hybrid, p_hybrid, t_hybrid) = build()
  let g_desc = describe_moonggml(g_hybrid)
  let wnpu_ctx = @moonwnpu.Context::reference()
  let wnpu : &@ggml_backend.Backend = @backend.WnpuBackend::new(wnpu_ctx)
  let cpu : &@ggml_backend.Backend = @cpu.cpu
  let sched_h = @sched.Sched::fresh(backends=[wnpu, cpu])
  let slices_h = sched_h.split(graph=g_hybrid)
  sched_h.compute(graph=g_hybrid)
  let hp = @tensor.Tensor::of_bytes(
    dtype=@tensor.F32,
    ne=p_hybrid.ne(),
    bytes=sched_h.read_back(p_hybrid),
  ).to_f32()
  let ht = @tensor.Tensor::of_bytes(
    dtype=@tensor.I32,
    ne=t_hybrid.ne(),
    bytes=sched_h.read_back(t_hybrid),
  ).to_i32()

  let (g_fb, p_fb, t_fb) = build()
  let unavail_ctx = @moonwnpu.Context::from_driver(
    @moonwnpu.RefNpuDriver::unavailable(),
  )
  let off : &@ggml_backend.Backend = @backend.WnpuBackend::new(unavail_ctx)
  let sched_f = @sched.Sched::fresh(backends=[off, cpu])
  let slices_f = sched_f.split(graph=g_fb)
  sched_f.compute(graph=g_fb)
  let fp = @tensor.Tensor::of_bytes(
    dtype=@tensor.F32,
    ne=p_fb.ne(),
    bytes=sched_f.read_back(p_fb),
  ).to_f32()
  let ft = @tensor.Tensor::of_bytes(
    dtype=@tensor.I32,
    ne=t_fb.ne(),
    bytes=sched_f.read_back(t_fb),
  ).to_i32()

  let mut max_delta = 0.0F
  let n = if hp.length() < fp.length() { hp.length() } else { fp.length() }
  for i in 0..<n {
    let d = (hp[i] - fp[i]).abs()
    if d > max_delta {
      max_delta = d
    }
  }

  let binding_b = StringBuilder()
  binding_b.write_string(
    "wnpu driver: \{wnpu_ctx.driver_name()} available=\{wnpu_ctx.available()}\n",
  )
  binding_b.write_string(
    "fallback driver: ref-npu-unavailable available=\{unavail_ctx.available()}\n",
  )
  binding_b.write_string("schedule [wnpu, cpu]: \{slices_text(slices_h)}\n")
  binding_b.write_string(
    "schedule [wnpu-unavailable, cpu]: \{slices_text(slices_f)}\n",
  )
  binding_b.write_string(
    "unsupported op ArgMax forces the tail slice onto moonggml/cpu",
  )

  let trace_b = StringBuilder()
  trace_b.write_string("input a = [\{fmt_f(a0)}, \{fmt_f(a1)}]\n")
  trace_b.write_string("hybrid probs = \{fmt_values(hp)}\n")
  trace_b.write_string("fallback probs = \{fmt_values(fp)}\n")
  trace_b.write_string(
    "hybrid argmax = \{fmt_ints(ht)}  fallback argmax = \{fmt_ints(ft)}\n",
  )
  trace_b.write_string("max |hybrid - fallback| = \{fmt_f(max_delta)}")

  report_json(
    true,
    "moonggml fallback · hybrid vs unavailable",
    g_desc,
    binding_b.to_string(),
    trace_b.to_string(),
    "Executed · 100% fallback when no NPU",
  )
}

///|
fn run_refusal(x0 : Float, x1 : Float) -> String raise {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  )
  let descriptor_b = StringBuilder()
  descriptor_b.write_string(
    "GraphBuilder::new(ref)\n  x = input(\"x\", f32[2, 2])\n  w = input(\"w\", f32[3, 2])\n  y = matmul(x, w)\n",
  )
  descriptor_b.write_string("constant(f32[2], 4 bytes)  // expected 8 bytes\n")
  descriptor_b.write_string("tensor = create_tensor(f32[2, 2])  // 16 bytes")

  let binding_b = StringBuilder()
  binding_b.write_string("context: reference (ref-npu) available=true\n")
  binding_b.write_string("graph not built: descriptor refused before compile\n")
  binding_b.write_string("no driver dispatch is attempted")

  let trace_b = StringBuilder()
  let m1 = try {
    let w = b.input(
      "w",
      @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[3, 2]),
    )
    ignore(b.matmul(x, w))
    "matmul -> ok"
  } catch {
    @moonwnpu.Refused(msg) => "matmul(x[2,2], w[3,2]) -> Refused: \{msg}"
  }
  trace_b.write_string("\{m1}\n")
  let m2 = try {
    ignore(
      b.constant(
        @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2]),
        @moonwnpu.bytes_from_f32([x0]),
      ),
    )
    "constant -> ok"
  } catch {
    @moonwnpu.Refused(msg) => "constant -> Refused: \{msg}"
  }
  trace_b.write_string("\{m2}\n")
  let t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  )
  let m3 = try {
    ctx.write_tensor(t, @moonwnpu.bytes_from_f32([x0, x1]))
    "write_tensor -> ok"
  } catch {
    @moonwnpu.Refused(msg) => "write_tensor -> Refused: \{msg}"
  }
  trace_b.write_string("\{m3}")

  report_json(
    false,
    "Refusal path · descriptor guards",
    descriptor_b.to_string(),
    binding_b.to_string(),
    trace_b.to_string(),
    "Refused · @moonwnpu.Refused",
  )
}

///|
#export_name("run_lab")
pub fn run_lab(scenario : String, x0 : Double, x1 : Double) -> String {
  let (a, b) = (Float::from_double(x0), Float::from_double(x1))
  let result = try {
    match scenario {
      "binding" => Ok(run_binding(a, b))
      "fallback" => Ok(run_fallback(a, b))
      "refusal" => Ok(run_refusal(a, b))
      _ => Ok(run_mlp(a, b))
    }
  } catch {
    e => Err(e)
  }
  match result {
    Ok(text) => text
    Err(e) =>
      report_json(
        false,
        "Unexpected error",
        "",
        "",
        Show::to_string(e),
        "Error",
      )
  }
}
