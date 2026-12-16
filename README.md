# moonwnpu

WebNN-aligned NPU graph runtime, `moonwgpu` tensor interop, and `moonggml` execution backend for MoonBit.

## Features

- **WebNN Graph & Tensor API**: `Context`, `GraphBuilder`, `Operand`, `MlTensor`, and `OpSupportLimits`.
- **Open `NpuDriver` Seam**: Implement `NpuDriver` for custom hardware accelerators or use the deterministic `RefNpuDriver`.
- **WGPU Interop**: `Context::from_wgpu`, `Context::export_to_wgpu`, and `Context::from_wgpu_buffer` with `readable`/`writable`/`exportable_to_gpu` flag enforcement.
- **`moonggml` Backend**: `WnpuBackend` (`moonbitstack/moonwnpu/backend`) offloads contiguous WebNN subgraphs and falls back transparently when unavailable or for unsupported ops.

## Quick Start

```mbt
let ctx = @moonwnpu.Context::reference()
let builder = @moonwnpu.GraphBuilder::new(ctx)
let x = builder.input(
  "x",
  @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
)
let w = builder.constant(
  @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  @moonwnpu.bytes_from_f32([1.0F, 0.0F, 0.0F, 2.0F]),
)
let y = builder.softmax(builder.gelu(builder.matmul(x, w)))
let graph = builder.build({ "y": y })
let in_t = ctx.create_tensor(
  @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
)
let out_t = ctx.create_tensor(
  @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
)
ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([1.0F, 1.0F]))
ctx.dispatch(graph, { "x": in_t }, { "y": out_t })
let vals = @moonwnpu.f32_from_bytes(ctx.read_tensor(out_t))
assert_eq(vals.length(), 2)
```

## Conformance

WebNN operator semantics, `moonggml` fallback parity, `src/laws` (`moon prove`), and live Vulkan `lavapipe` `moonwgpu` tensor interop are verified in the `conformance` CI job.
