<div align="center">

<img src="docs/assets/logo.svg" alt="moonwnpu: a smooth W/N ribbon etched in silicon" width="104" height="104" />

# moonwnpu

**The WebNN graph model, etched in silicon.**

<p>
<a href="https://moonbitstack.github.io/moonwnpu/">Wafer</a> &nbsp;·&nbsp;
<a href="https://moonbitstack.github.io/moonwnpu/guide.html">Guide</a> &nbsp;·&nbsp;
<a href="https://moonbitstack.github.io/moonwnpu/lab.html">Lab</a> &nbsp;·&nbsp;
<a href="https://moonbitstack.github.io/moonwnpu/api.html">API</a> &nbsp;·&nbsp;
<a href="https://mooncakes.io/docs/moonbitstack/moonwnpu">mooncakes</a>
</p>

<sub>Sheet 01 · W3C WebNN · Apache-2.0</sub>

</div>

`moonwnpu` is the W3C WebNN graph runtime for MoonBit. A model is described once
with `Context`, `MlTensor` and `GraphBuilder`, compiled into a `CompiledGraph`,
and dispatched through an open `NpuDriver` seam. A reference driver executes
Float32 graphs on every target, a `moonwgpu` device can be attached so tensors
cross to GPU storage buffers and back, and `WnpuBackend` implements the
`moonggml` backend contract so supported subgraphs run as WebNN graphs while the
rest stays on the CPU backend.

| Sheet | What is on it |
|:--|:--|
| [Wafer](https://moonbitstack.github.io/moonwnpu/) | The library at a glance, the measured table, and the live bench |
| [Guide](https://moonbitstack.github.io/moonwnpu/guide.html) | Four etches: a graph, a tensor round trip, the GPU bridge, and the fallback |
| [Lab](https://moonbitstack.github.io/moonwnpu/lab.html) | Input gauges and side-by-side descriptor, binding and trace readouts |
| [API](https://moonbitstack.github.io/moonwnpu/api.html) | Every public declaration, generated from `pkg.generated.mbti` |

The library is split so that each question has one home:

| Package | What it holds |
|:--|:--|
| `moonbitstack/moonwnpu` | `Context`, `MlTensor`, `Operand`, `GraphBuilder`, `CompiledGraph`, `NpuDriver`, `RefNpuDriver`, the descriptor types, and the `moonwgpu` buffer bridge |
| `moonbitstack/moonwnpu/backend` | `WnpuBackend` and `WnpuStorage`: the `moonggml` backend that lowers contiguous WebNN subgraphs into compiled graphs |
| `moonbitstack/moonwnpu/laws` | Formally checked invariants for byte lengths, matmul shapes, fallback eligibility and export flags |

## Install

```bash
moon add moonbitstack/moonwnpu
```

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

## API Overview

| Area | Entry points |
|:--|:--|
| Contexts | `Context::reference`, `Context::from_driver`, `Context::from_wgpu`, `Context::from_navigator`, `ContextOptions::resolve` |
| Descriptors | `OperandDescriptor`, `TensorDescriptor`, `DataType`, `DeviceType`, `PowerPreference` |
| Graph building | `GraphBuilder::input`, `constant`, `add`, `sub`, `mul`, `div`, `matmul`, `relu`, `gelu`, `tanh`, `sigmoid`, `softmax`, `layer_normalization`, `reshape`, `transpose`, `reduce_sum`, `scale`, `exp`, `log`, `neg`, `sqrt`, `build` |
| Tensors | `Context::create_tensor`, `write_tensor`, `read_tensor`, `with_tensor`, `MlTensor::destroy`, `bytes_from_f32`, `f32_from_bytes` |
| Inspection | `CompiledGraph::inputs`, `constants`, `nodes`, `outputs`, `driver_name`, `OpKind`, `GraphInput`, `GraphConstant`, `GraphNode`, `GraphOutput` |
| Drivers | `NpuDriver`, `RefNpuDriver::new`, `RefNpuDriver::unavailable`, `OpSupportLimits`, `OpLimits` |
| GPU interop | `Context::from_wgpu`, `Context::export_to_wgpu`, `Context::from_wgpu_buffer` |
| `moonggml` backend | `WnpuBackend::new`, `WnpuBackend::context`, `WnpuStorage::new`, `WnpuStorage::ml_tensor` |

## GPU Tensor Interop

Attach a `moonwgpu.Device` to the context, mark a tensor `exportable_to_gpu`, and
exchange storage buffers without leaving the typed tensor API:

```mbt
let mem = @memory.Backend::new()
let wgpu_device = @moonwgpu.Instance::new(backend=mem).request_adapter().request_device()
let interop_ctx = @moonwnpu.Context::from_wgpu(wgpu_device)
let export_t = interop_ctx.create_tensor(
  @moonwnpu.TensorDescriptor::new(
    data_type=@moonwnpu.Float32,
    shape=[4],
    exportable_to_gpu=true,
  ),
)
interop_ctx.write_tensor(export_t, @moonwnpu.bytes_from_f32([1.5F, -2.5F, 3.25F, 4.0F]))
let gpu_buffer = interop_ctx.export_to_wgpu(export_t)
assert_eq(export_t.is_exported(), true)
let imported = interop_ctx.from_wgpu_buffer(
  gpu_buffer,
  @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[4]),
)
let roundtrip = @moonwnpu.f32_from_bytes(interop_ctx.read_tensor(imported))
assert_eq(roundtrip, [1.5F, -2.5F, 3.25F, 4.0F])
```

## `moonggml` Backend

`WnpuBackend` implements the `moonggml/backend` `Backend` contract. Give it a
`Context::reference()` and add it before the CPU backend in a
`sched.Sched::fresh(backends=[wnpu, cpu])` schedule: contiguous supported slices
are compiled into WebNN graphs, while unsupported operators such as `argmax` or
an unavailable driver leave those slices to `moonggml/cpu` with matching outputs.
`Context::from_wgpu(device)` lets the same schedule share tensors with a
`moonwgpu` device.

## Examples

| Example | What it shows |
|:--|:--|
| `src/examples/01-webnn-graph` | Runs a matmul → add → gelu → softmax graph on `Context::reference` (`moon run src/examples/01-webnn-graph`) |
| `src/examples/browser` | Documentation-site bridge compiled to JavaScript for the live Wafer and Lab pages; exports `run_lab(scenario, x0, x1)` |

## Conformance

WebNN operator semantics, `moonggml` fallback parity, the proved invariants in
`moonbitstack/moonwnpu/laws` under `moon prove`, and live Vulkan `lavapipe`
`moonwgpu` tensor interop are part of the repository's conformance checks.
