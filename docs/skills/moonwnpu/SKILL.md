---
name: moonwnpu
description: WebNN-aligned NPU compute, WGPU tensor interop, and moonggml backend for MoonBit.
---

# moonwnpu

Use `moonbitstack/moonwnpu` to build and dispatch WebNN-style neural network graphs, exchange tensors with `moonbitstack/moonwgpu`, and offload `moonggml` subgraphs via `moonbitstack/moonwnpu/backend`.

## Core Workflow

```mbt
let ctx = @moonwnpu.Context::reference()
let builder = @moonwnpu.GraphBuilder::new(ctx)
let x = builder.input(
  "x",
  @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 3]),
)
let y = builder.relu(x)
let graph = builder.build({ "y": y })
let in_t = ctx.create_tensor(
  @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 3]),
)
let out_t = ctx.create_tensor(
  @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 3]),
)
ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([-1.0F, 0.5F, 2.0F]))
ctx.dispatch(graph, { "x": in_t }, { "y": out_t })
let out = @moonwnpu.f32_from_bytes(ctx.read_tensor(out_t))
assert_eq(out, [0.0F, 0.5F, 2.0F])
```
