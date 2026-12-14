// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn main {
  let ctx = @moonwnpu.Context::reference()
  let builder = @moonwnpu.GraphBuilder::new(ctx)
  let x = builder.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  ) catch {
    err => abort(err.message())
  }
  let w = builder.constant(
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
    @moonwnpu.bytes_from_f32([1.0F, 0.0F, 0.0F, 2.0F]),
  ) catch {
    err => abort(err.message())
  }
  let y = builder.softmax(builder.gelu(builder.matmul(x, w))) catch {
    err => abort(err.message())
  }
  let graph = builder.build({ "y": y }) catch { err => abort(err.message()) }
  let in_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  ) catch {
    err => abort(err.message())
  }
  let out_t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1, 2]),
  ) catch {
    err => abort(err.message())
  }
  ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([1.0F, 1.0F])) catch {
    err => abort(err.message())
  }
  ctx.dispatch(graph, { "x": in_t }, { "y": out_t }) catch {
    err => abort(err.message())
  }
  let vals = @moonwnpu.f32_from_bytes(
    ctx.read_tensor(out_t) catch {
      err => abort(err.message())
    },
  ) catch {
    err => abort(err.message())
  }
  println("moonwnpu WebNN output: len=\{vals.length()} first=\{vals[0]}")
}
