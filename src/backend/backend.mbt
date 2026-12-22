// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Device-resident tensor storage backed by a `@moonwnpu.MlTensor`.
pub struct WnpuStorage {
  tensor : @moonwnpu.MlTensor
  len : Int32
}

///|
/// Wrap an `MlTensor` and its byte length as `moonggml` tensor storage.
pub fn WnpuStorage::new(
  tensor~ : @moonwnpu.MlTensor,
  byte_len~ : Int32,
) -> WnpuStorage {
  { tensor, len: byte_len, }
}

///|
/// Return the underlying WebNN tensor.
pub fn WnpuStorage::ml_tensor(self : WnpuStorage) -> @moonwnpu.MlTensor {
  self.tensor
}

///|
pub impl @tensor.Storage for WnpuStorage with fn byte_len(self) {
  self.len
}

///|
pub impl @tensor.Storage for WnpuStorage with fn host_image(_self) {
  None
}

///|
pub impl @tensor.Storage for WnpuStorage with fn device_kind(_self) {
  @tensor.Wnpu
}

///|
/// WebNN execution backend for `moonggml`, lowering contiguous operator
/// slices into compiled `@moonwnpu.CompiledGraph` instances.
pub struct WnpuBackend {
  ctx : @moonwnpu.Context
  tensors : Array[(@tensor.Tensor, @moonwnpu.MlTensor)]
}

///|
/// Create a backend that executes supported subgraphs on `ctx`.
pub fn WnpuBackend::new(ctx : @moonwnpu.Context) -> WnpuBackend {
  { ctx, tensors: [], }
}

///|
/// Return the underlying WebNN context.
pub fn WnpuBackend::context(self : WnpuBackend) -> @moonwnpu.Context {
  self.ctx
}

///|
fn WnpuBackend::find_tensor(
  self : WnpuBackend,
  t : @tensor.Tensor,
) -> @moonwnpu.MlTensor? {
  for entry in self.tensors {
    if physical_equal(entry.0, t) {
      return Some(entry.1)
    }
  }
  None
}

///|
fn WnpuBackend::set_tensor(
  self : WnpuBackend,
  t : @tensor.Tensor,
  ml : @moonwnpu.MlTensor,
) -> Unit {
  for i, entry in self.tensors {
    if physical_equal(entry.0, t) {
      self.tensors[i] = (t, ml)
      return
    }
  }
  self.tensors.push((t, ml))
}

///|
fn row_major_shape(t : @tensor.Tensor) -> Array[Int32] {
  let ne = t.ne()
  let r = ne.length()
  let out = Array::make(r, 1)
  for i in 0..<r {
    out[i] = ne[r - 1 - i]
  }
  out
}

///|
fn to_wnpu_dtype(
  dt : @tensor.Dtype,
) -> @moonwnpu.DataType raise @tensor.Refused {
  match dt {
    @tensor.F32 => @moonwnpu.Float32
    @tensor.F16 => @moonwnpu.Float16
    @tensor.I32 => @moonwnpu.Int32
    _ => raise @tensor.Refused("WnpuBackend supports F32/F16/I32, got \{dt}")
  }
}

///|
fn swap_last_two_perm(rank : Int32) -> Array[Int32] {
  let perm = Array::make(rank, 0)
  for i in 0..<rank {
    perm[i] = i
  }
  if rank >= 2 {
    perm[rank - 2] = rank - 1
    perm[rank - 1] = rank - 2
  }
  perm
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn name(_self) {
  "wnpu"
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn supports_op(self, op) {
  if !self.ctx.available() || self.ctx.is_lost() {
    return false
  }
  match op {
    @graph.Add
    | @graph.Sub
    | @graph.Mul
    | @graph.Div
    | @graph.Scale(_)
    | @graph.Relu
    | @graph.Gelu
    | @graph.Silu
    | @graph.SwiGlu
    | @graph.RmsNorm(_)
    | @graph.Tanh
    | @graph.Exp
    | @graph.Log
    | @graph.Neg
    | @graph.Sqrt
    | @graph.MulMat
    | @graph.Norm(_)
    | @graph.SoftMax(_)
    | @graph.Sum(_)
    | @graph.Transpose
    | @graph.Permute(_)
    | @graph.Reshape(_)
    | @graph.View(_)
    | @graph.Cpy
    | @graph.Cont => true
    _ => false
  }
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn alloc(self, tensor) {
  let dt = to_wnpu_dtype(tensor.dtype())
  let desc = @moonwnpu.TensorDescriptor::new(
    data_type=dt,
    shape=row_major_shape(tensor),
    readable=true,
    writable=true,
    exportable_to_gpu=self.ctx.wgpu_device() is Some(_),
  )
  let ml = self.ctx.create_tensor(desc) catch {
    err => raise @tensor.Refused(err.message())
  }
  self.set_tensor(tensor, ml)
  tensor.set_storage(WnpuStorage::new(tensor=ml, byte_len=tensor.byte_len()))
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn upload(
  self,
  tensor,
  bytes,
) {
  let ml = match self.find_tensor(tensor) {
    Some(m) => m
    None => {
      @ggml_backend.Backend::alloc(self, tensor)
      match self.find_tensor(tensor) {
        Some(m) => m
        None => raise @tensor.Refused("failed to allocate Wnpu MlTensor")
      }
    }
  }
  self.ctx.write_tensor(ml, bytes) catch {
    err => raise @tensor.Refused(err.message())
  }
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn read_back(self, tensor) {
  match self.find_tensor(tensor) {
    Some(ml) =>
      self.ctx.read_tensor(ml) catch {
        err => raise @tensor.Refused(err.message())
      }
    None => tensor.bytes()
  }
}

///|
pub impl @ggml_backend.Backend for WnpuBackend with fn compute(
  self,
  graph,
  slice,
) {
  let builder = @moonwnpu.GraphBuilder::new(self.ctx)
  let nodes = graph.nodes()
  let first = slice.first()
  let last = slice.last()
  if first >= last || first < 0 || last > nodes.length() {
    return
  }

  let operands : Array[(@tensor.Tensor, @moonwnpu.Operand)] = []
  let produced : Array[@tensor.Tensor] = []
  let input_tensors : Array[(String, @moonwnpu.MlTensor)] = []

  let find_operand = fn(t : @tensor.Tensor) -> @moonwnpu.Operand? {
    for entry in operands {
      if physical_equal(entry.0, t) {
        return Some(entry.1)
      }
    }
    None
  }
  let is_produced = fn(t : @tensor.Tensor) -> Bool {
    for p in produced {
      if physical_equal(p, t) {
        return true
      }
    }
    false
  }

  let mut in_counter = 0
  let get_or_add_input = fn(
    t : @tensor.Tensor,
  ) -> @moonwnpu.Operand raise @tensor.Refused {
    match find_operand(t) {
      Some(op) => op
      None => {
        let dt = to_wnpu_dtype(t.dtype())
        let shape = row_major_shape(t)
        let name = "in_\{in_counter}"
        in_counter = in_counter + 1
        let op = builder.input(
          name,
          @moonwnpu.OperandDescriptor::new(data_type=dt, shape~),
        ) catch {
          err => raise @tensor.Refused(err.message())
        }
        let ml = match self.find_tensor(t) {
          Some(m) => m
          None => {
            let desc = @moonwnpu.TensorDescriptor::new(
              data_type=dt,
              shape~,
              readable=true,
              writable=true,
              exportable_to_gpu=self.ctx.wgpu_device() is Some(_),
            )
            let created = self.ctx.create_tensor(desc) catch {
              err => raise @tensor.Refused(err.message())
            }
            let raw = if t.is_contiguous() {
              t.bytes()
            } else {
              t.materialize().bytes()
            }
            self.ctx.write_tensor(created, raw) catch {
              err => raise @tensor.Refused(err.message())
            }
            self.set_tensor(t, created)
            created
          }
        }
        input_tensors.push((name, ml))
        operands.push((t, op))
        op
      }
    }
  }

  for idx in first..<last {
    let node = nodes[idx]
    let src = node.src()
    let dst = node.dst()
    let out_op = match node.op() {
      @graph.Add => {
        let a = get_or_add_input(src[0])
        let b = get_or_add_input(src[1])
        builder.add(a, b) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Sub => {
        let a = get_or_add_input(src[0])
        let b = get_or_add_input(src[1])
        builder.sub(a, b) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Mul => {
        let a = get_or_add_input(src[0])
        let b = get_or_add_input(src[1])
        builder.mul(a, b) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Div => {
        let a = get_or_add_input(src[0])
        let b = get_or_add_input(src[1])
        builder.div(a, b) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Scale(s) => {
        let a = get_or_add_input(src[0])
        builder.scale(a, scale=s)
      }
      @graph.Relu => builder.relu(get_or_add_input(src[0]))
      @graph.Gelu => builder.gelu(get_or_add_input(src[0]))
      @graph.Silu => lower_silu(builder, get_or_add_input(src[0]))
      @graph.SwiGlu =>
        lower_swiglu(
          builder,
          get_or_add_input(src[0]),
          get_or_add_input(src[1]),
        )
      @graph.RmsNorm(eps) =>
        lower_rms_norm(builder, get_or_add_input(src[0]), eps)
      @graph.Tanh => builder.tanh(get_or_add_input(src[0]))
      @graph.Exp => builder.exp(get_or_add_input(src[0]))
      @graph.Log => builder.log(get_or_add_input(src[0]))
      @graph.Neg => builder.neg(get_or_add_input(src[0]))
      @graph.Sqrt => builder.sqrt(get_or_add_input(src[0]))
      @graph.MulMat => {
        // moonggml: a=[K, M] (row-major [M, K]), b=[K, N] (row-major [N, K]),
        // dst=[M, N] (row-major [N, M]). Compute b @ transpose(a).
        let a = get_or_add_input(src[0])
        let b = get_or_add_input(src[1])
        let perm = swap_last_two_perm(a.shape().length())
        let at = builder.transpose(a, permutation=perm) catch {
          err => raise @tensor.Refused(err.message())
        }
        builder.matmul(b, at) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Norm(eps) => {
        let a = get_or_add_input(src[0])
        builder.layer_normalization(a, epsilon=eps) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.SoftMax(scale) => {
        let a = get_or_add_input(src[0])
        let scaled = if scale == 1.0F { a } else { builder.scale(a, scale~) }
        builder.softmax(scaled, axis=-1) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Sum(axis) => {
        let a = get_or_add_input(src[0])
        let r = a.shape().length()
        let ax = if axis < 0 { 0 } else { r - 1 - axis }
        let reduced = builder.reduce_sum(a, axis=ax) catch {
          err => raise @tensor.Refused(err.message())
        }
        builder.reshape(reduced, new_shape=row_major_shape(dst)) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Transpose => {
        let a = get_or_add_input(src[0])
        let perm = swap_last_two_perm(a.shape().length())
        builder.transpose(a, permutation=perm) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Permute(axes) => {
        let a = get_or_add_input(src[0])
        let r = axes.length()
        let perm = Array::make(r, 0)
        for i in 0..<r {
          perm[r - 1 - i] = r - 1 - axes[i]
        }
        builder.transpose(a, permutation=perm) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      @graph.Reshape(_) | @graph.View(_) | @graph.Cpy | @graph.Cont => {
        let a = get_or_add_input(src[0])
        builder.reshape(a, new_shape=row_major_shape(dst)) catch {
          err => raise @tensor.Refused(err.message())
        }
      }
      op =>
        raise @tensor.Refused("unsupported op in WnpuBackend::compute: \{op}")
    }
    operands.push((dst, out_op))
    produced.push(dst)
  }

  // Collect all produced tensors needed outside this slice (graph outputs or
  // consumed by later slices), plus the final node's dst if none matched.
  let needed_after : Array[@tensor.Tensor] = []
  for out_t in graph.outputs() {
    if is_produced(out_t) {
      needed_after.push(out_t)
    }
  }
  for idx in last..<nodes.length() {
    for s in nodes[idx].src() {
      if is_produced(s) {
        let mut already = false
        for n in needed_after {
          if physical_equal(n, s) {
            already = true
            break
          }
        }
        if !already {
          needed_after.push(s)
        }
      }
    }
  }
  if needed_after.is_empty() {
    needed_after.push(nodes[last - 1].dst())
  }

  let output_ops : Map[String, @moonwnpu.Operand] = Map([])
  let output_tensors : Map[String, @moonwnpu.MlTensor] = Map([])
  let output_pairs : Array[(String, @tensor.Tensor, @moonwnpu.MlTensor)] = []
  for i, dst in needed_after {
    let name = "out_\{i}"
    let op = find_operand(dst).unwrap()
    output_ops[name] = op
    let ml = match self.find_tensor(dst) {
      Some(m) => m
      None => {
        @ggml_backend.Backend::alloc(self, dst)
        self.find_tensor(dst).unwrap()
      }
    }
    output_tensors[name] = ml
    output_pairs.push((name, dst, ml))
  }

  let compiled = builder.build(output_ops) catch {
    err => raise @tensor.Refused(err.message())
  }
  let input_map : Map[String, @moonwnpu.MlTensor] = Map([])
  for entry in input_tensors {
    input_map[entry.0] = entry.1
  }
  self.ctx.dispatch(compiled, input_map, output_tensors) catch {
    err => raise @tensor.Refused(err.message())
  }
  // Ensure WnpuStorage reflects the latest MlTensor on every output.
  for entry in output_pairs {
    entry.1.set_storage(
      WnpuStorage::new(tensor=entry.2, byte_len=entry.1.byte_len()),
    )
  }
}
