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
/// slices into cached `@moonwnpu.CompiledGraph` instances.
pub struct WnpuBackend {
  ctx : @moonwnpu.Context
  tensors : Array[(@tensor.Tensor, @moonwnpu.MlTensor)]
  graph_cache : Map[String, @moonwnpu.CompiledGraph]
  mut cache_hits : Int32
  mut cache_misses : Int32
}

///|
/// Create a backend that executes supported subgraphs on `ctx`.
pub fn WnpuBackend::new(ctx : @moonwnpu.Context) -> WnpuBackend {
  { ctx, tensors: [], graph_cache: Map([]), cache_hits: 0, cache_misses: 0, }
}

///|
/// Return the underlying WebNN context.
pub fn WnpuBackend::context(self : WnpuBackend) -> @moonwnpu.Context {
  self.ctx
}

///|
/// Return the number of compiled-graph cache hits.
pub fn WnpuBackend::cache_hits(self : WnpuBackend) -> Int32 {
  self.cache_hits
}

///|
/// Return the number of compiled-graph cache misses.
pub fn WnpuBackend::cache_misses(self : WnpuBackend) -> Int32 {
  self.cache_misses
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
  Array::makei(r, fn(i) { ne[r - 1 - i] })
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
  let perm = Array::makei(rank, fn(i) { i })
  if rank >= 2 {
    perm[rank - 2] = rank - 1
    perm[rank - 1] = rank - 2
  }
  perm
}

///|
fn write_ints(b : StringBuilder, xs : Array[Int32]) -> Unit {
  b.write_char('[')
  for i, x in xs {
    if i > 0 {
      b.write_char(',')
    }
    b.write_string("\{x}")
  }
  b.write_char(']')
}

///|
fn slice_signature(
  nodes : Array[@graph.Node],
  first : Int32,
  last : Int32,
) -> String {
  let b = StringBuilder()
  b.write_string("slice:\{last - first}")
  for idx in first..<last {
    let n = nodes[idx]
    b.write_string("|\{n.op().name()}[")
    for i, s in n.src() {
      if i > 0 {
        b.write_char(',')
      }
      write_ints(b, s.ne())
      b.write_string(":\{s.dtype()}")
    }
    b.write_string("]->")
    write_ints(b, n.dst().ne())
  }
  b.to_string()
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
  op_supported(op)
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
  let nodes = graph.nodes()
  let (first, last) = (slice.first(), slice.last())
  if first >= last || first < 0 || last > nodes.length() {
    return
  }
  let sig = slice_signature(nodes, first, last)
  let builder = @moonwnpu.GraphBuilder::new(self.ctx)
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
    let out_op = lower_node(builder, node, get_or_add_input)
    operands.push((node.dst(), out_op))
    produced.push(node.dst())
  }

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
    output_ops[name] = find_operand(dst).unwrap()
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

  let compiled = match self.graph_cache.get(sig) {
    Some(cached) => {
      self.cache_hits = self.cache_hits + 1
      cached
    }
    None => {
      self.cache_misses = self.cache_misses + 1
      let g = builder.build(output_ops) catch {
        err => raise @tensor.Refused(err.message())
      }
      self.graph_cache[sig] = g
      g
    }
  }
  let input_map : Map[String, @moonwnpu.MlTensor] = Map([])
  for entry in input_tensors {
    input_map[entry.0] = entry.1
  }
  self.ctx.dispatch(compiled, input_map, output_tensors) catch {
    err => raise @tensor.Refused(err.message())
  }
  for entry in output_pairs {
    entry.1.set_storage(
      WnpuStorage::new(tensor=entry.2, byte_len=entry.1.byte_len()),
    )
  }
}
