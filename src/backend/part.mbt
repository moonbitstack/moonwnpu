// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Configuration for capability-aware subgraph fallback partitioning.
pub(all) struct PartitionConfig {
  min_offload_ops : Int32
}

///|
/// Create partition configuration; slices smaller than `min_offload_ops` stay on fallback.
pub fn PartitionConfig::new(min_offload_ops~ : Int32 = 1) -> PartitionConfig {
  { min_offload_ops, }
}

///|
/// Execution target assigned to a contiguous graph partition slice.
#derive(Eq)
pub(all) enum PartitionKind {
  Npu
  Fallback
}

///|
/// One contiguous range `[first, last)` of nodes in topological order.
pub(all) struct PartitionSlice {
  kind : PartitionKind
  first : Int32
  last : Int32
}

///|
/// Return the number of nodes covered by this slice.
pub fn PartitionSlice::len(self : PartitionSlice) -> Int32 {
  self.last - self.first
}

///|
/// Complete acyclic partition plan covering every node in a `moonggml` graph.
pub struct PartitionPlan {
  slices : Array[PartitionSlice]
  npu_ops : Int32
  fallback_ops : Int32
}

///|
/// Return the ordered list of partition slices.
pub fn PartitionPlan::slices(self : PartitionPlan) -> Array[PartitionSlice] {
  self.slices
}

///|
/// Return the total number of ops assigned to the NPU.
pub fn PartitionPlan::npu_ops(self : PartitionPlan) -> Int32 {
  self.npu_ops
}

///|
/// Return the total number of ops assigned to the fallback backend.
pub fn PartitionPlan::fallback_ops(self : PartitionPlan) -> Int32 {
  self.fallback_ops
}

///|
/// Capability-aware acyclic subgraph partitioner driven by `@moonwnpu.OpSupportLimits`.
pub struct GraphPartitioner {
  limits : @moonwnpu.OpSupportLimits
  config : PartitionConfig
}

///|
/// Create a partitioner using the given hardware limits and offload threshold.
pub fn GraphPartitioner::new(
  limits : @moonwnpu.OpSupportLimits,
  config~ : PartitionConfig = PartitionConfig::new(),
) -> GraphPartitioner {
  { limits, config, }
}

///|
fn op_supported(op : @graph.Op) -> Bool {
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
fn map_op_kind(op : @graph.Op) -> @moonwnpu.OpKind? {
  match op {
    @graph.Add => Some(@moonwnpu.Add)
    @graph.Sub => Some(@moonwnpu.Sub)
    @graph.Mul => Some(@moonwnpu.Mul)
    @graph.Div => Some(@moonwnpu.Div)
    @graph.Scale(s) => Some(@moonwnpu.Scale(s))
    @graph.Relu => Some(@moonwnpu.Relu)
    @graph.Gelu => Some(@moonwnpu.Gelu)
    @graph.Silu | @graph.SwiGlu => Some(@moonwnpu.Sigmoid)
    @graph.RmsNorm(e) | @graph.Norm(e) => Some(@moonwnpu.LayerNormalization(e))
    @graph.Tanh => Some(@moonwnpu.Tanh)
    @graph.Exp => Some(@moonwnpu.Exp)
    @graph.Log => Some(@moonwnpu.Log)
    @graph.Neg => Some(@moonwnpu.Neg)
    @graph.Sqrt => Some(@moonwnpu.Sqrt)
    @graph.MulMat => Some(@moonwnpu.MatMul)
    @graph.SoftMax(_) => Some(@moonwnpu.Softmax(-1))
    @graph.Sum(a) => Some(@moonwnpu.ReduceSum(a))
    @graph.Transpose | @graph.Permute(_) => Some(@moonwnpu.Transpose([]))
    @graph.Reshape(_) | @graph.View(_) | @graph.Cpy | @graph.Cont =>
      Some(@moonwnpu.Reshape([]))
    _ => None
  }
}

///|
fn GraphPartitioner::node_supported(
  self : GraphPartitioner,
  node : @graph.Node,
) -> Bool {
  if !op_supported(node.op()) {
    return false
  }
  let kind = match map_op_kind(node.op()) {
    Some(k) => k
    None => return false
  }
  let descs : Array[@moonwnpu.OperandDescriptor] = []
  for s in node.src() {
    let dt = to_wnpu_dtype(s.dtype()) catch { _ => return false }
    descs.push(
      @moonwnpu.OperandDescriptor::new(data_type=dt, shape=row_major_shape(s)),
    )
  }
  self.limits.supports_node(kind, descs[:])
}

///|
/// Partition `graph` in topological order into contiguous NPU and fallback slices,
/// merging tiny NPU islands below `min_offload_ops` into fallback to avoid ping-pong copies.
pub fn GraphPartitioner::partition(
  self : GraphPartitioner,
  graph : @graph.Graph,
) -> PartitionPlan {
  let nodes = graph.nodes()
  if nodes.is_empty() {
    return { slices: [], npu_ops: 0, fallback_ops: 0, }
  }
  let flags = Array::makei(nodes.length(), fn(i) {
    self.node_supported(nodes[i])
  })
  let raw : Array[PartitionSlice] = []
  let mut start = 0
  let mut cur = if flags[0] { Npu } else { Fallback }
  for i in 1..<flags.length() {
    let next = if flags[i] { Npu } else { Fallback }
    if next != cur {
      raw.push({ kind: cur, first: start, last: i, })
      start = i
      cur = next
    }
  }
  raw.push({ kind: cur, first: start, last: flags.length(), })

  let min_ops = if self.config.min_offload_ops < 1 {
    1
  } else {
    self.config.min_offload_ops
  }
  let merged : Array[PartitionSlice] = []
  for slice in raw {
    let eff_kind = if slice.kind == Npu && slice.len() < min_ops {
      Fallback
    } else {
      slice.kind
    }
    if merged.length() > 0 && merged[merged.length() - 1].kind == eff_kind {
      let prev = merged[merged.length() - 1]
      merged[merged.length() - 1] = {
        kind: eff_kind,
        first: prev.first,
        last: slice.last,
      }
    } else {
      merged.push({ kind: eff_kind, first: slice.first, last: slice.last, })
    }
  }

  let mut npu_ops = 0
  let mut fb_ops = 0
  for slice in merged {
    match slice.kind {
      Npu => npu_ops = npu_ops + slice.len()
      Fallback => fb_ops = fb_ops + slice.len()
    }
  }
  { slices: merged, npu_ops, fallback_ops: fb_ops, }
}
