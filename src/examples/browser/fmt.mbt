// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn fmt_f(v : Float) -> String {
  v.to_string()
}

///|
fn fmt_values(xs : Array[Float]) -> String {
  let b = StringBuilder()
  b.write_char('[')
  for i, x in xs {
    if i > 0 {
      b.write_string(", ")
    }
    b.write_string(fmt_f(x))
  }
  b.write_char(']')
  b.to_string()
}

///|
fn fmt_ints(xs : Array[Int32]) -> String {
  let b = StringBuilder()
  b.write_char('[')
  for i, x in xs {
    if i > 0 {
      b.write_string(", ")
    }
    b.write_string("\{x}")
  }
  b.write_char(']')
  b.to_string()
}

///|
fn dtype_name(dt : @moonwnpu.DataType) -> String {
  match dt {
    @moonwnpu.Float32 => "f32"
    @moonwnpu.Float16 => "f16"
    @moonwnpu.Int32 => "i32"
    @moonwnpu.Uint32 => "u32"
    @moonwnpu.Int64 => "i64"
    @moonwnpu.Uint64 => "u64"
    @moonwnpu.Int8 => "i8"
    @moonwnpu.Uint8 => "u8"
    @moonwnpu.Int4 => "i4"
    @moonwnpu.Uint4 => "u4"
  }
}

///|
fn desc_text(d : @moonwnpu.OperandDescriptor) -> String {
  "\{dtype_name(d.data_type)}\{fmt_ints(d.shape)}"
}

///|
fn op_text(op : @moonwnpu.OpKind) -> String {
  match op {
    @moonwnpu.Add => "add"
    @moonwnpu.Sub => "sub"
    @moonwnpu.Mul => "mul"
    @moonwnpu.Div => "div"
    @moonwnpu.MatMul => "matmul"
    @moonwnpu.Relu => "relu"
    @moonwnpu.Gelu => "gelu"
    @moonwnpu.Tanh => "tanh"
    @moonwnpu.Sigmoid => "sigmoid"
    @moonwnpu.Softmax(axis) => "softmax(axis=\{axis})"
    @moonwnpu.LayerNormalization(eps) =>
      "layer_normalization(eps=\{fmt_f(eps)})"
    @moonwnpu.Reshape(shape) => "reshape(\{fmt_ints(shape)})"
    @moonwnpu.Transpose(perm) => "transpose(\{fmt_ints(perm)})"
    @moonwnpu.ReduceSum(axis) => "reduce_sum(axis=\{axis})"
    @moonwnpu.Exp => "exp"
    @moonwnpu.Log => "log"
    @moonwnpu.Neg => "neg"
    @moonwnpu.Sqrt => "sqrt"
    @moonwnpu.Scale(s) => "scale(\{fmt_f(s)})"
    @moonwnpu.Where => "where"
    @moonwnpu.Clamp(lo, hi) => "clamp(\{fmt_f(lo)}, \{fmt_f(hi)})"
    @moonwnpu.ReduceMean(axis) => "reduce_mean(axis=\{axis})"
    @moonwnpu.ReduceMax(axis) => "reduce_max(axis=\{axis})"
    @moonwnpu.ArgMax(axis) => "arg_max(axis=\{axis})"
    @moonwnpu.QuantizeLinear(s, zp) =>
      "quantize_linear(scale=\{fmt_f(s)}, zp=\{zp})"
    @moonwnpu.DequantizeLinear(s, zp) =>
      "dequantize_linear(scale=\{fmt_f(s)}, zp=\{zp})"
    other => @moonwnpu.op_limit_key(other)
  }
}

///|
fn describe_graph(graph : @moonwnpu.CompiledGraph) -> String {
  let b = StringBuilder()
  b.write_string("CompiledGraph { driver: \{graph.driver_name()} }\n")
  b.write_string("inputs\n")
  for input in graph.inputs() {
    b.write_string(
      "  #\{input.id()} \{input.name()} : \{desc_text(input.descriptor())}\n",
    )
  }
  b.write_string("constants\n")
  for constant in graph.constants() {
    b.write_string(
      "  #\{constant.id()} : \{desc_text(constant.descriptor())}  bytes=\{constant.data().length()}\n",
    )
  }
  b.write_string("nodes\n")
  for node in graph.nodes() {
    let ids = fmt_ints(node.inputs())
    b.write_string(
      "  \{op_text(node.op())}(\{ids}) -> #\{node.output()} : \{desc_text(node.descriptor())}\n",
    )
  }
  b.write_string("outputs\n")
  for output in graph.outputs() {
    b.write_string(
      "  \{output.name()} <- #\{output.id()} : \{desc_text(output.descriptor())}\n",
    )
  }
  b.to_string()
}

///|
fn device_name(d : @moonwnpu.DeviceType) -> String {
  match d {
    @moonwnpu.Npu => "Npu"
    @moonwnpu.Gpu => "Gpu"
    @moonwnpu.Cpu => "Cpu"
  }
}

///|
fn power_name(p : @moonwnpu.PowerPreference) -> String {
  match p {
    @moonwnpu.Default => "Default"
    @moonwnpu.HighPerformance => "HighPerformance"
    @moonwnpu.LowPower => "LowPower"
  }
}

///|
fn report_json(
  ok : Bool,
  title : String,
  descriptor : String,
  binding : String,
  trace : String,
  stamp : String,
) -> String {
  let j : Json = {
    "ok": Json::boolean(ok),
    "title": Json::string(title),
    "descriptor": Json::string(descriptor),
    "binding": Json::string(binding),
    "trace": Json::string(trace),
    "stamp": Json::string(stamp),
  }
  j.stringify()
}

///|
fn describe_moonggml(g : @graph.Graph) -> String {
  let b = StringBuilder()
  b.write_string(
    "moonggml graph: \{g.len()} nodes, \{g.inputs().length()} inputs, \{g.outputs().length()} outputs\n",
  )
  for i, node in g.nodes() {
    let srcs = node.src()
    let src_desc = StringBuilder()
    src_desc.write_char('(')
    for j, s in srcs {
      if j > 0 {
        src_desc.write_string(", ")
      }
      src_desc.write_string(fmt_ints(s.ne()))
    }
    src_desc.write_char(')')
    b.write_string(
      "  node \{i}: \{node.op().name()}\{src_desc.to_string()} -> \{fmt_ints(node.dst().ne())} \{node.dst().dtype()}\n",
    )
  }
  b.to_string()
}

///|
fn slices_text(slices : Array[@ggml_backend.Slice]) -> String {
  let b = StringBuilder()
  for i, slice in slices {
    if i > 0 {
      b.write_string(" -> ")
    }
    b.write_string(
      "[\{slice.backend().name()} nodes \{slice.first()}..\{slice.last()}]",
    )
  }
  b.to_string()
}
