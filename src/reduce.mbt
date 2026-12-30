// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_reduce(
  op : OpKind,
  a : Array[Float],
  shape : Array[Int32],
  axis : Int32,
) -> Array[Float] raise Refused {
  let ax = norm_axis(shape.length(), axis)
  let mut outer = 1
  let mut inner = 1
  for i in 0..<ax {
    outer = outer * shape[i]
  }
  let dim = shape[ax]
  for i in (ax + 1)..<shape.length() {
    inner = inner * shape[i]
  }
  let out = Array::make(outer * inner, 0.0F)
  for o in 0..<outer {
    for in_i in 0..<inner {
      let at = fn(d : Int32) -> Float { a[(o * dim + d) * inner + in_i] }
      let val = match op {
        ReduceSum(_) | ReduceMean(_) => {
          let mut acc = 0.0
          for d in 0..<dim {
            acc = acc + at(d).to_double()
          }
          match op {
            ReduceMean(_) => Float::from_double(acc / dim.to_double())
            _ => Float::from_double(acc)
          }
        }
        ReduceMax(_) => {
          let mut b = at(0)
          for d in 1..<dim {
            let v = at(d)
            if v > b {
              b = v
            }
          }
          b
        }
        ReduceMin(_) => {
          let mut b = at(0)
          for d in 1..<dim {
            let v = at(d)
            if v < b {
              b = v
            }
          }
          b
        }
        ReduceProd(_) => {
          let mut p = 1.0
          for d in 0..<dim {
            p = p * at(d).to_double()
          }
          Float::from_double(p)
        }
        ReduceL1(_) => {
          let mut acc = 0.0
          for d in 0..<dim {
            acc = acc + at(d).to_double().abs()
          }
          Float::from_double(acc)
        }
        ReduceL2(_) => {
          let mut acc = 0.0
          for d in 0..<dim {
            let v = at(d).to_double()
            acc = acc + v * v
          }
          Float::from_double(acc.sqrt())
        }
        ReduceLogSumExp(_) => {
          let mut mx = at(0)
          for d in 1..<dim {
            let v = at(d)
            if v > mx {
              mx = v
            }
          }
          let mut acc = 0.0
          for d in 0..<dim {
            acc = acc + @math.exp((at(d) - mx).to_double())
          }
          Float::from_double(mx.to_double() + @math.ln(acc))
        }
        ArgMax(_) => {
          let mut b = at(0)
          let mut bi = 0
          for d in 1..<dim {
            let v = at(d)
            if v > b {
              b = v
              bi = d
            }
          }
          Float::reinterpret_from_int(bi)
        }
        ArgMin(_) => {
          let mut b = at(0)
          let mut bi = 0
          for d in 1..<dim {
            let v = at(d)
            if v < b {
              b = v
              bi = d
            }
          }
          Float::reinterpret_from_int(bi)
        }
        _ => 0.0F
      }
      out[o * inner + in_i] = val
    }
  }
  out
}

///|
pub impl NpuDriver for RefNpuDriver with fn name(self) {
  self.driver_name
}

///|
pub impl NpuDriver for RefNpuDriver with fn available(self) {
  self.is_available
}

///|
pub impl NpuDriver for RefNpuDriver with fn limits(self) {
  self.op_limits
}

///|
pub impl NpuDriver for RefNpuDriver with fn create_tensor(self, handle, desc) {
  let byte_len = desc.byte_length()
  self.store[handle.id] = Bytes::make(byte_len, b'\x00')
}

///|
pub impl NpuDriver for RefNpuDriver with fn write_tensor(self, handle, data) {
  self.store[handle.id] = data.to_owned()
}

///|
pub impl NpuDriver for RefNpuDriver with fn read_tensor(self, handle, _len) {
  match self.store.get(handle.id) {
    Some(b) => b
    None => raise Refused("resident tensor handle \{handle.id} not found")
  }
}

///|
pub impl NpuDriver for RefNpuDriver with fn destroy_tensor(self, handle) {
  self.store.remove(handle.id)
}

///|
pub impl NpuDriver for RefNpuDriver with fn compile(self, graph) {
  if !self.is_available {
    raise Refused("driver \"\{self.driver_name}\" is unavailable")
  }
  graph
}

///|
pub impl NpuDriver for RefNpuDriver with fn dispatch(
  self,
  graph,
  inputs,
  outputs,
) {
  if !self.is_available {
    raise Refused("driver \"\{self.driver_name}\" is unavailable")
  }
  let values : Map[Int32, Array[Float]] = Map([])
  let shapes : Map[Int32, Array[Int32]] = Map([])
  for inp in graph.inputs {
    let t = match inputs.get(inp.name) {
      Some(t) => t
      None => raise Refused("missing graph input \"\{inp.name}\"")
    }
    if t.destroyed {
      raise Refused("input tensor \"\{inp.name}\" is destroyed")
    }
    if t.descriptor.data_type != Float32 {
      raise Refused("RefNpuDriver currently executes Float32 tensors")
    }
    let raw = match self.store.get(t.handle.id) {
      Some(b) => b
      None => raise Refused("resident tensor for \"\{inp.name}\" not found")
    }
    values[inp.id] = f32_from_bytes(raw)
    shapes[inp.id] = t.descriptor.shape.copy()
  }
  for cst in graph.constants {
    if cst.descriptor.data_type != Float32 {
      raise Refused("RefNpuDriver currently executes Float32 constants")
    }
    values[cst.id] = f32_from_bytes(cst.data)
    shapes[cst.id] = cst.descriptor.shape.copy()
  }
  for node in graph.nodes {
    let out_vals = eval_node(node, values, shapes)
    values[node.output] = out_vals
    shapes[node.output] = node.descriptor.shape.copy()
  }
  for out in graph.outputs {
    let dst = match outputs.get(out.name) {
      Some(t) => t
      None => raise Refused("missing graph output \"\{out.name}\"")
    }
    if dst.destroyed {
      raise Refused("output tensor \"\{out.name}\" is destroyed")
    }
    let vals = values.get(out.id).unwrap()
    let bytes = bytes_from_f32(vals)
    let want_len = dst.descriptor.byte_length()
    if bytes.length() != want_len {
      raise Refused(
        "output \"\{out.name}\" byte mismatch: got \{bytes.length()}, expected \{want_len}",
      )
    }
    self.store[dst.handle.id] = bytes
  }
}
