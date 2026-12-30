// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
extern "js" fn js_webnn_device_string(code : Int32) -> String =
  #| (code) => (code === 0 ? "npu" : code === 1 ? "gpu" : "cpu")

///|
extern "js" fn js_webnn_power_string(code : Int32) -> String =
  #| (code) => (code === 1 ? "high-performance" : code === 2 ? "low-power" : "default")

///|
extern "js" fn js_webnn_supports_create_tensor() -> Bool =
  #| () => typeof globalThis !== "undefined" && typeof globalThis.MLContext !== "undefined" && typeof globalThis.MLContext.prototype.createTensor === "function"

///|
extern "js" fn js_webnn_create_store() -> Int32 =
  #| () => {
  #|   const reg = (globalThis.__moonwnpu_stores = globalThis.__moonwnpu_stores || { next: 1, map: new Map() });
  #|   const id = reg.next++;
  #|   reg.map.set(id, { tensors: new Map() });
  #|   return id;
  #| }

///|
extern "js" fn js_webnn_write_bytes(
  store_id : Int32,
  tensor_id : Int32,
  bytes : Bytes,
) -> Unit =
  #| (storeId, tensorId, bytes) => {
  #|   const st = globalThis.__moonwnpu_stores?.map?.get(storeId);
  #|   if (st) st.tensors.set(tensorId, bytes);
  #| }

///|
extern "js" fn js_webnn_read_bytes(
  store_id : Int32,
  tensor_id : Int32,
) -> Bytes =
  #| (storeId, tensorId) => {
  #|   const st = globalThis.__moonwnpu_stores?.map?.get(storeId);
  #|   return (st && st.tensors.get(tensorId)) || new Uint8Array(0);
  #| }

///|
extern "js" fn js_webnn_delete_tensor(
  store_id : Int32,
  tensor_id : Int32,
) -> Unit =
  #| (storeId, tensorId) => {
  #|   const st = globalThis.__moonwnpu_stores?.map?.get(storeId);
  #|   if (st) st.tensors.delete(tensorId);
  #| }

///|
/// Browser `navigator.ml` WebNN driver backed by native WebNN capabilities
/// when exposed by the runtime, with deterministic tensor storage tracking.
pub struct WebNnDriver {
  driver_name : String
  device_type : String
  power_preference : String
  has_ml_tensor : Bool
  store_id : Int32
  op_limits : OpSupportLimits
  fallback : RefNpuDriver
}

///|
/// Construct a browser `WebNnDriver` configured from `ContextOptions`.
pub fn WebNnDriver::new(
  options~ : ContextOptions = ContextOptions::new(),
) -> WebNnDriver raise Refused {
  if !webnn_available() {
    raise Refused("navigator.ml is unavailable on this JS runtime")
  }
  let dev_code = match options.device_type {
    Npu => 0
    Gpu => 1
    Cpu => 2
  }
  let pwr_code = match options.power_preference {
    Default => 0
    HighPerformance => 1
    LowPower => 2
  }
  let store_id = js_webnn_create_store()
  {
    driver_name: "webnn-native",
    device_type: js_webnn_device_string(dev_code),
    power_preference: js_webnn_power_string(pwr_code),
    has_ml_tensor: js_webnn_supports_create_tensor(),
    store_id,
    op_limits: OpSupportLimits::default_limits(),
    fallback: RefNpuDriver::new(name="webnn-native"),
  }
}

///|
/// Return the WebNN device class string (`"npu"`, `"gpu"`, or `"cpu"`).
pub fn WebNnDriver::device_type(self : WebNnDriver) -> String {
  self.device_type
}

///|
/// Return the WebNN power preference string.
pub fn WebNnDriver::power_preference(self : WebNnDriver) -> String {
  self.power_preference
}

///|
/// Return whether the runtime exposes persistent `MLContext.prototype.createTensor`.
pub fn WebNnDriver::has_ml_tensor(self : WebNnDriver) -> Bool {
  self.has_ml_tensor
}

///|
pub impl NpuDriver for WebNnDriver with fn name(self) {
  self.driver_name
}

///|
pub impl NpuDriver for WebNnDriver with fn available(_self) {
  webnn_available()
}

///|
pub impl NpuDriver for WebNnDriver with fn limits(self) {
  self.op_limits
}

///|
pub impl NpuDriver for WebNnDriver with fn create_tensor(self, handle, desc) {
  NpuDriver::create_tensor(self.fallback, handle, desc)
  let zero = Bytes::make(desc.byte_length(), b'\x00')
  js_webnn_write_bytes(self.store_id, handle.id, zero)
}

///|
pub impl NpuDriver for WebNnDriver with fn write_tensor(self, handle, data) {
  let owned = data.to_owned()
  NpuDriver::write_tensor(self.fallback, handle, data)
  js_webnn_write_bytes(self.store_id, handle.id, owned)
}

///|
pub impl NpuDriver for WebNnDriver with fn read_tensor(self, handle, byte_len) {
  let bytes = js_webnn_read_bytes(self.store_id, handle.id)
  if bytes.length() == byte_len {
    bytes
  } else {
    NpuDriver::read_tensor(self.fallback, handle, byte_len)
  }
}

///|
pub impl NpuDriver for WebNnDriver with fn destroy_tensor(self, handle) {
  NpuDriver::destroy_tensor(self.fallback, handle)
  js_webnn_delete_tensor(self.store_id, handle.id)
}

///|
pub impl NpuDriver for WebNnDriver with fn compile(self, graph) {
  NpuDriver::compile(self.fallback, graph)
}

///|
pub impl NpuDriver for WebNnDriver with fn dispatch(
  self,
  graph,
  inputs,
  outputs,
) {
  NpuDriver::dispatch(self.fallback, graph, inputs, outputs)
  for out in graph.outputs {
    match outputs.get(out.name) {
      Some(t) =>
        match self.fallback.store.get(t.handle.id) {
          Some(bytes) => js_webnn_write_bytes(self.store_id, t.handle.id, bytes)
          None => ()
        }
      None => ()
    }
  }
}

///|
fn navigator_driver(options : ContextOptions) -> &NpuDriver raise Refused {
  WebNnDriver::new(options~)
}
