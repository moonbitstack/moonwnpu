// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
extern "js" fn js_webnn_available() -> Bool =
  #| () => typeof globalThis !== "undefined" && typeof globalThis.navigator !== "undefined" && typeof globalThis.navigator.ml !== "undefined"

///|
pub fn webnn_available() -> Bool {
  js_webnn_available()
}
