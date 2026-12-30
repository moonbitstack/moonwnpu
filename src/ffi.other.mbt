// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Return whether the current runtime exposes `navigator.ml`.
pub fn webnn_available() -> Bool {
  false
}

///|
/// Non-JS runtimes have no browser `navigator.ml` driver.
fn navigator_driver(_options : ContextOptions) -> &NpuDriver raise Refused {
  raise Refused("WebNN navigator.ml driver is only available on the js target")
}
