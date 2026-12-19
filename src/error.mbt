// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Raised when a graph, tensor or descriptor request cannot be honoured.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  Refused(String)
}

///|
/// Raised when a graph, tensor or descriptor request cannot be honoured.
pub impl Show for Refused with fn output(self, logger) {
  let Refused(msg) = self
  logger.write_string("Refused(")
  logger.write_string(msg)
  logger.write_string(")")
}

///|
/// Return the human-readable reason carried by this refusal.
pub fn Refused::message(self : Refused) -> String {
  let Refused(msg) = self
  msg
}
