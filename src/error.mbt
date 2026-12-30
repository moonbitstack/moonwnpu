// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Raised when a graph, tensor or descriptor request cannot be honoured.
#derive(Eq, @debug.Debug)
pub(all) suberror Refused {
  Refused(String)
}

///|
/// Format a `Refused` error for display.
pub impl Show for Refused with fn output(self, logger) {
  let Refused(msg) = self
  logger.write_string("Refused(")
  logger.write_string(msg)
  logger.write_string(")")
}

///|
/// Classify `Refused` under `@moonward.ErrorClass::Refused`.
pub impl @moonward.ErrorClassified for Refused with fn error_class(_self) {
  @moonward.Refused
}

///|
/// Return the human-readable reason carried by this refusal.
pub fn Refused::message(self : Refused) -> String {
  let Refused(msg) = self
  msg
}

///|
/// Raised when a tensor, rank or hardware limit is exceeded.
#derive(Eq, @debug.Debug)
pub(all) suberror Exceeded {
  Exceeded(String)
}

///|
/// Format an `Exceeded` error for display.
pub impl Show for Exceeded with fn output(self, logger) {
  let Exceeded(msg) = self
  logger.write_string("Exceeded(")
  logger.write_string(msg)
  logger.write_string(")")
}

///|
/// Classify `Exceeded` under `@moonward.ErrorClass::Exceeded`.
pub impl @moonward.ErrorClassified for Exceeded with fn error_class(_self) {
  @moonward.Exceeded
}

///|
/// Return the human-readable reason carried by this limit violation.
pub fn Exceeded::message(self : Exceeded) -> String {
  let Exceeded(msg) = self
  msg
}

///|
/// Raised when the underlying NPU device or driver context fails unexpectedly.
#derive(Eq, @debug.Debug)
pub(all) suberror Broken {
  Broken(String)
}

///|
/// Format a `Broken` error for display.
pub impl Show for Broken with fn output(self, logger) {
  let Broken(msg) = self
  logger.write_string("Broken(")
  logger.write_string(msg)
  logger.write_string(")")
}

///|
/// Classify `Broken` under `@moonward.ErrorClass::Broken`.
pub impl @moonward.ErrorClassified for Broken with fn error_class(_self) {
  @moonward.Broken
}

///|
/// Return the human-readable reason carried by this failure.
pub fn Broken::message(self : Broken) -> String {
  let Broken(msg) = self
  msg
}
