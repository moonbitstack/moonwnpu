// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// A named graph input and its operand descriptor.
#derive(Eq, @debug.Debug)
pub struct GraphInput {
  id : Int32
  name : String
  descriptor : OperandDescriptor
}

///|
/// Return the operand id assigned to this input.
pub fn GraphInput::id(self : GraphInput) -> Int32 {
  self.id
}

///|
/// Return the input name used when binding tensors.
pub fn GraphInput::name(self : GraphInput) -> String {
  self.name
}

///|
/// Return the operand descriptor of this input.
pub fn GraphInput::descriptor(self : GraphInput) -> OperandDescriptor {
  self.descriptor
}

///|
/// A constant operand and its raw little-endian bytes.
#derive(Eq, @debug.Debug)
pub struct GraphConstant {
  id : Int32
  descriptor : OperandDescriptor
  data : Bytes
}

///|
/// Return the operand id assigned to this constant.
pub fn GraphConstant::id(self : GraphConstant) -> Int32 {
  self.id
}

///|
/// Return the operand descriptor of this constant.
pub fn GraphConstant::descriptor(self : GraphConstant) -> OperandDescriptor {
  self.descriptor
}

///|
/// Return the constant payload bytes.
pub fn GraphConstant::data(self : GraphConstant) -> Bytes {
  self.data
}

///|
/// One operator node in a compiled graph.
#derive(Eq, @debug.Debug)
pub struct GraphNode {
  op : OpKind
  inputs : Array[Int32]
  output : Int32
  descriptor : OperandDescriptor
}

///|
/// Return the operator executed by this node.
pub fn GraphNode::op(self : GraphNode) -> OpKind {
  self.op
}

///|
/// Return the operand ids consumed by this node.
pub fn GraphNode::inputs(self : GraphNode) -> Array[Int32] {
  self.inputs
}

///|
/// Return the operand id produced by this node.
pub fn GraphNode::output(self : GraphNode) -> Int32 {
  self.output
}

///|
/// Return the output descriptor of this node.
pub fn GraphNode::descriptor(self : GraphNode) -> OperandDescriptor {
  self.descriptor
}

///|
/// A named graph output and its operand descriptor.
#derive(Eq, @debug.Debug)
pub struct GraphOutput {
  id : Int32
  name : String
  descriptor : OperandDescriptor
}

///|
/// Return the operand id of this output.
pub fn GraphOutput::id(self : GraphOutput) -> Int32 {
  self.id
}

///|
/// Return the output name used when binding tensors.
pub fn GraphOutput::name(self : GraphOutput) -> String {
  self.name
}

///|
/// Return the operand descriptor of this output.
pub fn GraphOutput::descriptor(self : GraphOutput) -> OperandDescriptor {
  self.descriptor
}

///|
/// A compiled, driver-approved graph ready for dispatch.
pub struct CompiledGraph {
  inputs : Array[GraphInput]
  constants : Array[GraphConstant]
  nodes : Array[GraphNode]
  outputs : Array[GraphOutput]
  driver_name : String
}

///|
/// Return the graph inputs in declaration order.
pub fn CompiledGraph::inputs(self : CompiledGraph) -> Array[GraphInput] {
  self.inputs
}

///|
/// Return the graph constants in declaration order.
pub fn CompiledGraph::constants(self : CompiledGraph) -> Array[GraphConstant] {
  self.constants
}

///|
/// Return the operator nodes in topological order.
pub fn CompiledGraph::nodes(self : CompiledGraph) -> Array[GraphNode] {
  self.nodes
}

///|
/// Return the declared graph outputs.
pub fn CompiledGraph::outputs(self : CompiledGraph) -> Array[GraphOutput] {
  self.outputs
}

///|
/// Return the name of the driver that compiled this graph.
pub fn CompiledGraph::driver_name(self : CompiledGraph) -> String {
  self.driver_name
}
