// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
test "GraphBuilder executes reshape, transpose, reductions and normalizations" {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  )
  let flat = b.reshape(x, new_shape=[4])
  let tr = b.transpose(x, permutation=[1, 0])
  let mm = b.matmul(x, x)
  let row_sum = b.reduce_sum(mm, axis=1)
  let norm = b.layer_normalization(tr, epsilon=1.0e-5F)
  let decay = b.scale(b.sqrt(b.exp(b.neg(x))), scale=2.0F)
  let col_soft = b.softmax(x, axis=0)
  let graph = b.build({
    "flat": flat,
    "tr": tr,
    "row_sum": row_sum,
    "norm": norm,
    "decay": decay,
    "col_soft": col_soft,
  })

  let mk = fn(
    shape : Array[Int32],
  ) -> @moonwnpu.MlTensor raise @moonwnpu.Refused {
    ctx.create_tensor(
      @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape~),
    )
  }
  let in_t = mk([2, 2])
  ctx.write_tensor(in_t, @moonwnpu.bytes_from_f32([1.0F, 2.0F, 3.0F, 4.0F]))
  let flat_t = mk([4])
  let tr_t = mk([2, 2])
  let row_sum_t = mk([2, 1])
  let norm_t = mk([2, 2])
  let decay_t = mk([2, 2])
  let soft_t = mk([2, 2])
  ctx.dispatch(graph, { "x": in_t }, {
    "flat": flat_t,
    "tr": tr_t,
    "row_sum": row_sum_t,
    "norm": norm_t,
    "decay": decay_t,
    "col_soft": soft_t,
  })
  let read = fn(
    t : @moonwnpu.MlTensor,
  ) -> Array[Float] raise @moonwnpu.Refused {
    @moonwnpu.f32_from_bytes(ctx.read_tensor(t))
  }
  assert_eq(read(flat_t), [1.0F, 2.0F, 3.0F, 4.0F])
  assert_eq(read(tr_t), [1.0F, 3.0F, 2.0F, 4.0F])
  assert_eq(read(row_sum_t), [17.0F, 37.0F])
  let norm_v = read(norm_t)
  assert_eq(norm_v.length(), 4)
  assert_true((norm_v[0] + 1.0F).abs() < 1.0e-5F)
  assert_true((norm_v[1] - 1.0F).abs() < 1.0e-5F)
  assert_true((norm_v[2] + 1.0F).abs() < 1.0e-5F)
  assert_true((norm_v[3] - 1.0F).abs() < 1.0e-5F)
  let decay_v = read(decay_t)
  assert_true((decay_v[0] - 2.0F * 0.60653066F).abs() < 1.0e-5F)
  assert_true((decay_v[3] - 2.0F * 0.13533528F).abs() < 1.0e-5F)
  let soft_v = read(soft_t)
  assert_true((soft_v[0] + soft_v[2] - 1.0F).abs() < 1.0e-5F)
  assert_true((soft_v[1] + soft_v[3] - 1.0F).abs() < 1.0e-5F)
}

///|
test "WebNN builders and tensors refuse invalid shapes, flags and lost contexts" {
  let ctx = @moonwnpu.Context::reference()
  let b = @moonwnpu.GraphBuilder::new(ctx)
  let x = b.input(
    "x",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[2, 2]),
  )
  let scalar = b.input(
    "s",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[]),
  )
  let ints = b.input(
    "i",
    @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Int32, shape=[2, 2]),
  )

  let refused = fn(f : () -> Unit raise @moonwnpu.Refused) -> Bool {
    try {
      f()
      false
    } catch {
      @moonwnpu.Refused(_) => true
    }
  }
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ignore(
        b.constant(
          @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[
            2,
          ]),
          @moonwnpu.bytes_from_f32([1.0F]),
        ),
      )
    }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      let w = b.input(
        "w",
        @moonwnpu.OperandDescriptor::new(data_type=@moonwnpu.Float32, shape=[
          3, 2,
        ]),
      )
      ignore(b.matmul(x, w))
    }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused { ignore(b.reshape(x, new_shape=[3])) }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ignore(b.transpose(x, permutation=[0, 0]))
    }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused { ignore(b.softmax(x, axis=2)) }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused { ignore(b.reduce_sum(x, axis=-3)) }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ignore(b.layer_normalization(scalar))
    }),
  )
  assert_true(refused(fn() raise @moonwnpu.Refused { ignore(b.add(x, ints)) }))
  assert_true(refused(fn() raise @moonwnpu.Refused { ignore(b.build({})) }))

  let t = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[2]),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ctx.write_tensor(t, @moonwnpu.bytes_from_f32([1.0F]))
    }),
  )
  let read_only = ctx.create_tensor(
    @moonwnpu.TensorDescriptor::new(
      data_type=@moonwnpu.Float32,
      shape=[2],
      readable=false,
    ),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused { ignore(ctx.read_tensor(read_only)) }),
  )
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ignore(@moonwnpu.f32_from_bytes(b"\x00\x01\x02"))
    }),
  )

  ctx.destroy()
  assert_true(
    refused(fn() raise @moonwnpu.Refused {
      ignore(
        ctx.create_tensor(
          @moonwnpu.TensorDescriptor::new(data_type=@moonwnpu.Float32, shape=[1]),
        ),
      )
    }),
  )
}
