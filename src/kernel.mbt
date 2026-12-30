// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn eval_conv2d(
  x : Array[Float],
  sx : Array[Int32],
  w : Array[Float],
  sw : Array[Int32],
  so : Array[Int32],
  opts : ConvOptions,
) -> Array[Float] {
  let (n, ic, ih, iw) = (sx[0], sx[1], sx[2], sx[3])
  let (oc, kc, kh, kw) = (sw[0], sw[1], sw[2], sw[3])
  let (oh, ow) = (so[2], so[3])
  let oc_per_g = oc / opts.groups
  let out = Array::make(n * oc * oh * ow, 0.0F)
  for b in 0..<n {
    for o in 0..<oc {
      let g = o / oc_per_g
      for oy in 0..<oh {
        for ox in 0..<ow {
          let mut acc = 0.0
          for c in 0..<kc {
            let ic_idx = g * kc + c
            for ky in 0..<kh {
              let iy = oy * opts.strides[0] +
                ky * opts.dilations[0] -
                opts.padding[0]
              if iy < 0 || iy >= ih {
                continue
              }
              for kx in 0..<kw {
                let ix = ox * opts.strides[1] +
                  kx * opts.dilations[1] -
                  opts.padding[2]
                if ix < 0 || ix >= iw {
                  continue
                }
                let xv = x[((b * ic + ic_idx) * ih + iy) * iw + ix].to_double()
                let wv = w[((o * kc + c) * kh + ky) * kw + kx].to_double()
                acc = acc + xv * wv
              }
            }
          }
          out[((b * oc + o) * oh + oy) * ow + ox] = Float::from_double(acc)
        }
      }
    }
  }
  out
}

///|
fn eval_pool2d(
  x : Array[Float],
  sx : Array[Int32],
  so : Array[Int32],
  kind : PoolKind,
  opts : PoolOptions,
) -> Array[Float] {
  let (n, c, ih, iw) = (sx[0], sx[1], sx[2], sx[3])
  let (oh, ow) = (so[2], so[3])
  let (kh, kw) = (opts.window[0], opts.window[1])
  let out = Array::make(n * c * oh * ow, 0.0F)
  for b in 0..<n {
    for ch in 0..<c {
      for oy in 0..<oh {
        for ox in 0..<ow {
          let mut acc = 0.0
          let mut cnt = 0
          let mut first = true
          for ky in 0..<kh {
            let iy = oy * opts.strides[0] +
              ky * opts.dilations[0] -
              opts.padding[0]
            if iy < 0 || iy >= ih {
              continue
            }
            for kx in 0..<kw {
              let ix = ox * opts.strides[1] +
                kx * opts.dilations[1] -
                opts.padding[2]
              if ix < 0 || ix >= iw {
                continue
              }
              let v = x[((b * c + ch) * ih + iy) * iw + ix].to_double()
              match kind {
                Max =>
                  if first || v > acc {
                    acc = v
                    first = false
                  }
                Average => acc = acc + v
                L2 => acc = acc + v * v
              }
              cnt = cnt + 1
            }
          }
          let res = match kind {
            Max => acc
            Average => if cnt > 0 { acc / cnt.to_double() } else { 0.0 }
            L2 => acc.sqrt()
          }
          out[((b * c + ch) * oh + oy) * ow + ox] = Float::from_double(res)
        }
      }
    }
  }
  out
}
