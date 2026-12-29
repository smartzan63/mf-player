//! Exact limited-range RGBA <-> YUV 4:2:0 (8-bit, planar) conversion.
//!
//! The arithmetic is bit-for-bit identical to the reference scalar
//! `rgba_to_yuv` / `yuv_to_rgba` kept in the tests:
//!
//! * `Y = clamp(16 + ((2991r + 10064g + 1016b + 8192) >> 14), 16, 235)` per pixel.
//! * Each 2x2 block averages R, G, B as `(sum + 2) / 4` first, then
//!   `U = clamp(128 + ((-1649r - 5547g + 7196b + 8192) >> 14), 16, 240)` and
//!   `V = clamp(128 + ((7196r - 6536g - 660b + 8192) >> 14), 16, 240)`.
//! * Decode with `c = Y - 16`, `u = U - 128`, `v = V - 128` (no pre-clamp):
//!   `R = clamp((298c + 459v + 128) >> 8)`, `G = clamp((298c - 55u - 136v + 128) >> 8)`,
//!   `B = clamp((298c + 541u + 128) >> 8)`, alpha 255.
//!
//! On aarch64 with NEON, 16 luma pixels per iteration are processed with
//! `std::arch::aarch64` intrinsics; the remaining tail (and every other target)
//! uses the scalar code. Both paths only touch the active part of each row, so
//! stride padding and bytes past the last active row are preserved.

/// Converts tightly packed RGBA (`width * 4` bytes per row) to planar YUV 4:2:0.
///
/// Panics unless `width` and `height` are positive and even, every stride is at
/// least its plane's active width, and every buffer is large enough
/// (`stride * (rows - 1) + active_width` for planes, `width * height * 4` for RGBA).
#[allow(clippy::too_many_arguments)]
pub fn rgba_to_yuv(
    rgba: &[u8],
    width: usize,
    height: usize,
    y: &mut [u8],
    y_stride: usize,
    u: &mut [u8],
    u_stride: usize,
    v: &mut [u8],
    v_stride: usize,
) {
    let rgba_len = frame_len(width, height);
    let (cw, ch) = (width / 2, height / 2);
    assert!(rgba.len() >= rgba_len, "RGBA buffer too small");
    assert!(
        y.len() >= plane_len(y_stride, height, width),
        "Y plane too small"
    );
    assert!(u.len() >= plane_len(u_stride, ch, cw), "U plane too small");
    assert!(v.len() >= plane_len(v_stride, ch, cw), "V plane too small");

    let row_bytes = width * 4;
    for cy in 0..ch {
        let y0 = cy * 2;
        let (src0, src1) = rgba[y0 * row_bytes..(y0 + 2) * row_bytes].split_at(row_bytes);
        let (top, bottom) = y.split_at_mut((y0 + 1) * y_stride);
        let y_row0 = &mut top[y0 * y_stride..][..width];
        let y_row1 = &mut bottom[..width];
        let u_row = &mut u[cy * u_stride..][..cw];
        let v_row = &mut v[cy * v_stride..][..cw];

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let done = neon::encode_row_pair(src0, src1, y_row0, y_row1, u_row, v_row);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let done = 0;
        encode_row_pair_scalar(src0, src1, y_row0, y_row1, u_row, v_row, done);
    }
}

/// Converts planar YUV 4:2:0 to tightly packed RGBA (`width * 4` bytes per row).
///
/// Panics under the same conditions as [`rgba_to_yuv`]; `out` must hold at
/// least `width * height * 4` bytes. Bytes beyond that are left untouched.
#[allow(clippy::too_many_arguments)]
pub fn yuv_to_rgba(
    y: &[u8],
    y_stride: usize,
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    width: usize,
    height: usize,
    out: &mut [u8],
) {
    let out_len = frame_len(width, height);
    let (cw, ch) = (width / 2, height / 2);
    assert!(out.len() >= out_len, "RGBA output buffer too small");
    assert!(
        y.len() >= plane_len(y_stride, height, width),
        "Y plane too small"
    );
    assert!(u.len() >= plane_len(u_stride, ch, cw), "U plane too small");
    assert!(v.len() >= plane_len(v_stride, ch, cw), "V plane too small");

    let row_bytes = width * 4;
    for (row, out_row) in out[..out_len].chunks_exact_mut(row_bytes).enumerate() {
        let y_row = &y[row * y_stride..][..width];
        let u_row = &u[row / 2 * u_stride..][..cw];
        let v_row = &v[row / 2 * v_stride..][..cw];

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let done = neon::decode_row(y_row, u_row, v_row, out_row);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let done = 0;
        decode_row_scalar(y_row, u_row, v_row, out_row, done);
    }
}

fn frame_len(width: usize, height: usize) -> usize {
    assert!(width > 0 && height > 0, "frame dimensions must be positive");
    assert!(
        width.is_multiple_of(2) && height.is_multiple_of(2),
        "frame dimensions must be even"
    );
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .expect("frame size overflows usize")
}

/// Minimum length of a plane with `rows >= 1` rows of `active` bytes.
fn plane_len(stride: usize, rows: usize, active: usize) -> usize {
    assert!(stride >= active, "plane stride smaller than active width");
    stride
        .checked_mul(rows - 1)
        .and_then(|n| n.checked_add(active))
        .expect("plane size overflows usize")
}

fn luma(r: i32, g: i32, b: i32) -> u8 {
    (16 + ((2991 * r + 10064 * g + 1016 * b + 8192) >> 14)).clamp(16, 235) as u8
}

fn chroma_u(r: i32, g: i32, b: i32) -> u8 {
    (128 + ((-1649 * r - 5547 * g + 7196 * b + 8192) >> 14)).clamp(16, 240) as u8
}

fn chroma_v(r: i32, g: i32, b: i32) -> u8 {
    (128 + ((7196 * r - 6536 * g - 660 * b + 8192) >> 14)).clamp(16, 240) as u8
}

/// Scalar encode of luma pixels `start..` (even) of one row pair.
fn encode_row_pair_scalar(
    src0: &[u8],
    src1: &[u8],
    y0: &mut [u8],
    y1: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    start: usize,
) {
    debug_assert!(start.is_multiple_of(2));
    for cx in start / 2..u.len() {
        let mut sum = [0i32; 3];
        for x in cx * 2..cx * 2 + 2 {
            let p0 = &src0[x * 4..x * 4 + 3];
            let p1 = &src1[x * 4..x * 4 + 3];
            y0[x] = luma(p0[0] as i32, p0[1] as i32, p0[2] as i32);
            y1[x] = luma(p1[0] as i32, p1[1] as i32, p1[2] as i32);
            for c in 0..3 {
                sum[c] += p0[c] as i32 + p1[c] as i32;
            }
        }
        let (r, g, b) = ((sum[0] + 2) / 4, (sum[1] + 2) / 4, (sum[2] + 2) / 4);
        u[cx] = chroma_u(r, g, b);
        v[cx] = chroma_v(r, g, b);
    }
}

/// Scalar decode of pixels `start..` of one row.
fn decode_row_scalar(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8], start: usize) {
    for x in start..y.len() {
        let c = y[x] as i32 - 16;
        let u = u[x / 2] as i32 - 128;
        let v = v[x / 2] as i32 - 128;
        let px = &mut out[x * 4..x * 4 + 4];
        px[0] = ((298 * c + 459 * v + 128) >> 8).clamp(0, 255) as u8;
        px[1] = ((298 * c - 55 * u - 136 * v + 128) >> 8).clamp(0, 255) as u8;
        px[2] = ((298 * c + 541 * u + 128) >> 8).clamp(0, 255) as u8;
        px[3] = 255;
    }
}

/// NEON kernels. All intermediates are widened so no lane can overflow:
/// luma sums stay below 2^22 in u32, chroma/decode sums below 2^21 in i32,
/// 2x2 channel sums below 2^10 in u16. Shifts match Rust's `>>` (logical for
/// non-negative values, arithmetic for signed), so results are exact.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use std::arch::aarch64::*;

    /// Luma pixels handled per iteration.
    const LANES: usize = 16;

    /// Encodes the largest multiple of 16 luma pixels of a row pair and returns
    /// that count; the caller converts the rest.
    pub(super) fn encode_row_pair(
        src0: &[u8],
        src1: &[u8],
        y0: &mut [u8],
        y1: &mut [u8],
        u: &mut [u8],
        v: &mut [u8],
    ) -> usize {
        let width = y0.len();
        let n = width - width % LANES;
        assert!(src0.len() >= width * 4 && src1.len() >= width * 4 && y1.len() >= width);
        assert!(u.len() >= width / 2 && v.len() >= width / 2);
        let mut x = 0;
        while x < n {
            // SAFETY: x + 16 <= n <= width, so RGBA reads
            // [4x, 4x + 64) <= 4 * width, luma writes [x, x + 16) <= width and
            // chroma writes [x/2, x/2 + 8) <= width / 2, all within the asserted lengths.
            // NEON is guaranteed by the module's cfg.
            unsafe {
                let p0 = vld4q_u8(src0.as_ptr().add(x * 4));
                let p1 = vld4q_u8(src1.as_ptr().add(x * 4));
                vst1q_u8(y0.as_mut_ptr().add(x), luma16(p0));
                vst1q_u8(y1.as_mut_ptr().add(x), luma16(p1));
                let r = average_2x2(p0.0, p1.0);
                let g = average_2x2(p0.1, p1.1);
                let b = average_2x2(p0.2, p1.2);
                vst1_u8(
                    u.as_mut_ptr().add(x / 2),
                    chroma8(r, g, b, -1649, -5547, 7196),
                );
                vst1_u8(
                    v.as_mut_ptr().add(x / 2),
                    chroma8(r, g, b, 7196, -6536, -660),
                );
            }
            x += LANES;
        }
        n
    }

    /// Decodes the largest multiple of 16 pixels of a row and returns that
    /// count; the caller converts the rest.
    pub(super) fn decode_row(y: &[u8], u: &[u8], v: &[u8], out: &mut [u8]) -> usize {
        let width = y.len();
        let n = width - width % LANES;
        assert!(u.len() >= width / 2 && v.len() >= width / 2 && out.len() >= width * 4);
        let mut x = 0;
        while x < n {
            // SAFETY: x + 16 <= n <= width, so luma reads [x, x + 16),
            // chroma [x/2, x/2 + 8) and RGBA writes [4x, 4x + 64), all within
            // the asserted lengths. NEON is guaranteed by the module's cfg.
            unsafe {
                let luma = vld1q_u8(y.as_ptr().add(x));
                let c_lo = vsubq_s16(widen(vget_low_u8(luma)), vdupq_n_s16(16));
                let c_hi = vsubq_s16(widen(vget_high_u8(luma)), vdupq_n_s16(16));
                let cu = vsubq_s16(widen(vld1_u8(u.as_ptr().add(x / 2))), vdupq_n_s16(128));
                let cv = vsubq_s16(widen(vld1_u8(v.as_ptr().add(x / 2))), vdupq_n_s16(128));
                // Each chroma sample covers two horizontally adjacent pixels.
                let lo = rgb8(c_lo, vzip1q_s16(cu, cu), vzip1q_s16(cv, cv));
                let hi = rgb8(c_hi, vzip2q_s16(cu, cu), vzip2q_s16(cv, cv));
                let px = uint8x16x4_t(
                    vcombine_u8(lo.0, hi.0),
                    vcombine_u8(lo.1, hi.1),
                    vcombine_u8(lo.2, hi.2),
                    vdupq_n_u8(255),
                );
                vst4q_u8(out.as_mut_ptr().add(x * 4), px);
            }
            x += LANES;
        }
        n
    }

    #[inline(always)]
    unsafe fn widen(a: uint8x8_t) -> int16x8_t {
        vreinterpretq_s16_u16(vmovl_u8(a))
    }

    /// `(2991r + 10064g + 1016b + 8192) >> 14` for 4 pixels.
    #[inline(always)]
    unsafe fn luma4(r: uint16x4_t, g: uint16x4_t, b: uint16x4_t) -> uint16x4_t {
        let acc = vdupq_n_u32(8192);
        let acc = vmlal_n_u16(acc, r, 2991);
        let acc = vmlal_n_u16(acc, g, 10064);
        let acc = vmlal_n_u16(acc, b, 1016);
        vshrn_n_u32::<14>(acc)
    }

    #[inline(always)]
    unsafe fn luma8(r: uint16x8_t, g: uint16x8_t, b: uint16x8_t) -> uint8x8_t {
        let lo = luma4(vget_low_u16(r), vget_low_u16(g), vget_low_u16(b));
        let hi = luma4(vget_high_u16(r), vget_high_u16(g), vget_high_u16(b));
        let y = vaddq_u16(vcombine_u16(lo, hi), vdupq_n_u16(16));
        vmovn_u16(vminq_u16(vmaxq_u16(y, vdupq_n_u16(16)), vdupq_n_u16(235)))
    }

    #[inline(always)]
    unsafe fn luma16(p: uint8x16x4_t) -> uint8x16_t {
        let lo = luma8(
            vmovl_u8(vget_low_u8(p.0)),
            vmovl_u8(vget_low_u8(p.1)),
            vmovl_u8(vget_low_u8(p.2)),
        );
        let hi = luma8(vmovl_high_u8(p.0), vmovl_high_u8(p.1), vmovl_high_u8(p.2));
        vcombine_u8(lo, hi)
    }

    /// `(sum of 2x2 block + 2) / 4` for 8 blocks of one channel; the sum is
    /// non-negative, so a rounding shift by 2 is the same division.
    #[inline(always)]
    unsafe fn average_2x2(top: uint8x16_t, bottom: uint8x16_t) -> int16x8_t {
        let sum = vaddq_u16(vpaddlq_u8(top), vpaddlq_u8(bottom));
        vreinterpretq_s16_u16(vrshrq_n_u16::<2>(sum))
    }

    /// `(cr*r + cg*g + cb*b + 8192) >> 14` (arithmetic) for 4 blocks.
    #[inline(always)]
    unsafe fn chroma4(
        r: int16x4_t,
        g: int16x4_t,
        b: int16x4_t,
        cr: i16,
        cg: i16,
        cb: i16,
    ) -> int16x4_t {
        let acc = vdupq_n_s32(8192);
        let acc = vmlal_n_s16(acc, r, cr);
        let acc = vmlal_n_s16(acc, g, cg);
        let acc = vmlal_n_s16(acc, b, cb);
        vmovn_s32(vshrq_n_s32::<14>(acc))
    }

    /// `clamp(128 + chroma4(..), 16, 240)` for 8 blocks.
    #[inline(always)]
    unsafe fn chroma8(
        r: int16x8_t,
        g: int16x8_t,
        b: int16x8_t,
        cr: i16,
        cg: i16,
        cb: i16,
    ) -> uint8x8_t {
        let lo = chroma4(
            vget_low_s16(r),
            vget_low_s16(g),
            vget_low_s16(b),
            cr,
            cg,
            cb,
        );
        let hi = chroma4(
            vget_high_s16(r),
            vget_high_s16(g),
            vget_high_s16(b),
            cr,
            cg,
            cb,
        );
        let c = vaddq_s16(vcombine_s16(lo, hi), vdupq_n_s16(128));
        vqmovun_s16(vminq_s16(vmaxq_s16(c, vdupq_n_s16(16)), vdupq_n_s16(240)))
    }

    /// Unclamped `(.. + 128) >> 8` R, G, B for 4 pixels.
    #[inline(always)]
    unsafe fn rgb4(c: int16x4_t, u: int16x4_t, v: int16x4_t) -> (int16x4_t, int16x4_t, int16x4_t) {
        let base = vmlal_n_s16(vdupq_n_s32(128), c, 298);
        let r = vmlal_n_s16(base, v, 459);
        let g = vmlal_n_s16(vmlal_n_s16(base, u, -55), v, -136);
        let b = vmlal_n_s16(base, u, 541);
        // |values| < 2^18 before the shift, so narrowing never saturates.
        (
            vqshrn_n_s32::<8>(r),
            vqshrn_n_s32::<8>(g),
            vqshrn_n_s32::<8>(b),
        )
    }

    /// R, G, B clamped to 0..=255 for 8 pixels.
    #[inline(always)]
    unsafe fn rgb8(c: int16x8_t, u: int16x8_t, v: int16x8_t) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
        let lo = rgb4(vget_low_s16(c), vget_low_s16(u), vget_low_s16(v));
        let hi = rgb4(vget_high_s16(c), vget_high_s16(u), vget_high_s16(v));
        (
            vqmovun_s16(vcombine_s16(lo.0, hi.0)),
            vqmovun_s16(vcombine_s16(lo.1, hi.1)),
            vqmovun_s16(vcombine_s16(lo.2, hi.2)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Literal copy of the original scalar code (pointer writes -> indexing). ----

    fn ref_yuv(r: i32, g: i32, b: i32) -> (u8, u8, u8) {
        let y = 16 + ((2991 * r + 10064 * g + 1016 * b + 8192) >> 14);
        let u = 128 + ((-1649 * r - 5547 * g + 7196 * b + 8192) >> 14);
        let v = 128 + ((7196 * r - 6536 * g - 660 * b + 8192) >> 14);
        (
            y.clamp(16, 235) as u8,
            u.clamp(16, 240) as u8,
            v.clamp(16, 240) as u8,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_rgba_to_yuv(
        rgba: &[u8],
        w: usize,
        h: usize,
        yp: &mut [u8],
        ys: usize,
        up: &mut [u8],
        us: usize,
        vp: &mut [u8],
        vs: usize,
    ) {
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                let mut sum = [0i32; 3];
                for dy in 0..2 {
                    for dx in 0..2 {
                        let i = ((y + dy) * w + x + dx) * 4;
                        let rgb = [rgba[i] as i32, rgba[i + 1] as i32, rgba[i + 2] as i32];
                        yp[(y + dy) * ys + x + dx] = ref_yuv(rgb[0], rgb[1], rgb[2]).0;
                        for c in 0..3 {
                            sum[c] += rgb[c];
                        }
                    }
                }
                let (_, u, v) = ref_yuv((sum[0] + 2) / 4, (sum[1] + 2) / 4, (sum[2] + 2) / 4);
                up[y / 2 * us + x / 2] = u;
                vp[y / 2 * vs + x / 2] = v;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ref_yuv_to_rgba(
        yp: &[u8],
        ys: usize,
        up: &[u8],
        us: usize,
        vp: &[u8],
        vs: usize,
        w: usize,
        h: usize,
        out: &mut [u8],
    ) {
        for y in 0..h {
            for x in 0..w {
                let c = yp[y * ys + x] as i32 - 16;
                let u = up[y / 2 * us + x / 2] as i32 - 128;
                let v = vp[y / 2 * vs + x / 2] as i32 - 128;
                let i = (y * w + x) * 4;
                out[i] = ((298 * c + 459 * v + 128) >> 8).clamp(0, 255) as u8;
                out[i + 1] = ((298 * c - 55 * u - 136 * v + 128) >> 8).clamp(0, 255) as u8;
                out[i + 2] = ((298 * c + 541 * u + 128) >> 8).clamp(0, 255) as u8;
                out[i + 3] = 255;
            }
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n).map(|_| (self.next() >> 24) as u8).collect()
        }
        fn pick(&mut self, set: &[u8]) -> u8 {
            set[(self.next() >> 33) as usize % set.len()]
        }
    }

    fn assert_same(what: &str, ctx: &str, expected: &[u8], actual: &[u8]) {
        assert_eq!(expected.len(), actual.len(), "{what} length ({ctx})");
        if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
            panic!(
                "{what} differs at byte {i} ({ctx}): expected {}, got {}",
                expected[i], actual[i]
            );
        }
    }

    /// Encodes with both implementations into sentinel-filled planes of
    /// minimal length plus `slack`, compares every byte (active and padding)
    /// and returns the fast planes.
    fn check_encode(
        rgba: &[u8],
        w: usize,
        h: usize,
        (ys, us, vs): (usize, usize, usize),
        slack: usize,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (cw, ch) = (w / 2, h / 2);
        let plane = |stride: usize, rows: usize, active: usize| {
            vec![0xA5u8; stride * (rows - 1) + active + slack]
        };
        let (mut ry, mut ru, mut rv) = (plane(ys, h, w), plane(us, ch, cw), plane(vs, ch, cw));
        let (mut fy, mut fu, mut fv) = (ry.clone(), ru.clone(), rv.clone());
        ref_rgba_to_yuv(rgba, w, h, &mut ry, ys, &mut ru, us, &mut rv, vs);
        rgba_to_yuv(rgba, w, h, &mut fy, ys, &mut fu, us, &mut fv, vs);
        let ctx = format!("{w}x{h} strides {ys}/{us}/{vs} slack {slack}");
        assert_same("Y", &ctx, &ry, &fy);
        assert_same("U", &ctx, &ru, &fu);
        assert_same("V", &ctx, &rv, &fv);
        (fy, fu, fv)
    }

    /// Decodes with both implementations into a sentinel-filled buffer of
    /// `w * h * 4 + slack` bytes and compares every byte.
    fn check_decode(
        (y, u, v): (&[u8], &[u8], &[u8]),
        (ys, us, vs): (usize, usize, usize),
        w: usize,
        h: usize,
        slack: usize,
    ) {
        let mut expected = vec![0x5Au8; w * h * 4 + slack];
        let mut actual = expected.clone();
        ref_yuv_to_rgba(y, ys, u, us, v, vs, w, h, &mut expected);
        yuv_to_rgba(y, ys, u, us, v, vs, w, h, &mut actual);
        let ctx = format!("{w}x{h} strides {ys}/{us}/{vs} slack {slack}");
        assert_same("RGBA", &ctx, &expected, &actual);
    }

    fn roundtrip(rgba: &[u8], w: usize, h: usize, strides: (usize, usize, usize), slack: usize) {
        let (y, u, v) = check_encode(rgba, w, h, strides, slack);
        check_decode((&y, &u, &v), strides, w, h, slack);
    }

    #[test]
    fn matches_reference_across_widths_and_strides() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for &w in &[2usize, 14, 16, 18, 30, 32, 34, 48, 1920] {
            for &h in &[2usize, 4, 6] {
                let cw = w / 2;
                for &(yp, up, vp, slack) in
                    &[(0, 0, 0, 0), (3, 5, 1, 0), (16, 9, 32, 7), (64, 32, 0, 1)]
                {
                    let strides = (w + yp, cw + up, cw + vp);
                    let rgba = rng.bytes(w * h * 4);
                    roundtrip(&rgba, w, h, strides, slack);

                    // Arbitrary plane bytes (out of limited range, garbage padding).
                    let y = rng.bytes(strides.0 * (h - 1) + w + slack);
                    let u = rng.bytes(strides.1 * (h / 2 - 1) + cw + slack);
                    let v = rng.bytes(strides.2 * (h / 2 - 1) + cw + slack);
                    check_decode((&y, &u, &v), strides, w, h, slack);
                }
            }
        }
    }

    #[test]
    fn matches_reference_full_hd() {
        let mut rng = Rng(0x0123_4567_89AB_CDEF);
        let (w, h) = (1920, 1080);
        let rgba = rng.bytes(w * h * 4);
        roundtrip(&rgba, w, h, (w, w / 2, w / 2), 0);
        roundtrip(&rgba, w, h, (2048, 1024, 1056), 3);
        let y = rng.bytes(w * h);
        let u = rng.bytes(w * h / 4);
        let v = rng.bytes(w * h / 4);
        check_decode((&y, &u, &v), (w, w / 2, w / 2), w, h, 0);
    }

    #[test]
    fn extreme_and_roundoff_patterns() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
        // Values chosen so 2x2 sums hit every residue mod 4 near both ends.
        let edge = [0u8, 1, 2, 3, 126, 127, 128, 129, 252, 253, 254, 255];
        for &w in &[2usize, 14, 16, 18, 48, 50] {
            let h = 8;
            type Pattern = Box<dyn Fn(usize, usize, usize) -> u8>;
            let patterns: Vec<Pattern> = vec![
                Box::new(|_, _, _| 0),
                Box::new(|_, _, _| 255),
                Box::new(|x, y, _| if (x + y) % 2 == 0 { 0 } else { 255 }),
                Box::new(|x, _, c| if (x + c) % 2 == 0 { 255 } else { 0 }),
                Box::new(|x, y, c| {
                    if x % 2 == 0 && y % 2 == 0 && c != 3 {
                        255
                    } else {
                        0
                    }
                }),
                Box::new(|x, y, c| [1u8, 2, 3, 0][(x % 2 + 2 * (y % 2) + c) % 4]),
                Box::new(|x, y, c| [255u8, 254, 253, 252][(x % 2 + 2 * (y % 2) + c) % 4]),
            ];
            for p in &patterns {
                let mut rgba = vec![0u8; w * h * 4];
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..4 {
                            rgba[(y * w + x) * 4 + c] = p(x, y, c);
                        }
                    }
                }
                roundtrip(&rgba, w, h, (w, w / 2, w / 2), 0);
                roundtrip(&rgba, w, h, (w + 6, w / 2 + 2, w / 2 + 4), 2);
            }
            for _ in 0..64 {
                let rgba: Vec<u8> = (0..w * h * 4).map(|_| rng.pick(&edge)).collect();
                roundtrip(&rgba, w, h, (w + 2, w / 2 + 1, w / 2 + 3), 1);
            }
        }
    }

    #[test]
    fn exhaustive_rgb_encode() {
        // Every (r, g, b) triple once, with random alpha; neighbouring blocks
        // differ by one code value, exercising average roundoff throughout.
        let mut rng = Rng(0x1357_9BDF_2468_ACE0);
        let (w, h) = (256, 256);
        let mut rgba = vec![0u8; w * h * 4];
        for b in 0..256 {
            for g in 0..h {
                for r in 0..w {
                    let i = (g * w + r) * 4;
                    rgba[i] = r as u8;
                    rgba[i + 1] = g as u8;
                    rgba[i + 2] = b as u8;
                    rgba[i + 3] = (rng.next() >> 40) as u8;
                }
            }
            check_encode(&rgba, w, h, (w, w / 2, w / 2), 0);
        }
    }

    #[test]
    fn exhaustive_yuv_decode() {
        // 512x512 frames: U = chroma column, V = chroma row; across 64 frames
        // every chroma sample sees all 256 luma bytes, so all (Y, U, V) bytes
        // are decoded, including values outside limited range.
        let (w, h) = (512, 512);
        let (cw, ch) = (w / 2, h / 2);
        let u: Vec<u8> = (0..cw * ch).map(|i| (i % cw) as u8).collect();
        let v: Vec<u8> = (0..cw * ch).map(|i| (i / cw) as u8).collect();
        let mut y = vec![0u8; w * h];
        for k in 0..64 {
            for row in 0..h {
                for x in 0..w {
                    y[row * w + x] = (4 * k + 2 * (row % 2) + x % 2) as u8;
                }
            }
            check_decode((&y, &u, &v), (w, cw, cw), w, h, 0);
        }
    }

    #[test]
    #[ignore = "requires SMOOTH_CAPTURE_RGBA pointing to captured 1920x1080 RGBA frames"]
    fn real_capture_frame() {
        let path = std::path::PathBuf::from(
            std::env::var_os("SMOOTH_CAPTURE_RGBA")
                .expect("SMOOTH_CAPTURE_RGBA must point to actual captured frames"),
        );
        let (w, h) = (1920, 1080);
        let mut frame = vec![0u8; w * h * 4];
        use std::io::Read;
        std::fs::File::open(&path)
            .and_then(|mut f| f.read_exact(&mut frame))
            .unwrap_or_else(|e| panic!("reading first frame of {}: {e}", path.display()));
        roundtrip(&frame, w, h, (w, w / 2, w / 2), 0);
        roundtrip(&frame, w, h, (1984, 1024, 992), 5);
    }

    #[test]
    #[should_panic(expected = "even")]
    fn rejects_odd_width() {
        let rgba = [0u8; 3 * 2 * 4];
        let (mut y, mut u, mut v) = ([0u8; 6], [0u8; 1], [0u8; 1]);
        rgba_to_yuv(&rgba, 3, 2, &mut y, 3, &mut u, 1, &mut v, 1);
    }

    #[test]
    #[should_panic(expected = "positive")]
    fn rejects_zero_height() {
        let mut out = [0u8; 16];
        yuv_to_rgba(&[0; 4], 2, &[0; 1], 1, &[0; 1], 1, 2, 0, &mut out);
    }

    #[test]
    #[should_panic(expected = "stride")]
    fn rejects_stride_below_width() {
        let rgba = vec![0u8; 32 * 2 * 4];
        let (mut y, mut u, mut v) = (vec![0u8; 256], vec![0u8; 64], vec![0u8; 64]);
        rgba_to_yuv(&rgba, 32, 2, &mut y, 30, &mut u, 16, &mut v, 16);
    }

    #[test]
    #[should_panic(expected = "U plane too small")]
    fn rejects_short_last_chroma_row() {
        let (w, h) = (32, 4);
        let y = vec![0u8; w * h];
        let u = vec![0u8; 40 + 16 - 1];
        let v = vec![0u8; 40 + 16];
        let mut out = vec![0u8; w * h * 4];
        yuv_to_rgba(&y, w, &u, 40, &v, 40, w, h, &mut out);
    }

    #[test]
    #[should_panic(expected = "RGBA")]
    fn rejects_short_rgba() {
        let rgba = vec![0u8; 16 * 2 * 4 - 1];
        let (mut y, mut u, mut v) = (vec![0u8; 32], vec![0u8; 8], vec![0u8; 8]);
        rgba_to_yuv(&rgba, 16, 2, &mut y, 16, &mut u, 8, &mut v, 8);
    }

    #[test]
    fn minimal_plane_lengths_are_accepted() {
        // Exact `stride * (rows - 1) + active` lengths; nothing past the last
        // active byte may be required.
        let (w, h, ys, us, vs) = (34usize, 4usize, 40usize, 20usize, 24usize);
        let rgba = Rng(7).bytes(w * h * 4);
        let mut y = vec![0u8; ys * (h - 1) + w];
        let mut u = vec![0u8; us * (h / 2 - 1) + w / 2];
        let mut v = vec![0u8; vs * (h / 2 - 1) + w / 2];
        rgba_to_yuv(&rgba, w, h, &mut y, ys, &mut u, us, &mut v, vs);
        let mut out = vec![0u8; w * h * 4];
        yuv_to_rgba(&y, ys, &u, us, &v, vs, w, h, &mut out);
    }
}
