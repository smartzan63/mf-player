//! HDR input of the Vulkan frame path: the host reference (f64)
//! of how Media3's GL path tone-maps an HDR10 (PQ) or HLG stream to SDR, and
//! the affine rows the Vulkan decoder-input pass applies first.
//!
//! Source: Media3 1.11.1 `fragment_shader_transformation_external_yuv_es3.glsl` with the uniforms
//! `DefaultShaderProgram.createWithExternalSampler` sets for HDR input. Constants are copied,
//! including the float literals of its matrices.
//!
//! The sample is what `EXT_YUV_target` gives the GL shader: (Y', Cb', Cr')
//! codes / (2^n - 1), no range expansion. The Vulkan pass gets the same values
//! with `RGB_IDENTITY` sampling as (Cr', Y', Cb'), see [`rows`].
//!
//! Pure arithmetic; the shader is `YCBCR_HDR_SHADER` in `framebridge/src/shaders.rs`.

use crate::decoder_color::Rows;

/// HDR transfer of the stream (Media3 `C.COLOR_TRANSFER_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    /// SMPTE ST 2084 (HDR10), `C.COLOR_TRANSFER_ST2084` = 6.
    Pq,
    /// ARIB STD-B67, `C.COLOR_TRANSFER_HLG` = 7.
    Hlg,
}

impl Transfer {
    /// From a Media3 `C.COLOR_TRANSFER_*` value; None for any other transfer.
    pub fn from_media3(transfer: i32) -> Option<Self> {
        match transfer {
            6 => Some(Transfer::Pq),
            7 => Some(Transfer::Hlg),
            _ => None,
        }
    }

    /// Name in the log line.
    pub fn name(self) -> &'static str {
        match self {
            Transfer::Pq => "PQ",
            Transfer::Hlg => "HLG",
        }
    }

    /// The tone map's name in the log line.
    pub fn tone_map(self) -> &'static str {
        match self {
            Transfer::Pq => "Media3 1.11.1 PQ Hermite curve (G channel, 1000 to 500 nits)",
            Transfer::Hlg => "Media3 1.11.1 HLG OOTF (gamma 1.0736 on Y)",
        }
    }

    /// The shader's transfer selector (push constant `pad.x`).
    pub fn shader_index(self) -> f32 {
        match self {
            Transfer::Pq => 0.0,
            Transfer::Hlg => 1.0,
        }
    }
}

/// Media3's `BT2020_LIMITED_RANGE_YUV_TO_RGB_COLOR_TRANSFORM_MATRIX`, column-major
/// as uploaded (columns multiply Y', Cb', Cr').
pub const BT2020_LIMITED: [f32; 9] = [
    1.1689, 1.1689, 1.1689, 0.0, -0.1881, 2.1502, 1.6853, -0.653, 0.0,
];
/// Media3's `BT2020_FULL_RANGE_YUV_TO_RGB_COLOR_TRANSFORM_MATRIX`.
pub const BT2020_FULL: [f32; 9] = [1.0, 1.0, 1.0, 0.0, -0.1646, 1.8814, 1.4746, -0.5714, 0.0];
/// `yuvOffset` of `yuvToRgb`; Media3 subtracts it for both ranges.
const YUV_OFFSET: [f64; 3] = [0.0625, 0.5, 0.5];

/// `RGB_BT2020_TO_XYZ`, column-major as the GLSL `mat3` constructor.
const RGB_BT2020_TO_XYZ: [f64; 9] = [
    0.63695805, 0.26270021, 0.00000000, 0.14461690, 0.67799807, 0.02807269, 0.16888098, 0.05930172,
    1.06098506,
];
/// `XYZ_TO_RGB_BT709`, column-major.
const XYZ_TO_RGB_BT709: [f64; 9] = [
    3.24096994,
    -0.96924364,
    0.05563008,
    -1.53738318,
    1.87596750,
    -0.20397696,
    -0.49861076,
    0.04155506,
    1.05697151,
];

fn matrix(full_range: bool) -> [f64; 9] {
    (if full_range {
        BT2020_FULL
    } else {
        BT2020_LIMITED
    })
    .map(f64::from)
}

fn mul(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r] * v[0] + m[3 + r] * v[1] + m[6 + r] * v[2])
}

/// The pass's rows: electrical BT.2020 R'G'B' (before the clamp) from the raw
/// sample (Cr', Y', Cb'), that is Media3's `uYuvToRgbColorTransform * (yuv -
/// yuvOffset)` with the offset folded into the constant column.
pub fn rows(full_range: bool) -> Rows {
    let m = matrix(full_range);
    let mut out = [[0f32; 4]; 3];
    for (c, row) in out.iter_mut().enumerate() {
        let (ky, kb, kr) = (m[c], m[3 + c], m[6 + c]);
        let offset = -(ky * YUV_OFFSET[0] + kb * YUV_OFFSET[1] + kr * YUV_OFFSET[2]);
        *row = [kr as f32, ky as f32, kb as f32, offset as f32];
    }
    out
}

/// `yuvToRgb`: (Y', Cb', Cr') samples to electrical BT.2020 R'G'B', clamped to [0, 1].
pub fn electrical(full_range: bool, yuv: [f64; 3]) -> [f64; 3] {
    let d = [0, 1, 2].map(|i| yuv[i] - YUV_OFFSET[i]);
    mul(&matrix(full_range), d).map(|v| v.clamp(0.0, 1.0))
}

/// `pqEotf`: PQ signal to linear light, 1.0 = 10000 nits.
pub fn pq_eotf(e: f64) -> f64 {
    let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
    let (c1, c2, c3) = (
        3424.0 / 4096.0,
        2413.0 / 4096.0 * 32.0,
        2392.0 / 4096.0 * 32.0,
    );
    let t = e.clamp(0.0, 1.0).powf(1.0 / m2);
    ((t - c1).max(0.0) / (c2 - c3 * t)).powf(1.0 / m1)
}

/// `hlgEotfSingleChannel`: HLG signal to linear (Media3's inverse OETF, 1.0 at signal 1.0).
pub fn hlg_eotf(e: f64) -> f64 {
    let (a, b, c) = (0.17883277, 0.28466892, 0.55991073);
    if e <= 0.5 {
        e * e / 3.0
    } else {
        (b + ((e - c) / a).exp()) / 12.0
    }
}

/// The PQ tone curve on nits (`applyPqBt2020ToBt709Ootf`, the `nits` part):
/// clamp to 1000, linear up to 375, two Hermite segments to 500.
pub fn pq_curve(nits: f64) -> f64 {
    let (max_in, max_out) = (1000.0, 500.0);
    let nits = nits.clamp(0.0, max_in);
    let x1 = max_out * 0.75;
    let y1 = x1;
    let x2 = x1 + (max_in - x1) / 2.0;
    let y2 = y1 + (max_out - y1) * 0.75;
    let (h12, h23) = (x2 - x1, max_in - x2);
    let m1 = (y2 - y1) / h12;
    let m3 = (max_out - y2) / h23;
    let m2 = (m1 + m3) / 2.0;
    if nits < x1 {
        nits * (y1 / x1)
    } else if nits < x2 {
        let t = (nits - x1) / h12;
        (y1 * (1.0 + 2.0 * t) + h12 * m1 * t) * (1.0 - t) * (1.0 - t)
            + (y2 * (3.0 - 2.0 * t) + h12 * m2 * (t - 1.0)) * t * t
    } else {
        let t = (nits - x2) / h23;
        (y2 * (1.0 + 2.0 * t) + h23 * m2 * t) * (1.0 - t) * (1.0 - t)
            + (max_out * (3.0 - 2.0 * t) + h23 * m3 * (t - 1.0)) * t * t
    }
}

/// `applyPqBt2020ToBt709Ootf`: linear BT.2020 (1.0 = 10000 nits) to linear BT.709
/// (1.0 = 500 nits), not clamped. G = 0 gives 0 / 0 in Media3; here it is black.
/// Note: assumes the GL clamp also makes it 0.
pub fn pq_ootf(rgb: [f64; 3]) -> [f64; 3] {
    let scaled = rgb.map(|v| v * 10000.0);
    let nits = pq_curve(scaled[1]);
    let ratio = if scaled[1] > 0.0 {
        nits / scaled[1]
    } else {
        0.0
    };
    let normalised = scaled.map(|v| v * ratio / 500.0);
    mul(&XYZ_TO_RGB_BT709, mul(&RGB_BT2020_TO_XYZ, normalised))
}

/// `applyHlgBt2020ToBt709Ootf`: XYZ scaled by Y^(gamma - 1), back to BT.709, clamped.
pub fn hlg_ootf(rgb: [f64; 3]) -> [f64; 3] {
    let gamma = 1.0735674018211279;
    let xyz = mul(&RGB_BT2020_TO_XYZ, rgb);
    let k = xyz[1].powf(gamma - 1.0);
    mul(&XYZ_TO_RGB_BT709, xyz.map(|v| v * k)).map(|v| v.clamp(0.0, 1.0))
}

/// `gamma22OetfSingleChannel`.
pub fn gamma22(v: f64) -> f64 {
    v.powf(1.0 / 2.2)
}

/// The whole chain: (Y', Cb', Cr') samples (codes / (2^n - 1)) of a `transfer`
/// stream to the gamma-2.2 BT.709 R'G'B' in [0, 1] the GL path stores.
pub fn tone_map(transfer: Transfer, full_range: bool, yuv: [f64; 3]) -> [f64; 3] {
    let e = electrical(full_range, yuv);
    let linear = match transfer {
        Transfer::Pq => pq_ootf(e.map(pq_eotf)),
        Transfer::Hlg => hlg_ootf(e.map(hlg_eotf)),
    };
    linear.map(|v| gamma22(v.clamp(0.0, 1.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(got: f64, want: f64, tolerance: f64, what: &str) {
        assert!(
            (got - want).abs() <= tolerance,
            "{what}: got {got}, want {want}"
        );
    }

    /// PQ signal for `nits` (the ST 2084 inverse EOTF, independent of `pq_eotf`).
    fn pq_signal(nits: f64) -> f64 {
        let (m1, m2) = (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0);
        let (c1, c2, c3) = (
            3424.0 / 4096.0,
            2413.0 / 4096.0 * 32.0,
            2392.0 / 4096.0 * 32.0,
        );
        let t = (nits / 10000.0f64).powf(m1);
        ((c1 + c2 * t) / (1.0 + c3 * t)).powf(m2)
    }

    #[test]
    fn pq_eotf_at_the_reference_levels() {
        // Published ST 2084 signal values: 100 nits 0.5081, 203 nits 0.5807, 1000 nits 0.7518.
        close(pq_signal(100.0), 0.508078, 1e-6, "signal 100");
        close(pq_signal(203.0), 0.580689, 1e-6, "signal 203");
        close(pq_signal(1000.0), 0.751827, 1e-6, "signal 1000");
        close(pq_signal(10000.0), 1.0, 1e-12, "signal 10000");
        close(pq_eotf(0.0), 0.0, 0.0, "eotf 0");
        for nits in [100.0, 203.0, 1000.0, 10000.0] {
            close(
                pq_eotf(pq_signal(nits)) * 10000.0,
                nits,
                1e-8 * nits,
                "eotf round trip",
            );
        }
    }

    #[test]
    fn pq_curve_hand_checked() {
        // Linear to 375 nits (slope 1), x2 = 687.5, y2 = 468.75, tangents 0.3, 0.2, 0.1.
        close(pq_curve(0.0), 0.0, 1e-12, "0");
        close(pq_curve(100.0), 100.0, 1e-12, "100");
        close(pq_curve(203.0), 203.0, 1e-12, "203");
        close(pq_curve(375.0), 375.0, 1e-12, "x1");
        // t = 0.4: (675 + 37.5) * 0.36 + (1031.25 - 37.5) * 0.16
        close(pq_curve(500.0), 415.5, 1e-9, "500");
        close(pq_curve(687.5), 468.75, 1e-9, "x2");
        // t = 0.36: (806.25 + 22.5) * 0.4096 + (1140 - 20) * 0.1296
        close(pq_curve(800.0), 484.608, 1e-9, "800");
        close(pq_curve(1000.0), 500.0, 1e-9, "1000");
        close(pq_curve(10000.0), 500.0, 1e-9, "10000 clamps to 1000");
    }

    #[test]
    fn pq_grey_through_the_whole_chain() {
        // Grey stays grey: D65 in both, XYZ_TO_RGB_BT709 * RGB_BT2020_TO_XYZ rows sum to 1 within 4e-5.
        for (nits, want) in [
            (0.0, 0.0),
            (100.0, 0.2f64.powf(1.0 / 2.2)),
            (203.0, 0.406f64.powf(1.0 / 2.2)),
            (1000.0, 1.0),
            (10000.0, 1.0),
        ] {
            let linear = pq_ootf([pq_eotf(pq_signal(nits)); 3]);
            for c in linear {
                close(
                    gamma22(c.clamp(0.0, 1.0)),
                    want,
                    5e-5,
                    &format!("PQ {nits} nits"),
                );
            }
        }
        // 0.2^(1/2.2) = 0.481157 (122.69 / 255), 0.406^(1/2.2) = 0.663831
        close(0.2f64.powf(1.0 / 2.2), 0.481157, 1e-6, "100 nits out");
        close(0.406f64.powf(1.0 / 2.2), 0.663831, 1e-6, "203 nits out");
    }

    #[test]
    fn hlg_hand_checked() {
        close(hlg_eotf(0.0), 0.0, 0.0, "0");
        close(hlg_eotf(0.5), 1.0 / 12.0, 1e-15, "0.5");
        // (b + e^((1 - c) / a)) / 12 = (0.28467 + 11.71533) / 12
        close(hlg_eotf(1.0), 1.0, 1e-7, "1.0");
        // Grey 0.5: Y = 1/12, Y^1.0735674 = 0.0694107, ^(1/2.2) = 0.297424
        for (signal, want) in [(0.0, 0.0), (0.5, 0.297424), (1.0, 1.0)] {
            for c in hlg_ootf([hlg_eotf(signal); 3]) {
                close(gamma22(c), want, 5e-5, &format!("HLG {signal}"));
            }
        }
    }

    #[test]
    fn rows_reproduce_media3_yuv_to_rgb() {
        for full in [false, true] {
            let r = rows(full);
            for y in (0..1024).step_by(37) {
                for cb in (0..1024).step_by(61) {
                    for cr in (0..1024).step_by(67) {
                        let s = [cr, y, cb].map(|v| f64::from(v) / 1023.0);
                        let got = [0, 1, 2].map(|c| {
                            let row = r[c].map(f64::from);
                            (row[0] * s[0] + row[1] * s[1] + row[2] * s[2] + row[3]).clamp(0.0, 1.0)
                        });
                        let want = electrical(full, [s[1], s[2], s[0]]);
                        for c in 0..3 {
                            // f32 rows: far below one 10-bit step.
                            close(
                                got[c],
                                want[c],
                                1e-6,
                                &format!("full={full} {y} {cb} {cr} c{c}"),
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn limited_range_white_and_black_codes() {
        // Y 940 / 64, Cb Cr 512: Media3's 1.1689 = 1024 / 876 and offsets 0.0625 / 0.5 with codes / 1023
        // leave black's G at 7.1e-5 - 0.153 * 6e-4 < 0 (clamped to 0, so PQ black is the 0 / 0 case
        // below) and R, B near 1e-3; white's 1.1689 * 0.856366 = 1.001 clamps to 1, as in the GL shader.
        let black = electrical(false, [64.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0]);
        let white = electrical(false, [940.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0]);
        let g = 1.1689 * (64.0 / 1023.0 - 0.0625) - (0.1881 + 0.653) * (512.0 / 1023.0 - 0.5);
        assert!(g < 0.0 && black[1] == 0.0, "{g} {black:?}");
        assert!(black.iter().all(|&v| (0.0..2e-3).contains(&v)), "{black:?}");
        assert_eq!(white, [1.0; 3]);
        assert_eq!(
            tone_map(
                Transfer::Pq,
                false,
                [64.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0]
            ),
            [0.0; 3]
        );
    }

    #[test]
    fn green_zero_is_black_not_nan() {
        // Saturated BT.2020 red with G clipped to 0 (0.2697 + 0.0205 - 0.3118 < 0): Media3 divides 0 by 0 here.
        let yuv = [300.0 / 1023.0, 400.0 / 1023.0, 1000.0 / 1023.0];
        let out = tone_map(Transfer::Pq, false, yuv);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        assert_eq!(electrical(false, yuv)[1], 0.0);
        assert_eq!(out, [0.0; 3]);
    }

    #[test]
    fn transfers_from_media3_constants() {
        assert_eq!(Transfer::from_media3(6), Some(Transfer::Pq));
        assert_eq!(Transfer::from_media3(7), Some(Transfer::Hlg));
        for other in [-1, 1, 2, 3, 10] {
            assert_eq!(Transfer::from_media3(other), None);
        }
    }
}
