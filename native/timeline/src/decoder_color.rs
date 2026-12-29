//! Decoder colour of the Vulkan frame path: the affine map the
//! decoder-input pass applies after the sampler Y'CbCr conversion, so that a
//! decoder buffer becomes the same RGBA8 as Media3's GL input stage makes of
//! it (path A).
//!
//! Path A samples the buffer as an external OES texture; the GL driver does
//! the Y'CbCr conversion. The Adreno GL driver normalises an n-bit code by
//! 2^n - 1 and then applies the 8-bit narrow-range constants (16/255, 219/255,
//! 128/255, 224/255) before the model matrix. For 8-bit codes that is the
//! exact narrow-range conversion; for 10-bit codes it is not: every value is
//! scaled by k = 1020/1023 and shifted slightly (see [`gain`]). Vulkan's
//! conversion uses the exact n-bit formula, so the pass corrects it.
//!
//! A readback of a 10-bit frame against a host decode confirms this: the
//! model above leaves only the mediump rounding difference, the exact formula
//! leaves errors up to 3 LSB. Vulkan's output matches the exact formula.
//!
//! Pure arithmetic; the Vulkan pass lives in `framebridge/src/vulkan/ycbcr.rs`.

/// Y'CbCr model of the stream (the driver's suggested model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Bt601,
    Bt709,
    Bt2020,
}

impl Model {
    /// (Kr, Kb).
    fn weights(self) -> (f64, f64) {
        match self {
            Model::Bt601 => (0.299, 0.114),
            Model::Bt709 => (0.2126, 0.0722),
            Model::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// What the sampler returns to the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampled {
    /// R'G'B' after the driver's model conversion with its exact n-bit range
    /// expansion (the app's choice).
    Driver,
    /// (Cr, Y, Cb) codes / (2^n - 1), no range expansion (`RGB_IDENTITY`; probe
    /// alternative in case a driver clamps its conversion output).
    Raw,
}

/// Rows of the pass: output channel c = dot(rows[c][0..3], sample.rgb) + rows[c][3].
pub type Rows = [[f32; 4]; 3];

/// The rows exactly an identity: the pass then stores what the sampler returned.
pub const IDENTITY: Rows = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// k = 255 * 2^(n-8) / (2^n - 1): how path A scales the exact n-bit
/// narrow-range Y' and Cb/Cr (1 for 8-bit, 1020/1023 for 10-bit).
pub fn gain(luma_bits: u8) -> f64 {
    let n = i32::from(luma_bits);
    255.0 * 2f64.powi(n - 8) / (2f64.powi(n) - 1.0)
}

/// Model matrix row by row on (Y', Cb', Cr').
fn matrix(model: Model) -> [[f64; 3]; 3] {
    let (kr, kb) = model.weights();
    let kg = 1.0 - kr - kb;
    [
        [1.0, 0.0, 2.0 * (1.0 - kr)],
        [
            1.0,
            -2.0 * kb * (1.0 - kb) / kg,
            -2.0 * kr * (1.0 - kr) / kg,
        ],
        [1.0, 2.0 * (1.0 - kb), 0.0],
    ]
}

/// The pass's rows for a stream of `luma_bits` (8 or 10) in `model`, narrow
/// range when `narrow`, sampled as `sampled`.
///
/// 8-bit with [`Sampled::Driver`] is [`IDENTITY`] for any model and range
/// (path A and Vulkan agree there). 10-bit needs narrow range: what path A
/// does with full-range 10-bit was not measured.
pub fn rows(model: Model, narrow: bool, luma_bits: u8, sampled: Sampled) -> Result<Rows, String> {
    if luma_bits != 8 && luma_bits != 10 {
        return Err(format!("decoder colour: {luma_bits}-bit input unsupported"));
    }
    if sampled == Sampled::Driver && luma_bits == 8 {
        return Ok(IDENTITY);
    }
    if !narrow {
        return Err(format!(
            "decoder colour: full-range {luma_bits}-bit input unsupported"
        ));
    }
    let m = matrix(model);
    let mut out = [[0f32; 4]; 3];
    match sampled {
        Sampled::Driver => {
            // Y'a = k Y' + 16 (k - 1) / 219, C'a = k C' + 128 (k - 1) / 224, so
            // RGBa = k RGB + M (dy, dc, dc).
            let k = gain(luma_bits);
            let (dy, dc) = (16.0 * (k - 1.0) / 219.0, 128.0 * (k - 1.0) / 224.0);
            for (c, row) in m.iter().enumerate() {
                out[c][c] = k as f32;
                out[c][3] = (row[0] * dy + (row[1] + row[2]) * dc) as f32;
            }
        }
        Sampled::Raw => {
            // Y' = (255 g - 16) / 219, Cb' = (255 b - 128) / 224, Cr' = (255 r - 128) / 224.
            let (sy, sc) = (255.0 / 219.0, 255.0 / 224.0);
            let (oy, oc) = (-16.0 / 219.0, -128.0 / 224.0);
            for (c, row) in m.iter().enumerate() {
                out[c] = [
                    (row[2] * sc) as f32,
                    (row[0] * sy) as f32,
                    (row[1] * sc) as f32,
                    (row[0] * oy + (row[1] + row[2]) * oc) as f32,
                ];
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODELS: [Model; 3] = [Model::Bt601, Model::Bt709, Model::Bt2020];

    /// Path A's conversion (the Adreno GL driver): code / (2^n - 1),
    /// 8-bit narrow-range constants, model matrix.
    fn path_a(model: Model, bits: u8, y: u32, cb: u32, cr: u32) -> [f64; 3] {
        let max = f64::from((1u32 << bits) - 1);
        let yy = (f64::from(y) / max * 255.0 - 16.0) / 219.0;
        let b = (f64::from(cb) / max * 255.0 - 128.0) / 224.0;
        let r = (f64::from(cr) / max * 255.0 - 128.0) / 224.0;
        apply_matrix(model, yy, b, r)
    }

    /// Vulkan's conversion: exact n-bit narrow-range expansion, model matrix.
    fn driver(model: Model, bits: u8, y: u32, cb: u32, cr: u32) -> [f64; 3] {
        let s = f64::from(1u32 << (bits - 8));
        let yy = (f64::from(y) - 16.0 * s) / (219.0 * s);
        let b = (f64::from(cb) - 128.0 * s) / (224.0 * s);
        let r = (f64::from(cr) - 128.0 * s) / (224.0 * s);
        apply_matrix(model, yy, b, r)
    }

    fn apply_matrix(model: Model, y: f64, cb: f64, cr: f64) -> [f64; 3] {
        let m = matrix(model);
        [0, 1, 2].map(|c| m[c][0] * y + m[c][1] * cb + m[c][2] * cr)
    }

    fn apply(rows: &Rows, s: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|c| {
            let r = rows[c];
            f64::from(r[0]) * s[0]
                + f64::from(r[1]) * s[1]
                + f64::from(r[2]) * s[2]
                + f64::from(r[3])
        })
    }

    /// Codes over the whole 10-bit range, footroom and headroom included.
    fn codes() -> impl Iterator<Item = (u32, u32, u32)> {
        (0..1024).step_by(31).flat_map(|y| {
            (0..1024)
                .step_by(67)
                .flat_map(move |b| (0..1024).step_by(71).map(move |r| (y, b, r)))
        })
    }

    #[test]
    fn gain_is_one_for_8_bit_and_1020_over_1023_for_10_bit() {
        assert_eq!(gain(8), 1.0);
        assert!((gain(10) - 1020.0 / 1023.0).abs() < 1e-15);
    }

    #[test]
    fn eight_bit_driver_rows_are_exactly_identity() {
        for model in MODELS {
            for narrow in [true, false] {
                assert_eq!(rows(model, narrow, 8, Sampled::Driver).unwrap(), IDENTITY);
            }
        }
    }

    #[test]
    fn ten_bit_driver_rows_turn_vulkan_output_into_path_a() {
        for model in MODELS {
            let rows = rows(model, true, 10, Sampled::Driver).unwrap();
            for (y, b, r) in codes() {
                let got = apply(&rows, driver(model, 10, y, b, r));
                let want = path_a(model, 10, y, b, r);
                for c in 0..3 {
                    // f32 rows: far below 1/255 over the whole range.
                    assert!(
                        (got[c] - want[c]).abs() < 2e-6,
                        "{model:?} {y} {b} {r} c{c}: {} vs {}",
                        got[c],
                        want[c]
                    );
                }
            }
        }
    }

    #[test]
    fn ten_bit_correction_matters_without_it() {
        // White (Y 940, Cb Cr 512): Vulkan gives R 1.0, path A 0.9942 (1.5 LSB lower), since 512 / 1023
        // is below 128 / 255; the correction is not a no-op.
        let v = driver(Model::Bt709, 10, 940, 512, 512)[0];
        let a = path_a(Model::Bt709, 10, 940, 512, 512)[0];
        assert!((v - 1.0).abs() < 1e-12 && (v - a) * 255.0 > 1.4, "{v} {a}");
    }

    #[test]
    fn raw_rows_turn_raw_codes_into_path_a() {
        for bits in [8u8, 10] {
            let max = f64::from((1u32 << bits) - 1);
            for model in MODELS {
                let rows = rows(model, true, bits, Sampled::Raw).unwrap();
                for (y, b, r) in
                    codes().map(|(y, b, r)| (y >> (10 - bits), b >> (10 - bits), r >> (10 - bits)))
                {
                    // The raw sample is (Cr, Y, Cb).
                    let got = apply(
                        &rows,
                        [f64::from(r) / max, f64::from(y) / max, f64::from(b) / max],
                    );
                    let want = path_a(model, bits, y, b, r);
                    for c in 0..3 {
                        assert!(
                            (got[c] - want[c]).abs() < 2e-6,
                            "{bits} {model:?} {y} {b} {r} c{c}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn eight_bit_path_a_is_the_exact_conversion() {
        for (y, b, r) in codes().map(|(y, b, r)| (y >> 2, b >> 2, r >> 2)) {
            let (a, d) = (
                path_a(Model::Bt709, 8, y, b, r),
                driver(Model::Bt709, 8, y, b, r),
            );
            assert!((0..3).all(|c| (a[c] - d[c]).abs() < 1e-12));
        }
    }

    #[test]
    fn unsupported_inputs_are_refused() {
        assert!(rows(Model::Bt709, true, 12, Sampled::Driver).is_err());
        assert!(rows(Model::Bt709, false, 10, Sampled::Driver).is_err());
        assert!(rows(Model::Bt709, false, 8, Sampled::Raw).is_err());
    }
}
