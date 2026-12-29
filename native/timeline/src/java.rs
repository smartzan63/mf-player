//! Java numeric semantics the port depends on.
//!
//! Plain `+ - * /` on `f64` and `i64` already match Java `double` and `long`
//! (IEEE 754 round-to-nearest, truncating integer division). What differs is
//! rounding, `Math.max`, `Double.compare` and `String.format("%.3f")`.

use std::cmp::Ordering;

/// `Math.round(double)` (Java 7+): `floor(x + 1/2)` computed without the
/// rounding error of the addition, NaN gives 0, out of range saturates.
///
/// Rust's `f64::round` rounds ties away from zero, so the two differ on
/// negative ties: `Math.round(-2.5)` is -2, `(-2.5f64).round()` is -3. On
/// non-negative input they agree. `x - floor(x)` is exact for `x >= 0`; for
/// negative `x` it can round, but only when the exact difference is above 1/2,
/// where rounding to 1/2 still gives the same answer.
pub fn round(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    let floor = x.floor();
    let rounded = if x - floor >= 0.5 { floor + 1.0 } else { floor };
    rounded as i64 // saturating, like Java
}

/// `Math.round(float)`: the same rule in `float`, returning a Java `int`.
pub fn round_f32(x: f32) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let floor = x.floor();
    let rounded = if x - floor >= 0.5 { floor + 1.0 } else { floor };
    rounded as i32
}

/// `Math.max(double, double)`: NaN if either argument is NaN.
pub fn max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() {
            b
        } else {
            a
        }
    } else if a >= b {
        a
    } else {
        b
    }
}

/// `Double.compare`: numeric order, then -0.0 below 0.0 and every NaN equal
/// and above everything (the order of a `TreeSet<Double>`).
pub fn compare(a: f64, b: f64) -> Ordering {
    if a < b {
        return Ordering::Less;
    }
    if a > b {
        return Ordering::Greater;
    }
    let bits = |x: f64| {
        if x.is_nan() {
            0x7ff8_0000_0000_0000i64
        } else {
            x.to_bits() as i64
        }
    };
    bits(a).cmp(&bits(b))
}

/// `String.format(Locale.US, "%.3f", x)`.
///
/// Java's `Formatter` rounds the shortest round-trip decimal digits of `x`
/// (the digits of `Double.toString`) half up, not the exact binary value:
/// `%.1f` of 0.15 is "0.2" in Java and "0.1" in C and Rust. Rust's `{}` prints
/// the same shortest digits, so this rounds those half up.
///
/// Limitation: older Android runtimes (e.g. Android 10's
/// `sun.misc.FormattedFloatingDecimal`) select digits differently for some
/// doubles, so the text can differ there. Reported example (not verified
/// here): `%.3f` of 1e23 is "99999999999999990000000.000" on such runtimes,
/// "100000000000000000000000.000" here. Only status texts (and their
/// deduplication) use this.
pub fn format3(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    let shortest = format!("{}", x.abs());
    let (int, frac) = shortest.split_once('.').unwrap_or((&shortest, ""));
    let mut digits: Vec<u8> = int
        .bytes()
        .chain(frac.bytes().chain(std::iter::repeat(b'0')).take(3))
        .collect();
    if frac.as_bytes().get(3).is_some_and(|&d| d >= b'5') {
        let mut i = digits.len();
        loop {
            if i == 0 {
                digits.insert(0, b'1');
                break;
            }
            i -= 1;
            if digits[i] == b'9' {
                digits[i] = b'0';
            } else {
                digits[i] += 1;
                break;
            }
        }
    }
    let (int, frac) = digits.split_at(digits.len() - 3);
    let sign = if x.is_sign_negative() { "-" } else { "" };
    format!(
        "{sign}{}.{}",
        String::from_utf8_lossy(int),
        String::from_utf8_lossy(frac)
    )
}
