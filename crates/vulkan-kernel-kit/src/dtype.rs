//! Shared activation-dtype convention and test helpers for Vulkan kernel families.
//!
//! Shaders parameterized over activation dtype use specialization constant [`ACT_DTYPE_CONSTANT`]
//! with [`ActivationDType::spec_value`]: `0` for `f32`, `1` for `bf16`, `2` for `f16`.

/// Standard specialization constant id for activation-dtype shader variants.
pub const ACT_DTYPE_CONSTANT: u32 = 0;

/// Activation element format along a kernel family's dtype axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActivationDType {
    F32,
    Bf16,
    F16,
}

impl ActivationDType {
    pub const ALL: [Self; 3] = [Self::F32, Self::Bf16, Self::F16];
    pub const HALF: [Self; 2] = [Self::Bf16, Self::F16];

    /// Specialization constant value under [`ACT_DTYPE_CONSTANT`].
    pub const fn spec_value(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::Bf16 => 1,
            Self::F16 => 2,
        }
    }

    /// Bytes per element.
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        }
    }

    /// Rounds `value` to its 16-bit IEEE-754 representation (round-to-nearest-even) for `Bf16` or `F16`.
    pub fn round_to_bits_u16(self, value: f32) -> Option<u16> {
        match self {
            Self::F32 => None,
            Self::Bf16 => Some(f32_to_bf16_bits(value)),
            Self::F16 => Some(f32_to_f16_bits(value)),
        }
    }
}

impl std::fmt::Display for ActivationDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Rounds an `f32` to `bf16` bits using IEEE-754 round-to-nearest-even (preserving NaN quietness).
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Rounds an `f32` to IEEE-754 binary16 (`f16`) bits using round-to-nearest-even.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u32;
        let shifted = mant >> 13;
        let rem = mant & 0x1fff;
        let round_up = rem > 0x1000 || (rem == 0x1000 && (shifted & 1) == 1);
        let packed = (half_exp << 10) + shifted + u32::from(round_up);
        return sign | (packed as u16);
    }
    // subnormal or underflow to zero
    let full_mant = mant | 0x0080_0000;
    let shift = (-14 - unbiased) as u32;
    if shift > 24 {
        return sign;
    }
    let total_shift = shift + 13;
    let shifted = if total_shift >= 32 {
        0
    } else {
        full_mant >> total_shift
    };
    let mask = if total_shift >= 32 {
        u32::MAX
    } else {
        (1u32 << total_shift) - 1
    };
    let half = if total_shift == 0 || total_shift > 32 {
        0
    } else {
        1u32 << (total_shift - 1)
    };
    let rem = full_mant & mask;
    let round_up = rem > half || (rem == half && (shifted & 1) == 1);
    sign | ((shifted + u32::from(round_up)) as u16)
}

/// Runs `run` across every `(name, build)` pair, collecting failures and builds whose error exceeds `tolerance` so a
/// single test reports every differing build of a family rather than stopping at the first.
pub fn every_build<B>(
    builds: impl IntoIterator<Item = (String, B)>,
    tolerance: f64,
    mut run: impl FnMut(&B) -> crate::Result<f64>,
) -> (usize, Vec<String>) {
    let mut ran = 0;
    let mut differing = Vec::new();
    for (name, build) in builds {
        ran += 1;
        match run(&build) {
            Ok(error) if error <= tolerance => {}
            Ok(error) => differing.push(format!("{name}: error {error:.3e} past {tolerance:.1e}")),
            Err(err) => differing.push(format!("{name}: {err}")),
        }
    }
    (ran, differing)
}

/// Runs `run` across the Cartesian product of `dtypes` and `builds`, tagging each failure with its dtype.
pub fn every_build_for_dtypes<B>(
    dtypes: &[ActivationDType],
    builds: impl IntoIterator<Item = (String, B)>,
    tolerance: f64,
    mut run: impl FnMut(ActivationDType, &B) -> crate::Result<f64>,
) -> (usize, Vec<String>) {
    let builds: Vec<(String, B)> = builds.into_iter().collect();
    let mut ran = 0;
    let mut differing = Vec::new();
    for &dtype in dtypes {
        for (name, build) in &builds {
            ran += 1;
            match run(dtype, build) {
                Ok(error) if error <= tolerance => {}
                Ok(error) => differing.push(format!(
                    "{name} [{dtype}]: error {error:.3e} past {tolerance:.1e}"
                )),
                Err(err) => differing.push(format!("{name} [{dtype}]: {err}")),
            }
        }
    }
    (ran, differing)
}

/// Verifies bitwise that every narrow `bf16` or `f16` output in `narrow_bits` matches the corresponding `f32` value
/// in `wide` rounded to `dtype` (round-to-nearest-even).
pub fn check_narrow_equals_rounded_wide(
    wide: &[f32],
    narrow_bits: &[u16],
    dtype: ActivationDType,
) -> std::result::Result<(), String> {
    if wide.len() != narrow_bits.len() {
        return Err(format!(
            "length mismatch: wide has {} elements, narrow ({dtype}) has {}",
            wide.len(),
            narrow_bits.len()
        ));
    }
    for (i, (&w, &got)) in wide.iter().zip(narrow_bits).enumerate() {
        let Some(want) = dtype.round_to_bits_u16(w) else {
            return Err(format!("expected a 16-bit dtype, got {dtype}"));
        };
        let both_nan = match dtype {
            ActivationDType::Bf16 => (want & 0x7fff) > 0x7f80 && (got & 0x7fff) > 0x7f80,
            ActivationDType::F16 => (want & 0x7fff) > 0x7c00 && (got & 0x7fff) > 0x7c00,
            ActivationDType::F32 => false,
        };
        if got != want && !both_nan {
            return Err(format!(
                "{dtype} mismatch at element {i}: wide={w} expected bits 0x{want:04x}, got 0x{got:04x}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_and_f16_round_to_nearest_even() {
        // bf16: 1.0 = 0x3f80_0000; tie midway to next (0x3f80_8000) rounds to even (0x3f80)
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        // odd lsb tie (0x3f81_8000) rounds up to even (0x3f82)
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_bits(f32::NEG_INFINITY), 0xff80);

        // f16: 1.0 = 0x3c00, -2.0 = 0xc000, smallest normal 2^-14 = 0x0400, subnormal 2^-24 = 0x0001
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(2f32.powi(-14)), 0x0400);
        assert_eq!(f32_to_f16_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_bits(2f32.powi(-25)), 0x0000);
        // f16 tie midway between 1.0 (even) and 1.0 + 2^-10 (odd) rounds to 1.0
        assert_eq!(f32_to_f16_bits(1.0 + 2f32.powi(-11)), 0x3c00);
        // tie midway between 1.0 + 2^-10 (odd) and 1.0 + 2^-9 (even) rounds up to even
        assert_eq!(
            f32_to_f16_bits(1.0 + 2f32.powi(-10) + 2f32.powi(-11)),
            0x3c02
        );
        // overflow to inf
        assert_eq!(f32_to_f16_bits(70_000.0), 0x7c00);
    }

    #[test]
    fn narrow_check_and_every_build_for_dtypes_report_all_failures() {
        let wide = [1.0f32, -0.5, 3.25, f32::NAN];
        let bf16: Vec<u16> = wide.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        assert!(check_narrow_equals_rounded_wide(&wide, &bf16, ActivationDType::Bf16).is_ok());

        let mut broken = bf16.clone();
        broken[2] ^= 1;
        let err = check_narrow_equals_rounded_wide(&wide, &broken, ActivationDType::Bf16)
            .expect_err("must catch 1-bit diff");
        assert!(err.contains("element 2"), "{err}");

        let (ran, differing) = every_build_for_dtypes(
            &ActivationDType::ALL,
            [("ok".to_string(), 0.0f64), ("bad".to_string(), 1e-2)],
            1e-4,
            |dtype, &err| {
                Ok(if dtype == ActivationDType::F32 {
                    0.0
                } else {
                    err
                })
            },
        );
        assert_eq!(ran, 6);
        assert_eq!(differing.len(), 2, "{differing:?}");
        assert!(differing[0].contains("bad [bf16]"));
        assert!(differing[1].contains("bad [f16]"));
    }
}
