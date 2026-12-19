use std::cmp::Ordering;
use std::fmt;
use std::ops::Div;

/// How many times smaller a weight is than its dense form, as the exact ratio of the dense bytes to the stored bytes
/// (Q4_0 over BF16: 64 to 18). Dividing an element count by it gives the dense-dtype elements the stored bytes take.
#[derive(Clone, Copy, Debug)]
pub struct PackFactor {
    dense: usize,
    packed: usize,
}

impl PackFactor {
    pub const ONE: Self = Self {
        dense: 1,
        packed: 1,
    };

    /// `dense` bytes stored in `packed` bytes; a store no smaller than its dense form counts as one.
    pub const fn new(dense: usize, packed: usize) -> Self {
        if packed == 0 || dense <= packed {
            Self::ONE
        } else {
            Self { dense, packed }
        }
    }

    /// The bytes `dense_bytes` of dense weights take stored this way.
    pub fn packed_bytes(self, dense_bytes: usize) -> usize {
        (dense_bytes as u128 * self.packed as u128 / self.dense as u128) as usize
    }

    pub fn as_f64(self) -> f64 {
        self.dense as f64 / self.packed as f64
    }
}

impl From<usize> for PackFactor {
    fn from(factor: usize) -> Self {
        Self::new(factor, 1)
    }
}

impl Div<PackFactor> for usize {
    type Output = usize;

    fn div(self, factor: PackFactor) -> usize {
        factor.packed_bytes(self)
    }
}

impl PartialEq for PackFactor {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for PackFactor {}

impl PartialOrd for PackFactor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PackFactor {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.dense as u128 * other.packed as u128)
            .cmp(&(other.dense as u128 * self.packed as u128))
    }
}

impl fmt::Display for PackFactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.3}", self.as_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::PackFactor;

    #[test]
    fn a_pack_factor_divides_exactly_and_orders_by_its_ratio() {
        let q4_0 = PackFactor::new(64, 18);
        let q8_0 = PackFactor::new(64, 34);
        assert_eq!(6400 / q4_0, 1800);
        assert_eq!(6400 / q8_0, 3400);
        assert!(q8_0 < q4_0 && PackFactor::ONE < q8_0);
        assert_eq!(PackFactor::new(4, 2), PackFactor::from(2));
        assert_eq!(PackFactor::new(2, 4), PackFactor::ONE);
    }
}
