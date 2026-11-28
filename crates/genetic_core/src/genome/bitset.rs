#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitSeries {
    pub words: Vec<u64>,
    pub len: usize,
}

impl BitSeries {
    pub fn zeros(len: usize) -> Self {
        let num_words = (len + 63) / 64;
        Self {
            words: vec![0u64; num_words],
            len,
        }
    }

    #[inline]
    pub fn set(&mut self, idx: usize) {
        debug_assert!(idx < self.len);
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub fn get(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        ((self.words[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    pub fn bit_and(&self, other: &Self) -> Self {
        debug_assert_eq!(self.len, other.len);
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| a & b)
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    pub fn bit_or(&self, other: &Self) -> Self {
        debug_assert_eq!(self.len, other.len);
        let words = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(&a, &b)| a | b)
            .collect();
        Self {
            words,
            len: self.len,
        }
    }

    pub fn bit_not(&self) -> Self {
        let mut words: Vec<u64> = self.words.iter().map(|&w| !w).collect();
        let rem = self.len & 63;
        if rem != 0 && !words.is_empty() {
            let mask = (1u64 << rem) - 1;
            if let Some(last) = words.last_mut() {
                *last &= mask;
            }
        }
        Self {
            words,
            len: self.len,
        }
    }

    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_ops() {
        let mut a = BitSeries::zeros(70);
        let mut b = BitSeries::zeros(70);
        a.set(0);
        a.set(65);
        b.set(65);
        b.set(69);
        assert_eq!(a.bit_and(&b).count_ones(), 1);
        assert!(a.bit_and(&b).get(65));
        assert_eq!(a.bit_or(&b).count_ones(), 3);
        let na = a.bit_not();
        assert_eq!(na.count_ones(), 68);
        assert!(!na.get(0));
        assert!(na.get(69));
    }
}
