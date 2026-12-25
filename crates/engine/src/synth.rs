//! Random weights in the file's encoding, with a CPU reconstruction, for tests and `bench-kernels`.
use crate::cuda::{DevBuf, Weight};
use anyhow::Result;

pub const GROUP: usize = 64;

pub struct Rng(pub u64);

impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    pub fn signed(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    pub fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.signed()).collect()
    }

    fn bf16(&mut self, size: f32) -> u16 {
        ((self.signed() * size).to_bits() >> 16) as u16
    }
}

pub fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Full,
    Linear2,
    Linear4,
    Linear8,
    Embed4,
    Embed8,
}

impl Precision {
    pub const ALL: [Precision; 6] =
        [Self::Full, Self::Linear2, Self::Linear4, Self::Linear8, Self::Embed4, Self::Embed8];
    pub const LINEAR: [(u32, Precision); 4] =
        [(2, Self::Linear2), (4, Self::Linear4), (8, Self::Linear8), (16, Self::Full)];

    /// Code width of each stage.
    fn widths(self) -> &'static [usize] {
        match self {
            Self::Full => &[],
            Self::Linear2 => &[2],
            Self::Linear4 => &[2, 2],
            Self::Linear8 => &[2, 2, 4],
            Self::Embed4 => &[4],
            Self::Embed8 => &[4, 4],
        }
    }
}

pub struct Synth {
    pub weight: Weight,
    pub codes: Vec<Vec<u8>>,
    pub scales: Vec<Vec<u16>>,
    pub full: Vec<u16>,
    pub bias: Option<Vec<u16>>,
    buffers: Vec<DevBuf>,
}

impl Synth {
    pub fn new(rows: usize, cols: usize, p: Precision, bias: bool, rng: &mut Rng) -> Result<Self> {
        assert!(cols.is_multiple_of(GROUP));
        let mut s = Self {
            weight: Weight { rows: rows as i32, cols: cols as i32, group: GROUP as i32, ..Weight::default() },
            codes: Vec::new(),
            scales: Vec::new(),
            full: Vec::new(),
            bias: None,
            buffers: Vec::new(),
        };
        s.weight.embed = matches!(p, Precision::Embed4 | Precision::Embed8) as i32;
        if p == Precision::Full {
            s.full = (0..rows * cols).map(|_| rng.bf16(0.05)).collect();
            s.weight.full = s.keep(&s.full.clone())?;
        }
        for (k, &bits) in p.widths().iter().enumerate() {
            let codes: Vec<u8> = (0..rows * cols * bits / 8).map(|_| rng.bits() as u8).collect();
            // Each stage's scale is a quarter of the one before, roughly as in a real file.
            let size = 0.05 / (1 << (2 * k)) as f32;
            let scales: Vec<u16> = (0..rows * cols / GROUP).map(|_| rng.bf16(size)).collect();
            s.weight.codes[k] = s.keep(&codes)?;
            s.weight.scales[k] = s.keep(&scales)?;
            s.codes.push(codes);
            s.scales.push(scales);
        }
        if bias {
            let b: Vec<u16> = (0..rows).map(|_| rng.bf16(1.0)).collect();
            s.weight.bias = s.keep(&b)?;
            s.bias = Some(b);
        }
        Ok(s)
    }

    fn keep<T: Copy>(&mut self, data: &[T]) -> Result<u64> {
        let b = DevBuf::from_slice(data)?;
        let at = b.ptr();
        self.buffers.push(b);
        Ok(at)
    }

    /// The bytes one product has to read.
    pub fn bytes(&self) -> usize {
        self.codes.iter().map(Vec::len).sum::<usize>() + 2 * (self.full.len() + self.scales.iter().map(Vec::len).sum::<usize>())
    }

    /// The matrix as docs/FORMAT.md section 5 defines it.
    pub fn dense(&self) -> Vec<f32> {
        let (rows, cols) = (self.weight.rows as usize, self.weight.cols as usize);
        if !self.full.is_empty() {
            return self.full.iter().map(|&v| bf16_to_f32(v)).collect();
        }
        let mut w = vec![0.0f32; rows * cols];
        for (codes, scales) in self.codes.iter().zip(&self.scales) {
            let bits = codes.len() * 8 / (rows * cols);
            let levels = 1u32 << bits;
            for (i, v) in w.iter_mut().enumerate() {
                let code = (codes[i * bits / 8] >> (i * bits % 8)) as u32 & (levels - 1);
                let (row, col) = (i / cols, i % cols);
                let scale = bf16_to_f32(scales[row * (cols / GROUP) + col / GROUP]);
                *v += (code as f32 - (levels - 1) as f32 / 2.0) * scale;
            }
        }
        w
    }
}
