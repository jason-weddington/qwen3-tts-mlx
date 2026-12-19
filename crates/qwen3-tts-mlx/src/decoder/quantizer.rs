use super::{Result, tensor};
use crate::{config::DecoderConfig, weights::Weights};
use mlx_rs::{
    Array,
    ops::{conv1d, indexing::IndexOp},
};

struct Codebooks {
    embeddings: Vec<Array>,
    projection: Array,
}

impl Codebooks {
    fn load(w: &Weights, c: &DecoderConfig, name: &str, count: usize) -> Result<Self> {
        let prefix = format!("decoder.quantizer.{name}");
        let dim = c.codebook_dim / 2;
        let mut embeddings = Vec::with_capacity(count);
        for index in 0..count {
            let name = format!("{prefix}.vq.layers.{index}._codebook");
            let usage = tensor(w, &format!("{name}.cluster_usage"), &[c.codebook_size])?;
            let sum = tensor(w, &format!("{name}.embedding_sum"), &[c.codebook_size, dim])?;
            let embedding = sum
                .divide(mlx_rs::ops::maximum(&usage, Array::from_f32(1e-5))?.reshape(&[-1, 1])?)?;
            embeddings.push(embedding);
        }
        let projection = super::conv::kernel(
            w,
            &format!("{prefix}.output_proj.weight"),
            [c.codebook_dim, 1, dim],
            false,
        )?;
        mlx_rs::transforms::eval(&embeddings)?;
        Ok(Self {
            embeddings,
            projection,
        })
    }

    fn decode(&self, codes: &Array, start: i32) -> Result<Array> {
        // The reference accumulates embeddings into float32 zeros.
        let mut sum = Array::from_f32(0.0);
        for (i, book) in self.embeddings.iter().enumerate() {
            let ids = codes.index((.., start + i32::try_from(i).expect("at most 16 codebooks")));
            sum = sum.add(book.take_axis(ids, 0)?.as_type::<f32>()?)?;
        }
        Ok(conv1d(
            sum.reshape(&[1, codes.shape()[0], -1])?,
            &self.projection,
            None,
            None,
            None,
            None,
        )?)
    }
}

pub(super) struct Quantizer {
    semantic: Codebooks,
    acoustic: Codebooks,
    split: i32,
}

impl Quantizer {
    pub(super) fn load(w: &Weights, c: &DecoderConfig) -> Result<Self> {
        Ok(Self {
            semantic: Codebooks::load(w, c, "rvq_first", c.num_semantic_quantizers)?,
            acoustic: Codebooks::load(
                w,
                c,
                "rvq_rest",
                c.num_quantizers - c.num_semantic_quantizers,
            )?,
            split: i32::try_from(c.num_semantic_quantizers).expect("at most 16 codebooks"),
        })
    }

    pub(super) fn decode(&self, codes: &Array) -> Result<Array> {
        Ok(self
            .semantic
            .decode(codes, 0)?
            .add(self.acoustic.decode(codes, self.split)?)?)
    }
}
