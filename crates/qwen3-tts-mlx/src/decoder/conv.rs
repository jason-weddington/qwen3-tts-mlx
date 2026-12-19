use super::{Linear, Result, check_shape, linear, required, tensor, time_slice};
use crate::{config::DecoderConfig, weights::Weights};
use mlx_rs::{
    Array, fast, nn,
    ops::{concatenate, conv_transpose1d, conv1d, zeros_dtype},
};

pub(super) fn kernel(w: &Weights, name: &str, shape: [i32; 3], transpose: bool) -> Result<Array> {
    let mut value = required(w, name)?;
    if value.shape() != shape {
        value = value.transpose_axes(if transpose { &[1, 2, 0] } else { &[0, 2, 1] })?;
    }
    check_shape(name, &value, &shape)?;
    Ok(value)
}

pub(super) struct Causal {
    weight: Array,
    bias: Array,
    padding: i32,
    dilation: i32,
    groups: i32,
}

impl Causal {
    pub(super) fn load(
        w: &Weights,
        name: &str,
        size: i32,
        input: i32,
        output: i32,
        dilation: i32,
        groups: i32,
    ) -> Result<Self> {
        Ok(Self {
            weight: kernel(
                w,
                &format!("{name}.weight"),
                [output, size, input / groups],
                false,
            )?,
            bias: tensor(w, &format!("{name}.bias"), &[output])?,
            padding: (size - 1) * dilation,
            dilation,
            groups,
        })
    }

    pub(super) fn step(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        let padded;
        let input = if self.padding == 0 {
            x
        } else {
            let left = match state {
                Some(left) => left.clone(),
                None => zeros_dtype(&[1, self.padding, x.shape()[2]], x.dtype())?,
            };
            padded = concatenate(&[&left, x], 1)?;
            *state = Some(time_slice(&padded, x.shape()[1], padded.shape()[1]));
            &padded
        };
        Ok(conv1d(input, &self.weight, None, None, self.dilation, self.groups)?.add(&self.bias)?)
    }
}

struct Transposed {
    weight: Array,
    bias: Array,
    stride: i32,
    overlap: i32,
}

impl Transposed {
    fn load(
        w: &Weights,
        name: &str,
        size: i32,
        stride: i32,
        input: i32,
        output: i32,
    ) -> Result<Self> {
        Ok(Self {
            weight: kernel(w, &format!("{name}.weight"), [output, size, input], true)?,
            bias: tensor(w, &format!("{name}.bias"), &[output])?,
            stride,
            overlap: size - stride,
        })
    }

    fn step(&self, x: &Array, state: &mut Option<Array>) -> Result<Array> {
        let y = conv_transpose1d(x, &self.weight, self.stride, None, None, None, None)?
            .add(&self.bias)?;
        if self.overlap == 0 {
            return Ok(y);
        }
        let end = y.shape()[1] - self.overlap;
        let tail = time_slice(&y, end, y.shape()[1]).subtract(&self.bias)?;
        let output = if let Some(previous) = state.as_ref() {
            let head = time_slice(&y, 0, self.overlap).add(previous)?;
            let body = time_slice(&y, self.overlap, end);
            concatenate(&[head, body], 1)?
        } else {
            time_slice(&y, 0, end)
        };
        *state = Some(tail);
        Ok(output)
    }
}

struct Snake {
    alpha: Array,
    beta: Array,
}

impl Snake {
    fn load(w: &Weights, name: &str, dim: i32) -> Result<Self> {
        Ok(Self {
            alpha: tensor(w, &format!("{name}.alpha"), &[dim])?.exp()?,
            beta: Array::from_f32(1.0).divide(
                tensor(w, &format!("{name}.beta"), &[dim])?
                    .exp()?
                    .add(Array::from_f32(1e-9))?,
            )?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        Ok(x.add(
            x.multiply(&self.alpha)?
                .sin()?
                .square()?
                .multiply(&self.beta)?,
        )?)
    }
}

struct ConvNext {
    depthwise: Causal,
    norm_weight: Array,
    norm_bias: Array,
    expand: Linear,
    contract: Linear,
    gamma: Array,
}

impl ConvNext {
    fn load(w: &Weights, name: &str, dim: i32) -> Result<Self> {
        Ok(Self {
            depthwise: Causal::load(w, &format!("{name}.dwconv.conv"), 7, dim, dim, 1, dim)?,
            norm_weight: tensor(w, &format!("{name}.norm.weight"), &[dim])?,
            norm_bias: tensor(w, &format!("{name}.norm.bias"), &[dim])?,
            expand: linear(w, &format!("{name}.pwconv1"), dim, 4 * dim, true)?,
            contract: linear(w, &format!("{name}.pwconv2"), 4 * dim, dim, true)?,
            gamma: tensor(w, &format!("{name}.gamma"), &[dim])?,
        })
    }

    fn step(&self, residual: &Array, state: &mut Option<Array>) -> Result<Array> {
        let x = self.depthwise.step(residual, state)?;
        let x = fast::layer_norm(x, Some(&self.norm_weight), Some(&self.norm_bias), 1e-6)?;
        let x = nn::gelu(self.expand.forward(&x)?)?;
        Ok(residual.add(self.contract.forward(&x)?.multiply(&self.gamma)?)?)
    }
}

struct Residual {
    act1: Snake,
    conv1: Causal,
    act2: Snake,
    conv2: Causal,
}

impl Residual {
    fn load(w: &Weights, name: &str, dim: i32, dilation: i32) -> Result<Self> {
        Ok(Self {
            act1: Snake::load(w, &format!("{name}.act1"), dim)?,
            conv1: Causal::load(w, &format!("{name}.conv1.conv"), 7, dim, dim, dilation, 1)?,
            act2: Snake::load(w, &format!("{name}.act2"), dim)?,
            conv2: Causal::load(w, &format!("{name}.conv2.conv"), 1, dim, dim, 1, 1)?,
        })
    }

    fn step(&self, residual: &Array, state: &mut Option<Array>) -> Result<Array> {
        let x = self.conv1.step(&self.act1.forward(residual)?, state)?;
        let x = self.conv2.step(&self.act2.forward(&x)?, &mut None)?;
        Ok(residual.add(x)?)
    }
}

struct Block {
    snake: Snake,
    upsample: Transposed,
    residuals: [Residual; 3],
}

pub(super) struct Waveform {
    latent_upsampling: Vec<(Transposed, ConvNext)>,
    initial: Causal,
    blocks: Vec<Block>,
    final_snake: Snake,
    final_conv: Causal,
}

impl Waveform {
    pub(super) fn load(w: &Weights, c: &DecoderConfig) -> Result<Self> {
        let mut latent_upsampling = Vec::new();
        for (i, &rate) in c.upsampling_ratios.iter().enumerate() {
            let name = format!("decoder.upsample.{i}");
            latent_upsampling.push((
                Transposed::load(
                    w,
                    &format!("{name}.0.conv"),
                    rate,
                    rate,
                    c.latent_dim,
                    c.latent_dim,
                )?,
                ConvNext::load(w, &format!("{name}.1"), c.latent_dim)?,
            ));
        }
        let initial = Causal::load(
            w,
            "decoder.decoder.0.conv",
            7,
            c.latent_dim,
            c.decoder_dim,
            1,
            1,
        )?;
        let mut blocks = Vec::new();
        let mut dim = c.decoder_dim;
        for (index, &rate) in c.upsample_rates.iter().enumerate() {
            let i = index + 1;
            let name = format!("decoder.decoder.{i}.block");
            let next = dim / 2;
            blocks.push(Block {
                snake: Snake::load(w, &format!("{name}.0"), dim)?,
                upsample: Transposed::load(
                    w,
                    &format!("{name}.1.conv"),
                    2 * rate,
                    rate,
                    dim,
                    next,
                )?,
                residuals: [
                    Residual::load(w, &format!("{name}.2"), next, 1)?,
                    Residual::load(w, &format!("{name}.3"), next, 3)?,
                    Residual::load(w, &format!("{name}.4"), next, 9)?,
                ],
            });
            dim = next;
        }
        let end = blocks.len() + 1;
        Ok(Self {
            latent_upsampling,
            initial,
            blocks,
            final_snake: Snake::load(w, &format!("decoder.decoder.{end}"), dim)?,
            final_conv: Causal::load(
                w,
                &format!("decoder.decoder.{}.conv", end + 1),
                7,
                dim,
                1,
                1,
                1,
            )?,
        })
    }

    pub(super) fn cache_slots(&self) -> usize {
        self.latent_upsampling.len() + 2 + self.blocks.len() * 4
    }

    pub(super) fn step(&self, mut x: Array, state: &mut [Option<Array>]) -> Result<Array> {
        let (latent_state, state) = state.split_at_mut(self.latent_upsampling.len());
        for ((upsample, next), cache) in self.latent_upsampling.iter().zip(latent_state) {
            x = next.step(&upsample.step(&x, &mut None)?, cache)?;
        }
        let (initial, rest) = state.split_first_mut().expect("initial convolution cache");
        x = self.initial.step(&x, initial)?;
        let (final_cache, blocks) = rest.split_last_mut().expect("final convolution cache");
        for (block, caches) in self.blocks.iter().zip(blocks.as_chunks_mut::<4>().0) {
            x = block
                .upsample
                .step(&block.snake.forward(&x)?, &mut caches[0])?;
            for (unit, cache) in block.residuals.iter().zip(&mut caches[1..]) {
                x = unit.step(&x, cache)?;
            }
        }
        self.final_conv
            .step(&self.final_snake.forward(&x)?, final_cache)
    }
}
