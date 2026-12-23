//! Safetensors loading and dense or affine quantized linear layers.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use mlx_rs::{
    Array, Dtype,
    error::Exception,
    ops::{QuantizedMatmulOptions, addmm, quantized_matmul},
};

use crate::config::QuantizationConfig;

#[derive(Debug, thiserror::Error)]
pub enum WeightError {
    #[error("{path}: {message}")]
    Load { path: PathBuf, message: String },
    #[error("{prefix}: {message}")]
    Linear { prefix: String, message: String },
    #[error("MLX operation failed: {0}")]
    Operation(String),
}

#[derive(Debug)]
pub struct Weights(HashMap<String, Array>);

impl Weights {
    /// Load the checkpoint and sanitize the names and convolution layouts as mlx-audio does.
    pub fn load(directory: impl AsRef<Path>) -> Result<Self, WeightError> {
        let mut weights = Self::load_raw(directory)?;
        weights.0.retain(|name, _| !name.contains("position_ids"));
        for (name, weight) in &mut weights.0 {
            if (name.contains("conv") || name.contains("speaker_encoder.fc"))
                && name.contains("weight")
                && let [_, middle, last] = *weight.shape()
            {
                let already_mlx = match (middle, last) {
                    (1, last) => last > 64,
                    (middle, 1) => middle <= 64,
                    (middle, last) => middle < last,
                };
                if !already_mlx {
                    *weight = weight
                        .transpose_axes(&[0, 2, 1])
                        .map_err(|error| WeightError::Operation(format!("{name}: {error}")))?;
                }
            }
        }
        Ok(weights)
    }

    /// Load `model.safetensors` from a checkpoint directory without sanitizing.
    pub fn load_raw(directory: impl AsRef<Path>) -> Result<Self, WeightError> {
        let path = directory.as_ref().join("model.safetensors");
        Array::load_safetensors(&path)
            .map(Self)
            .map_err(|error| WeightError::Load {
                path,
                message: error.to_string(),
            })
    }

    /// Replace every tensor with `f`'s result and evaluate them, so the
    /// originals can be freed.
    pub(crate) fn transform(
        &mut self,
        f: impl Fn(&str, &Array) -> Result<Array, Exception>,
    ) -> Result<(), WeightError> {
        for (name, weight) in &mut self.0 {
            let operation = |error: Exception| WeightError::Operation(format!("{name}: {error}"));
            *weight = f(name, weight).map_err(operation)?;
            weight.eval().map_err(operation)?;
        }
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Array> {
        self.0.get(name)
    }
}

#[derive(Debug)]
struct Affine {
    scales: Array,
    biases: Array,
    group_size: i32,
    bits: i32,
}

#[derive(Debug)]
pub struct Linear {
    weight: Array,
    bias: Option<Array>,
    affine: Option<Affine>,
    in_features: i32,
    out_features: i32,
}

impl Linear {
    pub fn from_weights(
        weights: &Weights,
        prefix: &str,
        quantization: Option<&QuantizationConfig>,
    ) -> Result<Self, WeightError> {
        let invalid = |message: &str| WeightError::Linear {
            prefix: prefix.into(),
            message: message.into(),
        };
        let get = |suffix| weights.get(&format!("{prefix}.{suffix}")).cloned();
        let weight = get("weight").ok_or_else(|| invalid("missing .weight"))?;
        let [out_features, width] = *weight.shape() else {
            return Err(invalid(".weight must be a matrix"));
        };
        let bias = get("bias");
        if bias
            .as_ref()
            .is_some_and(|bias| bias.shape() != [out_features])
        {
            return Err(invalid(".bias must have one element per output feature"));
        }
        let scales = get("scales");
        let biases = get("biases");
        let (affine, in_features) = match (scales, biases) {
            (Some(scales), Some(biases)) => {
                let config = quantization
                    .ok_or_else(|| invalid(".scales present without quantization configuration"))?;
                let (group_size, bits) = config
                    .for_module(prefix)
                    .ok_or_else(|| invalid("quantization is disabled for this module"))?;
                let [rows, groups] = *scales.shape() else {
                    return Err(invalid(".scales must be a matrix"));
                };
                if !matches!(group_size, 32 | 64 | 128) || !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
                    return Err(invalid("invalid affine group size or bit width"));
                }
                let in_features = groups
                    .checked_mul(group_size)
                    .ok_or_else(|| invalid("quantized input width overflows"))?;
                if rows != out_features
                    || scales.shape() != biases.shape()
                    || weight.dtype() != Dtype::Uint32
                    || i64::from(width) * 32 != i64::from(in_features) * i64::from(bits)
                {
                    return Err(invalid(
                        "inconsistent affine weight, scale or bias shape or dtype",
                    ));
                }
                (
                    Some(Affine {
                        scales,
                        biases,
                        group_size,
                        bits,
                    }),
                    in_features,
                )
            }
            (Some(_), None) => return Err(invalid(".scales present without .biases")),
            (None, Some(_)) => return Err(invalid(".biases present without .scales")),
            (None, None) if weight.dtype() == Dtype::Uint32 => {
                return Err(invalid("packed .weight present without .scales or .biases"));
            }
            (None, None) => (None, width),
        };
        Ok(Self {
            weight,
            bias,
            affine,
            in_features,
            out_features,
        })
    }

    pub fn is_quantized(&self) -> bool {
        self.affine.is_some()
    }
    pub fn in_features(&self) -> i32 {
        self.in_features
    }
    pub fn out_features(&self) -> i32 {
        self.out_features
    }

    pub fn forward(&self, input: &Array) -> Result<Array, WeightError> {
        let output = match &self.affine {
            Some(affine) => quantized_matmul(
                input,
                &self.weight,
                &affine.scales,
                &affine.biases,
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(affine.group_size),
                    bits: Some(affine.bits),
                    ..Default::default()
                },
            )
            .map_err(|error| WeightError::Operation(error.to_string()))?,
            None => {
                return self
                    .weight
                    .transpose()
                    .and_then(|weight| match &self.bias {
                        Some(bias) => addmm(bias, input, weight, None, None),
                        None => input.matmul(weight),
                    })
                    .map_err(|error| WeightError::Operation(error.to_string()));
            }
        };
        match &self.bias {
            Some(bias) => output
                .add(bias)
                .map_err(|error| WeightError::Operation(error.to_string())),
            None => Ok(output),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::{
        ops::{DequantizeOptions, QuantizeOptions, dequantize, quantize},
        random,
    };

    #[test]
    fn safetensors_sanitizing_matches_reference() {
        let dir = tempfile::tempdir().unwrap();
        let shapes: [(&str, &[i32]); 5] = [
            ("position_ids", &[2]),
            ("conv1.weight", &[8, 4, 3]),
            ("conv2.weight", &[8, 3, 4]),
            ("conv3.weight", &[8, 1, 128]),
            ("linear.weight", &[8, 4]),
        ];
        let arrays = shapes
            .iter()
            .map(|(name, shape)| (*name, Array::zeros::<f32>(shape).unwrap()));
        Array::save_safetensors(arrays, None, dir.path().join("model.safetensors")).unwrap();
        let raw = Weights::load_raw(dir.path()).unwrap();
        for (name, shape) in shapes {
            assert_eq!(raw.get(name).unwrap().shape(), shape);
        }
        let clean = Weights::load(dir.path()).unwrap();
        assert!(clean.get("position_ids").is_none());
        assert_eq!(clean.get("conv1.weight").unwrap().shape(), [8, 3, 4]);
        for (name, shape) in &shapes[2..] {
            assert_eq!(clean.get(name).unwrap().shape(), *shape);
        }
    }

    fn random_array(seed: u64, shape: &[i32]) -> Array {
        random::uniform::<_, f32>(-0.25_f32, 0.25_f32, shape, &random::key(seed).unwrap()).unwrap()
    }

    fn check_forward(
        layer: &Linear,
        input: &Array,
        weight: &Array,
        bias: Option<&Array>,
        tolerance: f32,
    ) {
        let mut expected = if layer.is_quantized() {
            mlx_rs::with_stream(&mlx_rs::Stream::cpu(), || input.matmul(weight.transpose()?))
                .unwrap()
        } else {
            input.matmul(weight.transpose().unwrap()).unwrap()
        };
        if let Some(bias) = bias {
            expected = expected.add(bias).unwrap();
        }
        let actual = layer.forward(input).unwrap();
        let max_error = actual
            .subtract(expected)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item_cast::<f32>();
        assert!(
            max_error <= tolerance,
            "{:?}: {max_error} exceeds {tolerance}",
            layer
                .affine
                .as_ref()
                .map(|affine| (affine.group_size, affine.bits))
        );
        assert_eq!((layer.in_features(), layer.out_features()), (128, 64));
    }

    #[test]
    fn dense_linears_with_and_without_bias_and_bf16() {
        let input = random_array(1, &[2, 128]);
        let weight = random_array(2, &[64, 128]);
        let bias = random_array(3, &[64]);
        let mut weights = Weights(HashMap::from([("layer.weight".into(), weight.clone())]));
        let layer = Linear::from_weights(&weights, "layer", None).unwrap();
        assert!(!layer.is_quantized());
        check_forward(&layer, &input, &weight, None, 1e-6);
        weights.0.insert("layer.bias".into(), bias.clone());
        let layer = Linear::from_weights(&weights, "layer", None).unwrap();
        check_forward(&layer, &input, &weight, Some(&bias), 1e-6);

        let bf16_weight = weight.as_dtype(Dtype::Bfloat16).unwrap();
        weights.0.insert("layer.weight".into(), bf16_weight.clone());
        let layer = Linear::from_weights(&weights, "layer", None).unwrap();
        check_forward(&layer, &input, &bf16_weight, Some(&bias), 1e-2);
    }

    #[test]
    fn affine_linears_and_overrides() {
        let input = random_array(1, &[2, 128]);
        let weight = random_array(2, &[64, 128]);
        let bias = random_array(3, &[64]);
        let config = serde_json::from_str(
            r#"{
            "group_size": 64, "bits": 8,
            "override": {"group_size": 32, "bits": 4}
        }"#,
        )
        .unwrap();
        for (prefix, group_size, bits) in [("layer", 64, 8), ("override", 32, 4)] {
            let group_size = Some(group_size);
            let bits = Some(bits);
            let (packed, scales, biases) = quantize(
                &weight,
                QuantizeOptions {
                    group_size,
                    bits,
                    ..Default::default()
                },
            )
            .unwrap();
            let biases = biases.unwrap();
            let independent = dequantize(
                &packed,
                &scales,
                &biases,
                DequantizeOptions {
                    group_size,
                    bits,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut weights = Weights(HashMap::from([
                (format!("{prefix}.weight"), packed),
                (format!("{prefix}.scales"), scales),
                (format!("{prefix}.biases"), biases),
            ]));
            let layer = Linear::from_weights(&weights, prefix, Some(&config)).unwrap();
            assert!(layer.is_quantized());
            check_forward(&layer, &input, &independent, None, 1e-4);
            weights.0.insert(format!("{prefix}.bias"), bias.clone());
            let layer = Linear::from_weights(&weights, prefix, Some(&config)).unwrap();
            check_forward(&layer, &input, &independent, Some(&bias), 1e-4);
        }
    }

    #[test]
    fn linear_errors_name_the_prefix() {
        let mut weights = Weights(HashMap::new());
        let error = |weights: &Weights, expected: &str| {
            let message = Linear::from_weights(weights, "broken", None)
                .unwrap_err()
                .to_string();
            assert!(
                message.contains("broken") && message.contains(expected),
                "{message}"
            );
        };
        error(&weights, ".weight");
        weights.0.insert(
            "broken.weight".into(),
            Array::zeros::<u32>(&[64, 32]).unwrap(),
        );
        weights.0.insert(
            "broken.scales".into(),
            Array::zeros::<f32>(&[64, 2]).unwrap(),
        );
        error(&weights, ".biases");
        weights.0.insert(
            "broken.biases".into(),
            Array::zeros::<f32>(&[64, 2]).unwrap(),
        );
        error(&weights, "without quantization configuration");
    }
}
