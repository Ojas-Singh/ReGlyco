//! The packer's weights: a safetensors file read into plain vectors, and the
//! three layer kinds the network is made of.

use std::collections::HashMap;

#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
    #[error("the packer weights are not a safetensors file: {0}")]
    Format(String),
    #[error("the packer weights lack the tensor `{0}`")]
    Missing(String),
    #[error("the tensor `{name}` has shape {found:?}, expected {expected:?}")]
    Shape {
        name: String,
        found: Vec<usize>,
        expected: Vec<usize>,
    },
}

/// Tensors by name: 32-bit floats, or 64-bit integers for the tables.
#[derive(Debug, Default)]
pub struct Tensors {
    floats: HashMap<String, (Vec<usize>, Vec<f32>)>,
    integers: HashMap<String, (Vec<usize>, Vec<i64>)>,
}

#[derive(serde::Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl Tensors {
    /// Parse a safetensors file (8-byte header length, JSON header, raw little-endian data).
    pub fn parse(bytes: &[u8]) -> Result<Self, WeightsError> {
        let bad = |message: &str| WeightsError::Format(message.into());
        let length = bytes
            .get(..8)
            .ok_or_else(|| bad("shorter than its header length"))?;
        let length = u64::from_le_bytes(length.try_into().expect("eight bytes")) as usize;
        let header = bytes
            .get(8..8 + length)
            .ok_or_else(|| bad("shorter than its header"))?;
        let entries: HashMap<String, serde_json::Value> = serde_json::from_slice(header)
            .map_err(|error| WeightsError::Format(error.to_string()))?;
        let data = &bytes[8 + length..];
        let mut tensors = Tensors::default();
        for (name, value) in entries {
            if name == "__metadata__" {
                continue;
            }
            let entry: Entry = serde_json::from_value(value)
                .map_err(|error| WeightsError::Format(error.to_string()))?;
            let raw = data
                .get(entry.data_offsets[0]..entry.data_offsets[1])
                .ok_or_else(|| bad("a tensor reaches past the end of the file"))?;
            match entry.dtype.as_str() {
                "F32" => {
                    let values = raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    tensors.floats.insert(name, (entry.shape, values));
                }
                "I64" => {
                    let values = raw
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect();
                    tensors.integers.insert(name, (entry.shape, values));
                }
                other => return Err(WeightsError::Format(format!("unsupported dtype {other}"))),
            }
        }
        Ok(tensors)
    }

    pub fn floats(&self, name: &str, shape: &[usize]) -> Result<&[f32], WeightsError> {
        let (found, values) = self
            .floats
            .get(name)
            .ok_or_else(|| WeightsError::Missing(name.into()))?;
        if found != shape {
            return Err(WeightsError::Shape {
                name: name.into(),
                found: found.clone(),
                expected: shape.to_vec(),
            });
        }
        Ok(values)
    }

    /// A float tensor with whatever shape it has.
    pub fn any_floats(&self, name: &str) -> Result<(&[usize], &[f32]), WeightsError> {
        self.floats
            .get(name)
            .map(|(shape, values)| (shape.as_slice(), values.as_slice()))
            .ok_or_else(|| WeightsError::Missing(name.into()))
    }

    pub fn integers(&self, name: &str) -> Result<(&[usize], &[i64]), WeightsError> {
        self.integers
            .get(name)
            .map(|(shape, values)| (shape.as_slice(), values.as_slice()))
            .ok_or_else(|| WeightsError::Missing(name.into()))
    }
}

/// `y = W x + b`, the weights stored row by row (`[outputs][inputs]`).
#[derive(Debug, Clone)]
pub struct Linear {
    pub inputs: usize,
    pub outputs: usize,
    weight: Vec<f32>,
    /// The same weights column by column (`[inputs][outputs]`), for sparse inputs.
    columns: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl Linear {
    pub fn load(
        tensors: &Tensors,
        name: &str,
        inputs: usize,
        outputs: usize,
        bias: bool,
    ) -> Result<Self, WeightsError> {
        let weight = tensors
            .floats(&format!("{name}.weight"), &[outputs, inputs])?
            .to_vec();
        let mut columns = vec![0.0; weight.len()];
        for o in 0..outputs {
            for i in 0..inputs {
                columns[i * outputs + o] = weight[o * inputs + i];
            }
        }
        let bias = bias
            .then(|| {
                tensors
                    .floats(&format!("{name}.bias"), &[outputs])
                    .map(<[f32]>::to_vec)
            })
            .transpose()?;
        Ok(Self {
            inputs,
            outputs,
            weight,
            columns,
            bias,
        })
    }

    /// One row.
    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.inputs);
        for (o, out) in y.iter_mut().enumerate() {
            let row = &self.weight[o * self.inputs..(o + 1) * self.inputs];
            let mut sum = 0.0f32;
            for (w, v) in row.iter().zip(x) {
                sum += w * v;
            }
            *out = sum + self.bias.as_ref().map_or(0.0, |bias| bias[o]);
        }
    }

    /// Many rows, `x` holding `rows × inputs` values.
    pub fn apply_rows(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.inputs;
        let mut y = vec![0.0f32; rows * self.outputs];
        for_each_row(&mut y, self.outputs, |row, out| {
            self.apply(&x[row * self.inputs..(row + 1) * self.inputs], out)
        });
        y
    }

    /// One row given as its non-zero entries. `y` starts at the bias.
    pub fn apply_sparse(&self, entries: &[(u32, f32)], y: &mut [f32]) {
        match &self.bias {
            Some(bias) => y.copy_from_slice(bias),
            None => y.fill(0.0),
        }
        for (input, value) in entries {
            let column =
                &self.columns[*input as usize * self.outputs..(*input as usize + 1) * self.outputs];
            for (out, w) in y.iter_mut().zip(column) {
                *out += w * value;
            }
        }
    }

    /// The column of one input: what a one-hot input contributes.
    pub fn column(&self, input: usize) -> &[f32] {
        &self.columns[input * self.outputs..(input + 1) * self.outputs]
    }

    pub fn bias(&self) -> Option<&[f32]> {
        self.bias.as_deref()
    }
}

/// Run `f(row, output_row)` over the rows of `y`, on threads when the crate is built with them.
pub fn for_each_row<F>(y: &mut [f32], width: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        y.par_chunks_mut(width)
            .enumerate()
            .for_each(|(row, out)| f(row, out));
    }
    #[cfg(not(feature = "parallel"))]
    y.chunks_mut(width)
        .enumerate()
        .for_each(|(row, out)| f(row, out));
}

/// Layer normalization over the last axis (ε = 1e-5).
#[derive(Debug, Clone)]
pub struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNorm {
    pub fn load(tensors: &Tensors, name: &str, width: usize) -> Result<Self, WeightsError> {
        Ok(Self {
            weight: tensors
                .floats(&format!("{name}.weight"), &[width])?
                .to_vec(),
            bias: tensors.floats(&format!("{name}.bias"), &[width])?.to_vec(),
        })
    }

    pub fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let scale = 1.0 / (variance + 1.0e-5).sqrt();
        for ((v, w), b) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *v = (*v - mean) * scale * w + b;
        }
    }

    pub fn apply_rows(&self, x: &mut [f32]) {
        for row in x.chunks_mut(self.weight.len()) {
            self.apply(row);
        }
    }
}

/// The exact GELU, `x Φ(x)`.
pub fn gelu(x: &mut [f32]) {
    for v in x {
        *v = 0.5 * *v * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

/// Three linear layers with GELU between them: the message function of every layer.
#[derive(Debug, Clone)]
pub struct Message {
    pub w1: Linear,
    pub w2: Linear,
    pub w3: Linear,
}

impl Message {
    pub fn load(
        tensors: &Tensors,
        prefix: &str,
        names: [&str; 3],
        inputs: usize,
        hidden: usize,
    ) -> Result<Self, WeightsError> {
        Ok(Self {
            w1: Linear::load(
                tensors,
                &format!("{prefix}.{}", names[0]),
                inputs,
                hidden,
                true,
            )?,
            w2: Linear::load(
                tensors,
                &format!("{prefix}.{}", names[1]),
                hidden,
                hidden,
                true,
            )?,
            w3: Linear::load(
                tensors,
                &format!("{prefix}.{}", names[2]),
                hidden,
                hidden,
                true,
            )?,
        })
    }

    pub fn apply(&self, x: &[f32], scratch: &mut [f32], y: &mut [f32]) {
        let hidden = self.w2.inputs;
        let (a, b) = scratch.split_at_mut(hidden);
        self.w1.apply(x, a);
        gelu(a);
        self.w2.apply(a, &mut b[..hidden]);
        gelu(&mut b[..hidden]);
        self.w3.apply(&b[..hidden], y);
    }
}

/// The position-wise feed-forward block of a layer (width → 4 × width → width).
#[derive(Debug, Clone)]
pub struct FeedForward {
    w_in: Linear,
    w_out: Linear,
}

impl FeedForward {
    pub fn load(tensors: &Tensors, prefix: &str, hidden: usize) -> Result<Self, WeightsError> {
        Ok(Self {
            w_in: Linear::load(
                tensors,
                &format!("{prefix}.dense.W_in"),
                hidden,
                hidden * 4,
                true,
            )?,
            w_out: Linear::load(
                tensors,
                &format!("{prefix}.dense.W_out"),
                hidden * 4,
                hidden,
                true,
            )?,
        })
    }

    pub fn apply(&self, x: &[f32], y: &mut [f32]) {
        let mut wide = vec![0.0f32; self.w_in.outputs];
        self.w_in.apply(x, &mut wide);
        gelu(&mut wide);
        self.w_out.apply(&wide, y);
    }
}
