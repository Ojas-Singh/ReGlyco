//! The atom graph of GlycoFlow-Tree v13 (`glycoflow.tree.model.AtomGraph`): a message-passing network over the glycan's bond
//! graph that gives every atom a state from the chemistry alone.
//!
//! Node features are the element, the atom name, the ring flag and the tetrahedral sense of the carbon
//! ([`super::tables::chirality_tags`]: 0 none, 1 / 2 the two hands); the edges are the covalent bonds (hydrogens included), of
//! two types, a bond inside a sugar and a bond across a glycosidic link, with one weight matrix each. A layer is
//!
//! ```text
//! x = LN(h);  m_i = sum_{j ~ i, same sugar} W_in x_j + sum_{j ~ i, other sugar} W_cross x_j;  h += MLP([x, m])
//! ```
//!
//! (six layers of width 128 in the released models) and the states are the layer-normalised result. Nothing here depends on
//! the conformation, on the sugars placed so far or on the residue tokens: the states of a glycan are computed once and
//! feed the topology encoder at three places (the sugar token, the two atoms of each glycosidic bond, the atoms of each slot;
//! `net.rs`), so the placement loop and the cost per conformer are those of the model without a graph.

use super::meta::TreeConfig;
use super::net::Weights;
use super::nn::{silu, Lin, Ln};
use crate::error::Result;

struct GraphLayer {
    norm: Ln,
    w_in: Lin,
    w_cross: Lin,
    mlp0: Lin,
    mlp2: Lin,
}

pub(crate) struct AtomGraph {
    dim: usize,
    emb_el: Vec<f32>,
    emb_name: Vec<f32>,
    emb_ring: Vec<f32>,
    emb_chir: Vec<f32>,
    layers: Vec<GraphLayer>,
    norm: Ln,
}

/// `nn.Linear(bias=False)`: the weight with a zero bias (adding 0.0 changes no result).
fn linear_no_bias(w: &mut Weights, name: &str, k: usize, n: usize) -> Result<Lin> {
    let weight = w.take(&format!("{name}.weight"), &[n, k])?;
    Ok(Lin::from_torch(&weight, vec![0.0; n], k, n))
}

impl AtomGraph {
    pub fn load(w: &mut Weights, cfg: &TreeConfig) -> Result<Self> {
        let d = cfg.graph_dim;
        let layers = (0..cfg.graph_layers)
            .map(|l| {
                let p = format!("graph.layers.{l}");
                Ok(GraphLayer {
                    norm: w.norm(&format!("{p}.norm"), d)?,
                    w_in: linear_no_bias(w, &format!("{p}.w_in"), d, d)?,
                    w_cross: linear_no_bias(w, &format!("{p}.w_cross"), d, d)?,
                    mlp0: w.linear(&format!("{p}.mlp.0"), 2 * d, 2 * d)?,
                    mlp2: w.linear(&format!("{p}.mlp.2"), 2 * d, d)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dim: d,
            emb_el: w.embedding("graph.emb_el", cfg.n_elements, d)?,
            emb_name: w.embedding("graph.emb_name", cfg.n_atom_names, d)?,
            emb_ring: w.embedding("graph.emb_ring", 3, d)?,
            emb_chir: w.embedding("graph.emb_chir", 3, d)?,
            layers,
            norm: w.norm("graph.norm", d)?,
        })
    }

    /// Atom states `[n_atoms, dim]`: `tokens` are the model's atom tokens (columns 0, 1 and 4 are used), `chir` the tetrahedral
    /// tags, `adj` the bonded neighbours of every atom and `sug` the sugar each atom belongs to.
    pub fn forward(
        &self,
        tokens: &[[u32; 5]],
        chir: &[u8],
        adj: &[Vec<usize>],
        sug: &[usize],
    ) -> Vec<f32> {
        let (n, d) = (tokens.len(), self.dim);
        let mut h = vec![0f32; n * d];
        for (i, tok) in tokens.iter().enumerate() {
            let rows = [
                &self.emb_el[tok[0] as usize * d..(tok[0] as usize + 1) * d],
                &self.emb_name[tok[1] as usize * d..(tok[1] as usize + 1) * d],
                &self.emb_ring[tok[4] as usize * d..(tok[4] as usize + 1) * d],
                &self.emb_chir[chir[i] as usize * d..(chir[i] as usize + 1) * d],
            ];
            for k in 0..d {
                h[i * d + k] = ((rows[0][k] + rows[1][k]) + rows[2][k]) + rows[3][k];
            }
        }
        let mut cat = vec![0f32; n * 2 * d];
        for layer in &self.layers {
            let x = layer.norm.apply(&h, n);
            let a = layer.w_in.apply(&x, n);
            let c = layer.w_cross.apply(&x, n);
            for i in 0..n {
                let row = &mut cat[i * 2 * d..(i + 1) * 2 * d];
                row[..d].copy_from_slice(&x[i * d..(i + 1) * d]);
                let (_, m) = row.split_at_mut(d);
                m.fill(0.0);
                for &j in &adj[i] {
                    let src = if sug[i] == sug[j] { &a } else { &c };
                    for (o, v) in m.iter_mut().zip(&src[j * d..(j + 1) * d]) {
                        *o += v;
                    }
                }
            }
            let mut hid = layer.mlp0.apply(&cat, n);
            silu(&mut hid);
            let upd = layer.mlp2.apply(&hid, n);
            for (o, u) in h.iter_mut().zip(&upd) {
                *o += u;
            }
        }
        self.norm.apply(&h, n)
    }
}
