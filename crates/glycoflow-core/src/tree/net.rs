//! The weights of `glycoflow.tree.TreeNet` (mixture head) and the topology encoder.
//!
//! Weights are read from safetensors bytes by PyTorch parameter name; `nn.Linear` weights are transposed to `[in, out]`.
//! The encoder's blocks are conditioned on a time embedding the tree model feeds zeros, so their `ada` layer is its bias
//! alone (the exporter drops the weight).

use std::collections::HashMap;

use super::geom::linspace;
use super::graph::AtomGraph;
use super::meta::{TreeConfig, TreeConstants};
use super::tables::TreeTables;
use super::nn::{attend_one, gelu, norm_rows, sigmoid, silu, Lin, Ln};
use crate::error::{Error, Result};

/// The tensors of a safetensors file, converted to f32 one at a time as they are taken (a model is 128 MB: the whole
/// file is never held twice).
pub(crate) struct Weights<'a> {
    data: &'a [u8],
    map: HashMap<String, Entry>,
    /// elements of the tensors handed out so far
    pub taken: usize,
}

struct Entry {
    shape: Vec<usize>,
    dtype: Dtype,
    range: (usize, usize),
}

#[derive(Clone, Copy)]
enum Dtype {
    F32,
    F16,
    Bf16,
}

fn half_to_f32(b: u16) -> f32 {
    let (s, e, m) = (
        (b >> 15) as u32,
        ((b >> 10) & 0x1f) as u32,
        (b & 0x3ff) as u32,
    );
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            // subnormal half: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        (s << 31) | (0xff << 23) | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

impl<'a> Weights<'a> {
    /// Index a safetensors buffer (F32, F16 or BF16 tensors).
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let bad = |m: &str| Error::Invalid(format!("safetensors: {m}"));
        if bytes.len() < 8 {
            return Err(bad("file too short"));
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let head = bytes
            .get(8..8 + n)
            .ok_or_else(|| bad("header out of range"))?;
        let header: serde_json::Value = serde_json::from_slice(head)?;
        let data = &bytes[8 + n..];
        let mut map = HashMap::new();
        for (name, info) in header
            .as_object()
            .ok_or_else(|| bad("header is not an object"))?
        {
            if name == "__metadata__" {
                continue;
            }
            let shape: Vec<usize> = info["shape"]
                .as_array()
                .ok_or_else(|| bad("no shape"))?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let off = info["data_offsets"]
                .as_array()
                .ok_or_else(|| bad("no offsets"))?;
            let range = (
                off[0].as_u64().unwrap_or(0) as usize,
                off[1].as_u64().unwrap_or(0) as usize,
            );
            let dtype = match info["dtype"].as_str().unwrap_or("") {
                "F32" => Dtype::F32,
                "F16" => Dtype::F16,
                "BF16" => Dtype::Bf16,
                other => return Err(bad(&format!("unsupported dtype {other} for {name}"))),
            };
            let width = match dtype {
                Dtype::F32 => 4,
                _ => 2,
            };
            if data.get(range.0..range.1).is_none()
                || range.1 - range.0 != width * shape.iter().product::<usize>()
            {
                return Err(bad(&format!("{name}: data does not match its shape")));
            }
            map.insert(
                name.clone(),
                Entry {
                    shape,
                    dtype,
                    range,
                },
            );
        }
        Ok(Self {
            data,
            map,
            taken: 0,
        })
    }

    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let e = self
            .map
            .remove(name)
            .ok_or_else(|| Error::Invalid(format!("missing weight {name}")))?;
        if e.shape != shape {
            return Err(Error::Invalid(format!(
                "weight {name} has shape {:?}, expected {shape:?}",
                e.shape
            )));
        }
        let raw = &self.data[e.range.0..e.range.1];
        let v: Vec<f32> = match e.dtype {
            Dtype::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            Dtype::F16 => raw
                .chunks_exact(2)
                .map(|c| half_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            Dtype::Bf16 => raw
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16))
                .collect(),
        };
        self.taken += v.len();
        Ok(v)
    }

    /// `nn.Linear` `name` (weight [out, in], bias [out]), packed for the matrix product.
    pub fn linear(&mut self, name: &str, k: usize, n: usize) -> Result<Lin> {
        let w = self.take(&format!("{name}.weight"), &[n, k])?;
        let b = self.take(&format!("{name}.bias"), &[n])?;
        Ok(Lin::from_torch(&w, b, k, n))
    }

    pub fn norm(&mut self, name: &str, d: usize) -> Result<Ln> {
        Ok(Ln {
            g: self.take(&format!("{name}.weight"), &[d])?,
            b: self.take(&format!("{name}.bias"), &[d])?,
        })
    }

    pub fn embedding(&mut self, name: &str, rows: usize, d: usize) -> Result<Vec<f32>> {
        self.take(&format!("{name}.weight"), &[rows, d])
    }
}

/// `tree.AttnBlock`: pre-norm attention of x over a context, then a feed-forward.
pub(crate) struct AttnBlock {
    pub nq: Ln,
    pub nk: Ln,
    pub nf: Ln,
    pub q: Lin,
    pub kv: Lin,
    pub out: Lin,
    pub ff0: Lin,
    pub ff2: Lin,
}

impl AttnBlock {
    fn load(w: &mut Weights, name: &str, dim: usize, ff_mult: usize) -> Result<Self> {
        Ok(Self {
            nq: w.norm(&format!("{name}.nq"), dim)?,
            nk: w.norm(&format!("{name}.nk"), dim)?,
            nf: w.norm(&format!("{name}.nf"), dim)?,
            q: w.linear(&format!("{name}.q"), dim, dim)?,
            kv: w.linear(&format!("{name}.kv"), dim, 2 * dim)?,
            out: w.linear(&format!("{name}.out"), dim, dim)?,
            ff0: w.linear(&format!("{name}.ff.0"), dim, ff_mult * dim)?,
            ff2: w.linear(&format!("{name}.ff.2"), ff_mult * dim, dim)?,
        })
    }

    /// x += out(o); x += ff(nf(x)) for `m` rows of `x[m, dim]` given the attention outputs `o[m, dim]`.
    pub fn finish(&self, x: &mut [f32], o: &[f32], m: usize) {
        let d = self.q.k;
        let proj = self.out.apply(o, m);
        for (a, b) in x.iter_mut().zip(&proj) {
            *a += b;
        }
        let nf = self.nf.apply(x, m);
        let mut hid = self.ff0.apply(&nf, m);
        gelu(&mut hid);
        let f = self.ff2.apply(&hid, m);
        for (a, b) in x[..m * d].iter_mut().zip(&f) {
            *a += b;
        }
    }
}

/// `model.Block` with its time embedding at zero: the six modulation vectors are constants.
struct EncBlock {
    heads: usize,
    ada: Vec<f32>,
    qkv: Lin,
    out: Lin,
    ff0: Lin,
    ff2: Lin,
}

/// `cart.TrunkBlock`.
struct TrunkBlock {
    tri_norm: Ln,
    tri_a: Lin,
    tri_b: Lin,
    tri_gate: Lin,
    tri_out_ln: Ln,
    tri_out: Lin,
    bias_ln: Ln,
    bias: Lin,
    block: EncBlock,
    s_i: Lin,
    s_j: Lin,
    trans_ln: Ln,
    trans0: Lin,
    trans2: Lin,
}

/// Weights of a tree model.
pub(crate) struct TreeNet {
    pub cfg: TreeConfig,
    pub consts: TreeConstants,
    // topology encoder
    /// the atom-token columns the sugar token pools (element, name, residue, link code, ring flag; v13 without residue tokens:
    /// element, name, ring flag) and their embeddings
    tok_cols: Vec<usize>,
    emb_atom: Vec<Vec<f32>>,
    /// v13: the atom graph and its three readouts (sugar, glycosidic link, slot atoms)
    graph: Option<GraphParts>,
    s_in0: Lin,
    s_in2: Lin,
    emb_depth: Vec<f32>,
    emb_nchild: Vec<f32>,
    emb_link: Vec<Vec<f32>>,
    emb_sdist: Vec<f32>,
    emb_rel: Vec<f32>,
    encoder: Vec<TrunkBlock>,
    // slots
    pub emb_type: Vec<f32>,
    pub emb_tok: Vec<Vec<f32>>,
    pub val_in: Lin,
    pub val_mlp0: Lin,
    pub val_mlp2: Lin,
    // decoder
    pub content_in: Lin,
    pub query_in_ln: Ln,
    pub query_in: Lin,
    pub bos: Vec<f32>,
    pub geo_c0: Lin,
    pub geo_c2: Lin,
    pub geo_q0: Lin,
    pub geo_q2: Lin,
    pub norm_zc: Ln,
    pub norm_zq: Ln,
    pub bias_c: Lin,
    pub bias_q: Lin,
    pub content: Vec<AttnBlock>,
    pub query: Vec<AttnBlock>,
    pub ctx_ln: Ln,
    pub ctx: Lin,
    pub slot_blocks: Vec<AttnBlock>,
    pub slot_norm: Ln,
    pub out_circ: Lin,
    pub out_real: Lin,
    /// per query layer: K and V of the start token (`nk(bos)` through `kv`)
    pub bos_k: Vec<Vec<f32>>,
    pub bos_v: Vec<Vec<f32>>,
    pub rbf_dist_centers: Vec<f32>,
    pub rbf_dmin_centers: Vec<f32>,
    /// parameters read from the file
    pub n_params: usize,
}

struct GraphParts {
    net: AtomGraph,
    /// `graph_sugar` [dg -> ds], `graph_link` [2 dg -> ds], `graph_slot` [dg -> 4 dh]
    sugar: Lin,
    link: Lin,
    slot: Lin,
}

/// Output of the topology encoder: sugar tokens, pair track and slot identities of one glycan.
pub struct Encoded {
    /// [R, dim]
    pub s: Vec<f32>,
    /// [R, R, pair_dim]
    pub z: Vec<f32>,
    /// [R, V, slot_dim]
    pub slot_id: Vec<f32>,
    /// v13: the atom states of the atom graph [N, graph_dim] (empty for a model without a graph)
    pub atom_states: Vec<f32>,
}

impl TreeNet {
    pub fn load(bytes: &[u8], cfg: &TreeConfig, consts: &TreeConstants) -> Result<Self> {
        let mut w = Weights::parse(bytes)?;
        let (ds, dz, dh) = (cfg.dim, cfg.pair_dim, cfg.slot_dim);
        let ff = cfg.ff_mult;
        let heads = cfg.heads;
        let c = 48usize; // the triangle update's channels (cart.TrunkBlock)
        let mut encoder = Vec::new();
        for l in 0..cfg.enc_depth {
            let p = format!("encoder.{l}");
            encoder.push(TrunkBlock {
                tri_norm: w.norm(&format!("{p}.tri_norm"), dz)?,
                tri_a: w.linear(&format!("{p}.tri_a"), dz, 2 * c)?,
                tri_b: w.linear(&format!("{p}.tri_b"), dz, 2 * c)?,
                tri_gate: w.linear(&format!("{p}.tri_gate"), dz, dz)?,
                tri_out_ln: w.norm(&format!("{p}.tri_out.0"), 2 * c)?,
                tri_out: w.linear(&format!("{p}.tri_out.1"), 2 * c, dz)?,
                bias_ln: w.norm(&format!("{p}.bias.0"), dz)?,
                bias: w.linear(&format!("{p}.bias.1"), dz, heads)?,
                block: EncBlock {
                    heads,
                    ada: w.take(&format!("{p}.block.ada.bias"), &[6 * ds])?,
                    qkv: w.linear(&format!("{p}.block.qkv"), ds, 3 * ds)?,
                    out: w.linear(&format!("{p}.block.out"), ds, ds)?,
                    ff0: w.linear(&format!("{p}.block.ff.0"), ds, ff * ds)?,
                    ff2: w.linear(&format!("{p}.block.ff.2"), ff * ds, ds)?,
                },
                s_i: w.linear(&format!("{p}.s_i"), ds, dz)?,
                s_j: w.linear(&format!("{p}.s_j"), ds, dz)?,
                trans_ln: w.norm(&format!("{p}.trans.0"), dz)?,
                trans0: w.linear(&format!("{p}.trans.1"), dz, 2 * dz)?,
                trans2: w.linear(&format!("{p}.trans.3"), 2 * dz, dz)?,
            });
        }
        let sizes = [
            cfg.n_elements,
            cfg.n_atom_names,
            cfg.n_residues,
            cfg.n_link_codes,
            3,
        ];
        let tok_cols: Vec<usize> = if cfg.use_res_tokens {
            vec![0, 1, 2, 3, 4]
        } else {
            vec![0, 1, 4]
        };
        let emb_atom = tok_cols
            .iter()
            .enumerate()
            .map(|(i, &c)| w.embedding(&format!("emb_atom.{i}"), sizes[c], ds))
            .collect::<Result<Vec<_>>>()?;
        let graph = if cfg.atom_graph {
            let dg = cfg.graph_dim;
            Some(GraphParts {
                net: AtomGraph::load(&mut w, cfg)?,
                sugar: w.linear("graph_sugar", dg, ds)?,
                link: w.linear("graph_link", 2 * dg, ds)?,
                slot: w.linear("graph_slot", dg, 4 * dh)?,
            })
        } else {
            None
        };
        let emb_link = (0..2)
            .map(|i| w.embedding(&format!("emb_link.{i}"), cfg.n_atom_names, ds))
            .collect::<Result<Vec<_>>>()?;
        let emb_tok = (0..4)
            .map(|i| w.embedding(&format!("emb_tok.{i}"), cfg.n_atom_names, dh))
            .collect::<Result<Vec<_>>>()?;
        let content = (0..cfg.dec_depth)
            .map(|l| AttnBlock::load(&mut w, &format!("content.{l}"), ds, ff))
            .collect::<Result<Vec<_>>>()?;
        let query = (0..cfg.dec_depth)
            .map(|l| AttnBlock::load(&mut w, &format!("query.{l}"), ds, ff))
            .collect::<Result<Vec<_>>>()?;
        let slot_blocks = (0..cfg.slot_depth)
            .map(|l| AttnBlock::load(&mut w, &format!("slot_blocks.{l}"), dh, ff))
            .collect::<Result<Vec<_>>>()?;
        let m = cfg.mixtures;
        let lh = cfg.dec_depth * heads;
        let net = Self {
            s_in0: w.linear("s_in.0", ds, ds)?,
            s_in2: w.linear("s_in.2", ds, ds)?,
            emb_depth: w.embedding("emb_depth", 32, ds)?,
            emb_nchild: w.embedding("emb_nchild", 8, ds)?,
            emb_sdist: w.embedding("emb_sdist", consts.sdist_bins, dz)?,
            emb_rel: w.embedding("emb_rel", 5, dz)?,
            emb_type: w.embedding("emb_type", consts.n_slot_types, dh)?,
            val_in: w.linear("val_in", 7, dh)?,
            val_mlp0: w.linear("val_mlp.0", dh, dh)?,
            val_mlp2: w.linear("val_mlp.2", dh, dh)?,
            content_in: w.linear("content_in", dh, ds)?,
            query_in_ln: w.norm("query_in.0", ds)?,
            query_in: w.linear("query_in.1", ds, ds)?,
            bos: w.take("bos", &[1, 1, ds])?,
            geo_c0: w.linear("geo_c.0", consts.geo_dim, dz)?,
            geo_c2: w.linear("geo_c.2", dz, dz)?,
            geo_q0: w.linear("geo_q.0", consts.geo_dim, dz)?,
            geo_q2: w.linear("geo_q.2", dz, dz)?,
            norm_zc: w.norm("norm_zc", dz)?,
            norm_zq: w.norm("norm_zq", dz)?,
            bias_c: w.linear("bias_c", dz, lh)?,
            bias_q: w.linear("bias_q", dz, lh)?,
            ctx_ln: w.norm("ctx.0", ds)?,
            ctx: w.linear("ctx.1", ds, dh)?,
            slot_norm: w.norm("slot_norm", dh)?,
            out_circ: w.linear("out_circ", dh, 4 * m)?,
            out_real: w.linear("out_real", dh, 3 * m)?,
            bos_k: Vec::new(),
            bos_v: Vec::new(),
            rbf_dist_centers: linspace(consts.rbf_dist.max, consts.rbf_dist.bins),
            rbf_dmin_centers: linspace(consts.rbf_dmin.max, consts.rbf_dmin.bins),
            tok_cols,
            emb_atom,
            graph,
            emb_link,
            emb_tok,
            encoder,
            content,
            query,
            slot_blocks,
            n_params: 0,
            cfg: cfg.clone(),
            consts: consts.clone(),
        };
        let mut net = net;
        net.n_params = w.taken;
        // the start token's keys and values in every query layer
        for blk in &net.query {
            let kv = blk.kv.apply(&blk.nk.apply(&net.bos, 1), 1);
            net.bos_k.push(kv[..ds].to_vec());
            net.bos_v.push(kv[ds..].to_vec());
        }
        Ok(net)
    }

    /// Number of parameters read from the weights file (the encoder blocks' unused `ada` weights are not exported).
    pub fn n_parameters(&self) -> usize {
        self.n_params
    }

    /// The topology encoder (`TreeNet.encode` for one glycan; the result is shared by every conformer). `tokens` are the atom
    /// tokens of the glycan and `t` its tables.
    pub fn encode(&self, tokens: &[[u32; 5]], t: &TreeTables) -> Encoded {
        let cfg = &self.cfg;
        let (ds, dz, dh) = (cfg.dim, cfg.pair_dim, cfg.slot_dim);
        let (sug, depth, nchild) = (&t.sug, &t.depth, &t.nchild);
        let (link_tok, sdist, rel) = (&t.link_tok, &t.sdist, &t.rel);
        let (slot_type, slot_tok, nv) = (&t.slot_type, &t.slot_tok, t.n_slots);
        let r = depth.len();
        // sugar token: mean of its atoms' embeddings, then a small MLP and the tree features
        let mut count = vec![0usize; r];
        for &s in sug {
            count[s] += 1;
        }
        let mut pooled = vec![0f32; r * ds];
        for (n, tok) in tokens.iter().enumerate() {
            let mut a = vec![0f32; ds];
            for (emb, &c) in self.emb_atom.iter().zip(&self.tok_cols) {
                let row = &emb[tok[c] as usize * ds..(tok[c] as usize + 1) * ds];
                for (x, y) in a.iter_mut().zip(row) {
                    *x += y;
                }
            }
            let w = 1.0 / count[sug[n]].max(1) as f32;
            for (p, x) in pooled[sug[n] * ds..(sug[n] + 1) * ds].iter_mut().zip(&a) {
                *p += w * x;
            }
        }
        let mut hid = self.s_in0.apply(&pooled, r);
        silu(&mut hid);
        let mut s = self.s_in2.apply(&hid, r);
        for i in 0..r {
            let row = &mut s[i * ds..(i + 1) * ds];
            let d = depth[i].min(31);
            let nc = nchild[i].min(7);
            for k in 0..ds {
                row[k] = row[k]
                    + self.emb_depth[d * ds + k]
                    + self.emb_nchild[nc * ds + k]
                    + self.emb_link[0][link_tok[i][0] as usize * ds + k]
                    + self.emb_link[1][link_tok[i][1] as usize * ds + k];
            }
        }
        // v13: the atom states of the glycan feed the sugar token (the mean over the sugar's atoms), the two atoms of its bond to
        // the parent, and (below) the atoms of every slot
        let mut slot_extra: Option<Vec<f32>> = None;
        let mut atom_states: Vec<f32> = Vec::new();
        if let Some(gp) = &self.graph {
            let dg = cfg.graph_dim;
            let hg = gp.net.forward(tokens, &t.chir, &t.adj, sug);
            self.add_graph_sugar_link(gp, &hg, t, &mut s);
            let pos = gp.slot.apply(&hg, tokens.len()); // [N, 4 dh] = [N, 4, dh]
            let mut extra = vec![0f32; r * nv * dh];
            for i in 0..r * nv {
                let row = &mut extra[i * dh..(i + 1) * dh];
                for p in 0..4 {
                    if t.slot_atom_ok[i][p] {
                        let a = t.slot_atom[i][p];
                        let src = &pos[a * 4 * dh + p * dh..a * 4 * dh + (p + 1) * dh];
                        for (o, v) in row.iter_mut().zip(src) {
                            *o += v;
                        }
                    }
                }
            }
            debug_assert_eq!(hg.len(), tokens.len() * dg);
            slot_extra = Some(extra);
            atom_states = hg;
        }
        let mut z = vec![0f32; r * r * dz];
        for p in 0..r * r {
            let (a, b) = (sdist[p] as usize, rel[p] as usize);
            for k in 0..dz {
                z[p * dz + k] = self.emb_sdist[a * dz + k] + self.emb_rel[b * dz + k];
            }
        }
        for blk in &self.encoder {
            blk.run(cfg, &mut s, &mut z, r);
        }
        let mut slot_id = vec![0f32; r * nv * dh];
        for i in 0..r * nv {
            let ty = slot_type[i] as usize;
            let row = &mut slot_id[i * dh..(i + 1) * dh];
            row.copy_from_slice(&self.emb_type[ty * dh..(ty + 1) * dh]);
            for (j, emb) in self.emb_tok.iter().enumerate() {
                let t = slot_tok[i][j] as usize;
                for (x, y) in row.iter_mut().zip(&emb[t * dh..(t + 1) * dh]) {
                    *x += y;
                }
            }
            if let Some(extra) = &slot_extra {
                for (x, y) in row.iter_mut().zip(&extra[i * dh..(i + 1) * dh]) {
                    *x += y;
                }
            }
        }
        Encoded {
            s,
            z,
            slot_id,
            atom_states,
        }
    }
}

impl TreeNet {
    /// `s += graph_sugar(mean of the sugar's atom states) + graph_link([state of the parent-side atom, state of the child-side atom])`
    /// (the link term is zero for the root).
    fn add_graph_sugar_link(&self, gp: &GraphParts, hg: &[f32], t: &TreeTables, s: &mut [f32]) {
        let (ds, dg) = (self.cfg.dim, self.cfg.graph_dim);
        let r = t.n_sugars;
        let mut count = vec![0usize; r];
        for &g in &t.sug {
            count[g] += 1;
        }
        let mut pooled = vec![0f32; r * dg];
        for (a, &g) in t.sug.iter().enumerate() {
            let w = 1.0 / count[g].max(1) as f32;
            for (p, x) in pooled[g * dg..(g + 1) * dg]
                .iter_mut()
                .zip(&hg[a * dg..(a + 1) * dg])
            {
                *p += w * x;
            }
        }
        let gs = gp.sugar.apply(&pooled, r);
        let mut hl = vec![0f32; r * 2 * dg];
        for g in 0..r {
            let [pa, ca] = t.link_atom[g];
            hl[g * 2 * dg..g * 2 * dg + dg].copy_from_slice(&hg[pa * dg..(pa + 1) * dg]);
            hl[g * 2 * dg + dg..(g + 1) * 2 * dg].copy_from_slice(&hg[ca * dg..(ca + 1) * dg]);
        }
        let gl = gp.link.apply(&hl, r);
        for g in 0..r {
            let linked = t.depth[g] > 0;
            for k in 0..ds {
                let link = if linked { gl[g * ds + k] } else { 0.0 };
                s[g * ds + k] = (s[g * ds + k] + gs[g * ds + k]) + link;
            }
        }
    }
}

impl TrunkBlock {
    fn run(&self, cfg: &TreeConfig, s: &mut [f32], z: &mut [f32], r: usize) {
        let (ds, dz) = (cfg.dim, cfg.pair_dim);
        let rr = r * r;
        let c = self.tri_a.n / 2;
        // triangle update of the pair track
        let zn = self.tri_norm.apply(z, rr);
        let mut a = self.tri_a.apply(&zn, rr);
        let mut b = self.tri_b.apply(&zn, rr);
        sigmoid(&mut a);
        sigmoid(&mut b);
        let mut tri = vec![0f32; rr * 2 * c];
        let inv = 1.0 / r as f32;
        for i in 0..r {
            for j in 0..r {
                let o = (i * r + j) * 2 * c;
                for ch in 0..c {
                    let mut out = 0f32;
                    let mut inc = 0f32;
                    for k in 0..r {
                        out += a[(i * r + k) * 2 * c + ch] * b[(j * r + k) * 2 * c + ch];
                        inc += a[(k * r + i) * 2 * c + c + ch] * b[(k * r + j) * 2 * c + c + ch];
                    }
                    tri[o + ch] = out * inv;
                    tri[o + c + ch] = inc * inv;
                }
            }
        }
        let tri_n = self.tri_out_ln.apply(&tri, rr);
        let tri_o = self.tri_out.apply(&tri_n, rr);
        let mut gate = self.tri_gate.apply(&zn, rr);
        sigmoid(&mut gate);
        for ((zv, g), t) in z.iter_mut().zip(&gate).zip(&tri_o) {
            *zv += g * t;
        }
        // attention over the sugars, biased by the pair track
        let bias = self.bias.apply(&self.bias_ln.apply(z, rr), rr); // [R*R, H]
        self.block.run(s, r, ds, &bias);
        // the pair track from the sugars
        let si = self.s_i.apply(s, r);
        let sj = self.s_j.apply(s, r);
        let mut x = z.to_vec();
        for i in 0..r {
            for j in 0..r {
                let row = &mut x[(i * r + j) * dz..(i * r + j + 1) * dz];
                for k in 0..dz {
                    row[k] = row[k] + si[i * dz + k] + sj[j * dz + k];
                }
            }
        }
        let mut h = self.trans0.apply(&self.trans_ln.apply(&x, rr), rr);
        silu(&mut h);
        let upd = self.trans2.apply(&h, rr);
        for (zv, u) in z.iter_mut().zip(&upd) {
            *zv += u;
        }
    }
}

impl EncBlock {
    /// `model.Block.forward` over the `r` sugar tokens with the attention bias `bias[R*R, H]` (time embedding zero).
    fn run(&self, h: &mut [f32], r: usize, d: usize, bias: &[f32]) {
        let heads = self.heads;
        let (s1, b1, g1) = (&self.ada[..d], &self.ada[d..2 * d], &self.ada[2 * d..3 * d]);
        let (s2, b2, g2) = (
            &self.ada[3 * d..4 * d],
            &self.ada[4 * d..5 * d],
            &self.ada[5 * d..],
        );
        let mut x = vec![0f32; r * d];
        norm_rows(h, r, d, &mut x);
        for row in x.chunks_mut(d) {
            for k in 0..d {
                row[k] = row[k] * (1.0 + s1[k]) + b1[k];
            }
        }
        let qkv = self.qkv.apply(&x, r);
        let mut o = vec![0f32; r * d];
        let mut scores = vec![0f32; r];
        for i in 0..r {
            let f = |hd: usize, j: usize| bias[(i * r + j) * heads + hd];
            attend_one(
                &qkv[i * 3 * d..i * 3 * d + d],
                &qkv[d..],
                &qkv[2 * d..],
                3 * d,
                r,
                heads,
                Some(&f),
                &mut scores,
                &mut o[i * d..(i + 1) * d],
            );
        }
        let proj = self.out.apply(&o, r);
        for i in 0..r {
            for k in 0..d {
                h[i * d + k] += g1[k] * proj[i * d + k];
            }
        }
        norm_rows(h, r, d, &mut x);
        for row in x.chunks_mut(d) {
            for k in 0..d {
                row[k] = row[k] * (1.0 + s2[k]) + b2[k];
            }
        }
        let mut hid = self.ff0.apply(&x, r);
        gelu(&mut hid);
        let f = self.ff2.apply(&hid, r);
        for i in 0..r {
            for k in 0..d {
                h[i * d + k] += g2[k] * f[i * d + k];
            }
        }
    }
}
