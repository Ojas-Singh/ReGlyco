//! The network: an encoder over the backbone (and the ligand atoms near it)
//! and a decoder that reads the current side-chain atoms and returns, for
//! every residue and each of its four χ angles, a mixture of three von Mises
//! components.

use crate::tensors::{
    FeedForward, LayerNorm, Linear, Message, Tensors, WeightsError, for_each_row,
};

pub const HIDDEN: usize = 128;
/// Neighbours of a residue in the graph.
pub const TOP_K: usize = 32;
/// Ligand atoms a residue sees.
pub const CONTEXT: usize = 16;
const RBF: usize = 16;
const MIXTURE: usize = 3;
/// Messages are summed and divided by this.
const SCALE: f32 = 30.0;

pub type P3 = [f32; 3];

fn distance(a: P3, b: P3) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2) + 1.0e-6).sqrt()
}

/// Sixteen Gaussians on [0, 20] Å; values below 1e-9 are returned as zero.
fn rbf(d: f32, out: &mut [f32; RBF]) {
    for (bin, value) in out.iter_mut().enumerate() {
        let z = (d - bin as f32 * (20.0 / 15.0)) / 1.25;
        *value = (-z * z).exp();
    }
}

struct Layer {
    message: Message,
    norm1: LayerNorm,
    norm2: LayerNorm,
    dense: FeedForward,
}

impl Layer {
    fn load(tensors: &Tensors, prefix: &str, inputs: usize) -> Result<Self, WeightsError> {
        Ok(Self {
            message: Message::load(tensors, prefix, ["W1", "W2", "W3"], inputs, HIDDEN)?,
            norm1: LayerNorm::load(tensors, &format!("{prefix}.norm1"), HIDDEN)?,
            norm2: LayerNorm::load(tensors, &format!("{prefix}.norm2"), HIDDEN)?,
            dense: FeedForward::load(tensors, prefix, HIDDEN)?,
        })
    }

    /// One node update: every node sums the messages of its edges, then the
    /// feed-forward block. `fill(node, edge, x)` writes the edge's part of
    /// the message input after the node's own state and says whether the
    /// edge counts.
    fn update(
        &self,
        h: &mut [f32],
        edges: usize,
        node_mask: Option<&[f32]>,
        fill: &(dyn Fn(usize, usize, &mut [f32]) -> bool + Sync),
    ) {
        let inputs = self.message.w1.inputs;
        let mut dh = vec![0.0f32; h.len()];
        {
            let h: &[f32] = h;
            for_each_row(&mut dh, HIDDEN, |node, sum| {
                let mut x = vec![0.0f32; inputs];
                let mut scratch = [0.0f32; 2 * HIDDEN];
                let mut y = [0.0f32; HIDDEN];
                x[..HIDDEN].copy_from_slice(&h[node * HIDDEN..(node + 1) * HIDDEN]);
                for edge in 0..edges {
                    if fill(node, edge, &mut x[HIDDEN..]) {
                        self.message.apply(&x, &mut scratch, &mut y);
                        for (s, v) in sum.iter_mut().zip(&y) {
                            *s += v;
                        }
                    }
                }
            });
        }
        for (node, state) in h.chunks_mut(HIDDEN).enumerate() {
            for (v, d) in state
                .iter_mut()
                .zip(&dh[node * HIDDEN..(node + 1) * HIDDEN])
            {
                *v += d / SCALE;
            }
            self.norm1.apply(state);
            let mut out = [0.0f32; HIDDEN];
            self.dense.apply(state, &mut out);
            for (v, d) in state.iter_mut().zip(&out) {
                *v += d;
            }
            self.norm2.apply(state);
            if let Some(mask) = node_mask {
                for v in state.iter_mut() {
                    *v *= mask[node];
                }
            }
        }
    }
}

struct EncoderLayer {
    node: Layer,
    edge: Message,
    norm3: LayerNorm,
}

pub struct Model {
    positional: Linear,
    enc_edge: Linear,
    enc_norm_edges: LayerNorm,
    enc_node: Linear,
    enc_norm_nodes: LayerNorm,
    xy_down: Linear,
    dec_edge: Linear,
    dec_norm_edges: LayerNorm,
    dec_node: Linear,
    dec_norm_nodes: LayerNorm,
    node_project_down: Linear,
    norm_nodes: LayerNorm,
    type_linear: Linear,
    y_nodes: Linear,
    y_edges: Linear,
    norm_y_edges: LayerNorm,
    norm_y_nodes: LayerNorm,
    w_e: Linear,
    w_v: Linear,
    w_f: Linear,
    w_v_sc: Linear,
    linear_down: Linear,
    w_torsions: Linear,
    encoder: Vec<EncoderLayer>,
    w_c: Linear,
    w_e_context: Linear,
    w_nodes_y: Linear,
    w_edges_y: Linear,
    context: Vec<Layer>,
    y_context: Vec<Layer>,
    v_c: Linear,
    v_c_norm: LayerNorm,
    decoder: Vec<Layer>,
    periodic_group: Vec<i64>,
    periodic_period: Vec<i64>,
}

/// What the encoder needs: the backbone, the sequence and the ligand atoms.
#[derive(Debug, Clone, Default)]
pub struct Input {
    /// N, CA, C, O of every residue.
    pub backbone: Vec<[P3; 4]>,
    /// Residue type in the packer's alphabet (`ACDEFGHIKLMNPQRSTVWYX`).
    pub sequence: Vec<usize>,
    /// Residue number, for the relative position of two residues of a chain.
    pub residue_index: Vec<i64>,
    /// A number per chain.
    pub chain: Vec<i64>,
    /// Ligand atoms: position and atomic number.
    pub ligand: Vec<(P3, usize)>,
}

/// The encoder's output, kept for every decoder call.
pub struct Encoded {
    pub h_v: Vec<f32>,
    pub h_e: Vec<f32>,
    pub neighbours: Vec<usize>,
    /// Neighbours per residue: `min(TOP_K, residues)`.
    pub k: usize,
    y: Vec<P3>,
    y_type: Vec<usize>,
    y_mask: Vec<f32>,
}

/// One decoder output: `[residue][χ][component]` of mean, concentration and logit.
pub struct Mixtures {
    pub mean: Vec<f32>,
    pub concentration: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Mixtures {
    /// The three components of one χ of one residue as (mean, concentration, logit).
    pub fn of(&self, residue: usize, chi: usize) -> [[f32; 3]; MIXTURE] {
        std::array::from_fn(|m| {
            let at = (residue * 4 + chi) * MIXTURE + m;
            [self.mean[at], self.concentration[at], self.logits[at]]
        })
    }
}

fn virtual_cb(n: P3, ca: P3, c: P3) -> P3 {
    let b = [ca[0] - n[0], ca[1] - n[1], ca[2] - n[2]];
    let cv = [c[0] - ca[0], c[1] - ca[1], c[2] - ca[2]];
    let a = [
        b[1] * cv[2] - b[2] * cv[1],
        b[2] * cv[0] - b[0] * cv[2],
        b[0] * cv[1] - b[1] * cv[0],
    ];
    // The constants of ProteinMPNN's virtual CB, to the precision an f32 holds.
    std::array::from_fn(|i| -0.582_734_3 * a[i] + 0.568_028_3 * b[i] - 0.540_674_7 * cv[i] + ca[i])
}

impl Model {
    pub fn load(tensors: &Tensors) -> Result<Self, WeightsError> {
        let linear =
            |name: &str, inputs, outputs, bias| Linear::load(tensors, name, inputs, outputs, bias);
        let norm = |name: &str| LayerNorm::load(tensors, name, HIDDEN);
        let integers = |name: &str| tensors.integers(name).map(|(_, values)| values.to_vec());
        Ok(Self {
            positional: linear("features.positional_embeddings.linear", 66, 16, true)?,
            enc_edge: linear("features.enc_edge_embedding", 16 + 25 * RBF, HIDDEN, false)?,
            enc_norm_edges: norm("features.enc_norm_edges")?,
            enc_node: linear("features.enc_node_embedding", 21, HIDDEN, false)?,
            enc_norm_nodes: norm("features.enc_norm_nodes")?,
            xy_down: linear("features.W_XY_project_down1", RBF + 120, RBF, true)?,
            dec_edge: linear(
                "features.dec_edge_embedding1",
                14 * 14 * RBF + 42,
                HIDDEN,
                false,
            )?,
            dec_norm_edges: norm("features.dec_norm_edges1")?,
            dec_node: linear(
                "features.dec_node_embedding1",
                14 * CONTEXT * RBF,
                HIDDEN,
                false,
            )?,
            dec_norm_nodes: norm("features.dec_norm_nodes1")?,
            node_project_down: linear(
                "features.node_project_down",
                5 * RBF + 64 + 4,
                HIDDEN,
                true,
            )?,
            norm_nodes: norm("features.norm_nodes")?,
            type_linear: linear("features.type_linear", 147, 64, true)?,
            y_nodes: linear("features.y_nodes", 147, HIDDEN, false)?,
            y_edges: linear("features.y_edges", RBF, HIDDEN, false)?,
            norm_y_edges: norm("features.norm_y_edges")?,
            norm_y_nodes: norm("features.norm_y_nodes")?,
            w_e: linear("W_e", HIDDEN, HIDDEN, true)?,
            w_v: linear("W_v", HIDDEN, HIDDEN, true)?,
            w_f: linear("W_f", HIDDEN, HIDDEN, true)?,
            w_v_sc: linear("W_v_sc", HIDDEN, HIDDEN, true)?,
            linear_down: linear("linear_down", 2 * HIDDEN, HIDDEN, true)?,
            w_torsions: linear("W_torsions", HIDDEN, 4 * 3 * MIXTURE, true)?,
            encoder: (0..3)
                .map(|layer| {
                    let prefix = format!("encoder_layers.{layer}");
                    Ok(EncoderLayer {
                        node: Layer::load(tensors, &prefix, 3 * HIDDEN)?,
                        edge: Message::load(
                            tensors,
                            &prefix,
                            ["W11", "W12", "W13"],
                            3 * HIDDEN,
                            HIDDEN,
                        )?,
                        norm3: norm(&format!("{prefix}.norm3"))?,
                    })
                })
                .collect::<Result<_, WeightsError>>()?,
            w_c: linear("W_c", HIDDEN, HIDDEN, true)?,
            w_e_context: linear("W_e_context", HIDDEN, HIDDEN, true)?,
            w_nodes_y: linear("W_nodes_y", HIDDEN, HIDDEN, true)?,
            w_edges_y: linear("W_edges_y", HIDDEN, HIDDEN, true)?,
            context: (0..2)
                .map(|layer| {
                    Layer::load(
                        tensors,
                        &format!("context_encoder_layers.{layer}"),
                        3 * HIDDEN,
                    )
                })
                .collect::<Result<_, _>>()?,
            y_context: (0..2)
                .map(|layer| {
                    Layer::load(
                        tensors,
                        &format!("y_context_encoder_layers.{layer}"),
                        2 * HIDDEN,
                    )
                })
                .collect::<Result<_, _>>()?,
            v_c: linear("V_C", HIDDEN, HIDDEN, false)?,
            v_c_norm: norm("V_C_norm")?,
            decoder: (0..3)
                .map(|layer| Layer::load(tensors, &format!("decoder_layers.{layer}"), 4 * HIDDEN))
                .collect::<Result<_, _>>()?,
            periodic_group: integers("table.periodic_group")?,
            periodic_period: integers("table.periodic_period")?,
        })
    }

    /// The 147 one-hot entries of an element: its number, its group, its period.
    fn element_columns(&self, element: usize) -> [usize; 3] {
        [
            element,
            120 + self.periodic_group[element] as usize,
            120 + 19 + self.periodic_period[element] as usize,
        ]
    }

    pub fn encode(&self, input: &Input) -> Encoded {
        let residues = input.backbone.len();
        let k = TOP_K.min(residues);
        let ca = |i: usize| input.backbone[i][1];
        let atoms = input
            .backbone
            .iter()
            .map(|[n, ca, c, o]| [*n, *ca, *c, *o, virtual_cb(*n, *ca, *c)])
            .collect::<Vec<_>>();
        // The k nearest residues by CA, itself first.
        let mut neighbours = vec![0usize; residues * k];
        for i in 0..residues {
            let mut order = (0..residues)
                .map(|j| (distance(ca(i), ca(j)), j))
                .collect::<Vec<_>>();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (slot, (_, j)) in order.into_iter().take(k).enumerate() {
                neighbours[i * k + slot] = j;
            }
        }
        // Edge features: relative position in the chain and 25 atom-pair distances.
        let mut h_e = vec![0.0f32; residues * k * HIDDEN];
        for_each_row(&mut h_e, HIDDEN, |edge, out| {
            let (i, j) = (edge / k, neighbours[edge]);
            let mut x = vec![0.0f32; 16 + 25 * RBF];
            let d = if input.chain[i] == input.chain[j] {
                (input.residue_index[i] - input.residue_index[j] + 32).clamp(0, 64) as usize
            } else {
                65
            };
            for (slot, value) in x[..16].iter_mut().enumerate() {
                *value = self.positional.column(d)[slot]
                    + self.positional.bias().map_or(0.0, |bias| bias[slot]);
            }
            let mut bins = [0.0f32; RBF];
            for a in 0..5 {
                for b in 0..5 {
                    rbf(distance(atoms[i][a], atoms[j][b]), &mut bins);
                    x[16 + (a * 5 + b) * RBF..16 + (a * 5 + b + 1) * RBF].copy_from_slice(&bins);
                }
            }
            let mut embedded = [0.0f32; HIDDEN];
            self.enc_edge.apply(&x, &mut embedded);
            self.enc_norm_edges.apply(&mut embedded);
            self.w_e.apply(&embedded, out);
        });
        let mut h_v = vec![0.0f32; residues * HIDDEN];
        for (i, out) in h_v.chunks_mut(HIDDEN).enumerate() {
            let mut embedded = self.enc_node.column(input.sequence[i]).to_vec();
            self.enc_norm_nodes.apply(&mut embedded);
            self.w_v.apply(&embedded, out);
        }
        for layer in &self.encoder {
            let snapshot = h_v.clone();
            layer.node.update(&mut h_v, k, None, &|i, edge, x| {
                let j = neighbours[i * k + edge];
                x[..HIDDEN]
                    .copy_from_slice(&h_e[(i * k + edge) * HIDDEN..(i * k + edge + 1) * HIDDEN]);
                x[HIDDEN..].copy_from_slice(&snapshot[j * HIDDEN..(j + 1) * HIDDEN]);
                true
            });
            let mut next = vec![0.0f32; h_e.len()];
            {
                let (h_v, h_e): (&[f32], &[f32]) = (&h_v, &h_e);
                for_each_row(&mut next, HIDDEN, |edge, out| {
                    let (i, j) = (edge / k, neighbours[edge]);
                    let mut x = [0.0f32; 3 * HIDDEN];
                    x[..HIDDEN].copy_from_slice(&h_v[i * HIDDEN..(i + 1) * HIDDEN]);
                    x[HIDDEN..2 * HIDDEN].copy_from_slice(&h_e[edge * HIDDEN..(edge + 1) * HIDDEN]);
                    x[2 * HIDDEN..].copy_from_slice(&h_v[j * HIDDEN..(j + 1) * HIDDEN]);
                    let mut scratch = [0.0f32; 2 * HIDDEN];
                    layer.edge.apply(&x, &mut scratch, out);
                    for (v, e) in out.iter_mut().zip(&h_e[edge * HIDDEN..(edge + 1) * HIDDEN]) {
                        *v += e;
                    }
                    layer.norm3.apply(out);
                });
            }
            h_e = next;
        }

        // The ligand atoms nearest to each residue's CB.
        let mut y = vec![[0.0f32; 3]; residues * CONTEXT];
        let mut y_type = vec![0usize; residues * CONTEXT];
        let mut y_mask = vec![0.0f32; residues * CONTEXT];
        for i in 0..residues {
            let cb = atoms[i][4];
            let mut order = (0..input.ligand.len())
                .map(|a| {
                    let p = input.ligand[a].0;
                    (
                        (cb[0] - p[0]).powi(2) + (cb[1] - p[1]).powi(2) + (cb[2] - p[2]).powi(2),
                        a,
                    )
                })
                .collect::<Vec<_>>();
            order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (slot, (_, a)) in order.into_iter().take(CONTEXT).enumerate() {
                y[i * CONTEXT + slot] = input.ligand[a].0;
                y_type[i * CONTEXT + slot] = input.ligand[a].1;
                y_mask[i * CONTEXT + slot] = 1.0;
            }
        }
        let seen = |i: usize, m: usize| y_mask[i * CONTEXT + m] > 0.0;

        // The residue's view of its ligand atoms, and the ligand atoms' view of each other.
        let mut h_v_c = self.w_c.apply_rows(&h_v);
        let mut h_e_context = vec![0.0f32; residues * CONTEXT * HIDDEN];
        let mut y_nodes = vec![0.0f32; residues * CONTEXT * HIDDEN];
        let mut y_edge_state = vec![0.0f32; residues * CONTEXT * CONTEXT * HIDDEN];
        for i in 0..residues {
            let [n, ca, c, o, cb] = atoms[i];
            for m in (0..CONTEXT).filter(|m| seen(i, *m)) {
                let (at, columns) = (
                    y[i * CONTEXT + m],
                    self.element_columns(y_type[i * CONTEXT + m]),
                );
                let mut x = [0.0f32; 5 * RBF + 64 + 4];
                let mut bins = [0.0f32; RBF];
                for (slot, atom) in [n, ca, c, o, cb].into_iter().enumerate() {
                    rbf(distance(atom, at), &mut bins);
                    x[slot * RBF..(slot + 1) * RBF].copy_from_slice(&bins);
                }
                for slot in 0..64 {
                    x[5 * RBF + slot] = columns
                        .iter()
                        .map(|column| self.type_linear.column(*column)[slot])
                        .sum::<f32>()
                        + self.type_linear.bias().map_or(0.0, |bias| bias[slot]);
                }
                x[5 * RBF + 64..].copy_from_slice(&angle_features(n, ca, c, at));
                let mut embedded = [0.0f32; HIDDEN];
                self.node_project_down.apply(&x, &mut embedded);
                self.norm_nodes.apply(&mut embedded);
                let at_node = (i * CONTEXT + m) * HIDDEN;
                self.w_e_context
                    .apply(&embedded, &mut h_e_context[at_node..at_node + HIDDEN]);
                let mut node = [0.0f32; HIDDEN];
                for (slot, value) in node.iter_mut().enumerate() {
                    *value = columns
                        .iter()
                        .map(|column| self.y_nodes.column(*column)[slot])
                        .sum();
                }
                self.norm_y_nodes.apply(&mut node);
                self.w_nodes_y
                    .apply(&node, &mut y_nodes[at_node..at_node + HIDDEN]);
                for other in (0..CONTEXT).filter(|other| seen(i, *other)) {
                    rbf(distance(at, y[i * CONTEXT + other]), &mut bins);
                    let mut edge = [0.0f32; HIDDEN];
                    self.y_edges.apply(&bins, &mut edge);
                    self.norm_y_edges.apply(&mut edge);
                    let at_edge = ((i * CONTEXT + m) * CONTEXT + other) * HIDDEN;
                    self.w_edges_y
                        .apply(&edge, &mut y_edge_state[at_edge..at_edge + HIDDEN]);
                }
            }
        }
        for round in 0..2 {
            {
                let y_edge_state: &[f32] = &y_edge_state;
                let y_mask_ref: &[f32] = &y_mask;
                self.y_context[round].update(
                    &mut y_nodes,
                    CONTEXT,
                    Some(y_mask_ref),
                    &|node, other, x| {
                        let residue = node / CONTEXT;
                        if y_mask_ref[node] == 0.0 || y_mask_ref[residue * CONTEXT + other] == 0.0 {
                            return false;
                        }
                        x.copy_from_slice(
                            &y_edge_state[(node * CONTEXT + other) * HIDDEN
                                ..(node * CONTEXT + other + 1) * HIDDEN],
                        );
                        true
                    },
                );
            }
            let (h_e_context, y_nodes): (&[f32], &[f32]) = (&h_e_context, &y_nodes);
            let y_mask_ref: &[f32] = &y_mask;
            self.context[round].update(&mut h_v_c, CONTEXT, None, &|i, m, x| {
                if y_mask_ref[i * CONTEXT + m] == 0.0 {
                    return false;
                }
                let at = (i * CONTEXT + m) * HIDDEN;
                x[..HIDDEN].copy_from_slice(&h_e_context[at..at + HIDDEN]);
                x[HIDDEN..].copy_from_slice(&y_nodes[at..at + HIDDEN]);
                true
            });
        }
        let mut projected = self.v_c.apply_rows(&h_v_c);
        self.v_c_norm.apply_rows(&mut projected);
        for (v, c) in h_v.iter_mut().zip(&projected) {
            *v += c;
        }
        Encoded {
            h_v,
            h_e,
            neighbours,
            k,
            y,
            y_type,
            y_mask,
        }
    }

    /// The mixtures of every residue's χ angles given the atoms as they are
    /// now: `atoms[residue][slot]` in atom14 order, `present` saying which
    /// slots hold an atom the network may see.
    pub fn decode(
        &self,
        input: &Input,
        encoded: &Encoded,
        atoms: &[[P3; 14]],
        present: &[[bool; 14]],
    ) -> Mixtures {
        let residues = atoms.len();
        let k = encoded.k;
        // Node features: every atom against the residue's ligand atoms.
        let mut node_features = vec![0.0f32; residues * HIDDEN];
        for_each_row(&mut node_features, HIDDEN, |i, out| {
            let mut x = vec![0.0f32; 14 * CONTEXT * RBF];
            let mut bins = [0.0f32; RBF];
            let mut entry = [0.0f32; RBF + 120];
            for slot in 0..14 {
                for m in 0..CONTEXT {
                    let seen = encoded.y_mask[i * CONTEXT + m] > 0.0 && present[i][slot];
                    entry.fill(0.0);
                    if seen {
                        // An absent atom sits at the origin, as the network was trained.
                        rbf(
                            distance(atoms[i][slot], encoded.y[i * CONTEXT + m]),
                            &mut bins,
                        );
                        entry[..RBF].copy_from_slice(&bins);
                    }
                    entry[RBF + encoded.y_type[i * CONTEXT + m]] = 1.0;
                    let at = (slot * CONTEXT + m) * RBF;
                    self.xy_down.apply(&entry, &mut x[at..at + RBF]);
                }
            }
            let mut embedded = [0.0f32; HIDDEN];
            self.dec_node.apply(&x, &mut embedded);
            self.dec_norm_nodes.apply(&mut embedded);
            self.w_v_sc.apply(&embedded, out);
        });
        let mut h_v = vec![0.0f32; residues * HIDDEN];
        for i in 0..residues {
            let mut x = [0.0f32; 2 * HIDDEN];
            x[..HIDDEN].copy_from_slice(&encoded.h_v[i * HIDDEN..(i + 1) * HIDDEN]);
            x[HIDDEN..].copy_from_slice(&node_features[i * HIDDEN..(i + 1) * HIDDEN]);
            self.linear_down
                .apply(&x, &mut h_v[i * HIDDEN..(i + 1) * HIDDEN]);
        }
        // Edge features: every atom pair of the two residues, and their types.
        let mut h_f = vec![0.0f32; residues * k * HIDDEN];
        for_each_row(&mut h_f, HIDDEN, |edge, out| {
            let (i, j) = (edge / k, encoded.neighbours[edge]);
            let mut entries: Vec<(u32, f32)> = Vec::with_capacity(1024);
            let mut bins = [0.0f32; RBF];
            for a in (0..14).filter(|a| present[i][*a]) {
                for b in (0..14).filter(|b| present[j][*b]) {
                    rbf(distance(atoms[i][a], atoms[j][b]), &mut bins);
                    for (bin, value) in bins.iter().enumerate() {
                        if *value > 1.0e-9 {
                            entries.push((((a * 14 + b) * RBF + bin) as u32, *value));
                        }
                    }
                }
            }
            entries.push(((14 * 14 * RBF + input.sequence[i]) as u32, 1.0));
            entries.push(((14 * 14 * RBF + 21 + input.sequence[j]) as u32, 1.0));
            let mut embedded = [0.0f32; HIDDEN];
            self.dec_edge.apply_sparse(&entries, &mut embedded);
            self.dec_norm_edges.apply(&mut embedded);
            self.w_f.apply(&embedded, out);
        });
        for layer in &self.decoder {
            let snapshot = h_v.clone();
            layer.update(&mut h_v, k, None, &|i, edge, x| {
                let at = (i * k + edge) * HIDDEN;
                let j = encoded.neighbours[i * k + edge];
                x[..HIDDEN].copy_from_slice(&encoded.h_e[at..at + HIDDEN]);
                x[HIDDEN..2 * HIDDEN].copy_from_slice(&h_f[at..at + HIDDEN]);
                x[2 * HIDDEN..].copy_from_slice(&snapshot[j * HIDDEN..(j + 1) * HIDDEN]);
                true
            });
        }
        let raw = self.w_torsions.apply_rows(&h_v);
        let count = residues * 4 * MIXTURE;
        let mut mixtures = Mixtures {
            mean: vec![0.0; count],
            concentration: vec![0.0; count],
            logits: vec![0.0; count],
        };
        for at in 0..count {
            mixtures.mean[at] = raw[at * 3];
            // softplus with PyTorch's threshold of 20
            let c = raw[at * 3 + 1];
            mixtures.concentration[at] = 0.1 + if c > 20.0 { c } else { c.exp().ln_1p() };
            mixtures.logits[at] = raw[at * 3 + 2];
        }
        mixtures
    }
}

/// Direction of a ligand atom in the residue's backbone frame, as two
/// azimuth components and two elevation components.
fn angle_features(n: P3, ca: P3, c: P3, y: P3) -> [f32; 4] {
    let sub = |a: P3, b: P3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: P3, b: P3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let unit = |a: P3| {
        let length = dot(a, a).sqrt().max(1.0e-12);
        [a[0] / length, a[1] / length, a[2] / length]
    };
    let (v1, v2) = (sub(n, ca), sub(c, ca));
    let e1 = unit(v1);
    let along = dot(e1, v2);
    let e2 = unit([
        v2[0] - e1[0] * along,
        v2[1] - e1[1] * along,
        v2[2] - e1[2] * along,
    ]);
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let d = sub(y, ca);
    let local = [dot(e1, d), dot(e2, d), dot(e3, d)];
    let rxy = (local[0] * local[0] + local[1] * local[1] + 1.0e-8).sqrt();
    let rxyz = dot(local, local).sqrt() + 1.0e-8;
    [local[0] / rxy, local[1] / rxy, rxy / rxyz, local[2] / rxyz]
}
