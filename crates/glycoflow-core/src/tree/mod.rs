//! GlycoFlow-Tree: an autoregressive model of a glycan's internal coordinates along its tree.
//!
//! A conformer is one value per *slot*: for every sugar its ring pucker, the torsions and bridge angle of the linkage to
//! its parent and its own side torsions ([`tables`]). Sugars are placed one at a time, parent before child; the
//! probability of a sugar's slots is conditioned on the topology and on the realised 3D arrangement of the sugars placed
//! before it, and every slot on the slots before it. Every factor is a mixture density (von Mises for a torsion,
//! Gaussian for an angle or a pucker component). The coordinates are rebuilt from a rigid template, the heavy atoms are
//! relaxed ([`relax`]) and, on request, the polar hydrogens put back ([`hydrogens`]).
//!
//! ```ignore
//! let lib = ResidueLibrary::from_json_slice(&library_bytes)?;
//! let model = TreeModel::load(&weights_bytes, &meta_json)?;
//! let built = lib.build("DGalpb1-4DGlcpNAcb1-OH", None)?;
//! let ens = model.sample(&built, 64, 0, &TreeOptions::default())?;
//! let first = ens.conformer(0); // heavy atoms of conformer 0, atom indices in ens.atoms
//! ```
//!
//! This is a port of `glycoflow/tree.py` and `glycoflow/tree_deploy.py`; `docs/TREE.md` describes the file formats and the
//! parity tests.

#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

pub mod draw;
pub mod flank;
pub mod geom;
mod graph;
pub mod hydrogens;
pub mod meta;
mod net;
mod nn;
mod place;
pub mod populations;
pub mod relax;
pub mod tables;

use crate::builder::BuiltGlycan;
use crate::error::{Error, Result};
use crate::geometry::P3;
use crate::topology::Glycan;

pub use flank::{
    link_support, FlankInfo, FlankPlan, FlankTable, LinkReport, LinkSupport, Support,
    FLANK_TABLE_FILE,
};
pub use meta::{ShapeRelax, TreeConfig, TreeConstants, TreeMeta};
pub use net::Encoded;
pub use place::Record;
pub use populations::{
    LinkagePartition, LinkagePopulation, PopulationOptions, Populations, ShapeBasins,
    ShapePopulation,
};
pub use tables::{TreeTables, KIND_ANGLE, KIND_PAD, KIND_PUCK, KIND_TORS};

use net::TreeNet;
use place::{place, Driver, Geometry};

/// Conformers evaluated together (one batch through every matrix product) are at most this many, and at least `MIN_CHUNK`
/// unless the run is smaller. A batch amortises the weights, which come from main memory once per batch (the network is
/// 128 MB): 16 conformers at a time cost about 1.6 times what 128 do. The result does not depend on the partition.
const MAX_CHUNK: usize = 128;
const MIN_CHUNK: usize = 8;
/// Memory the keys and values of the placed sugars may take per batch (bytes).
const CACHE_BUDGET: usize = 64 << 20;

/// Which relaxation the conformers go through (when [`TreeOptions::polish`] is on).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RelaxMode {
    /// the shape-preserving relaxation if the model directory has one (v13: `glycoflow.json` has a `relax` block), else the
    /// legacy one
    #[default]
    Auto,
    /// restraints on the local distances and a van der Waals floor (`tree_deploy.polish`, 300 steps): the relaxation of the
    /// v9 release
    Legacy,
    /// the v13 shape-preserving relaxation (`glycoflow.tree.relax` `SHAPE_PRESERVING`, 600 steps); needs the model's `relax` block
    Shape,
}

/// What to return and which slice of the ensemble.
#[derive(Clone, Debug)]
pub struct TreeOptions {
    /// relax the heavy atoms: restraints on the local distances, every heavy pair three or more bonds apart pushed to a
    /// van der Waals overlap the validity check accepts (see [`relax`])
    pub polish: bool,
    /// relaxation steps; 0 uses the model's setting (300)
    pub polish_steps: usize,
    /// return the polar hydrogens too, each re-placed from its parent's local frame so that no X-H bond changes
    pub hydrogens: bool,
    /// the slice `start .. start + count` of the `n` conformers of the run (several workers may each take a slice of the
    /// same seeded ensemble); `count == 0` means every conformer from `start` on
    pub start: usize,
    pub count: usize,
}

impl Default for TreeOptions {
    fn default() -> Self {
        Self {
            polish: true,
            polish_steps: 0,
            hydrogens: false,
            start: 0,
            count: 0,
        }
    }
}

/// A sampled slice of an ensemble.
#[derive(Clone, Debug)]
pub struct TreeEnsemble {
    /// index of the first conformer and how many there are
    pub start: usize,
    pub count: usize,
    /// the atoms of the built structure each conformer holds coordinates for (heavy atoms, or every atom with hydrogens)
    pub atoms: Vec<usize>,
    /// `count * atoms.len()` coordinates, conformer after conformer
    pub coords: Vec<P3>,
    /// slot values of the unrelaxed conformers, `count * R * V` (see [`TreeTables`])
    pub values: Vec<f32>,
    /// negative log density of every slot value under the mixture the sampler drew it from, `count * R * V` (0 at a padded
    /// slot): `-log_q[i]` is the sum over conformer `i`'s slots. The density is that of the draw before the relaxation, over the
    /// slot values (flat measure in radians and standard units), not of the relaxed Cartesian conformer
    pub slot_nll: Vec<f64>,
    /// log q of every conformer: the log density of its draw under the sampler (nats; `glycoflow.tree.logprob.draw_log_prob`)
    pub log_q: Vec<f64>,
    pub n_sugars: usize,
    pub n_slots: usize,
}

impl TreeEnsemble {
    /// Coordinates of conformer `i` of the slice.
    pub fn conformer(&self, i: usize) -> &[P3] {
        let n = self.atoms.len();
        &self.coords[i * n..(i + 1) * n]
    }
}

/// A glycan prepared for sampling: tables, template and the encoder's output, shared by all its conformers.
pub struct TreeGlycan {
    pub glycan: Glycan,
    pub tables: TreeTables,
    pub tokens: Vec<[u32; 5]>,
    /// the rigid template (centred, f32); with a flanking-angle table, the template after the table
    pub template: Vec<P3>,
    /// what the flanking-angle table did to this glycan: `None` for a model without a table (or a glycan prepared without it)
    pub flank: Option<FlankApplied>,
    pub enc: Encoded,
    /// `query_in(s)` of every sugar [R, dim]
    pub(crate) q0: Vec<f32>,
    /// slot values of the template [R*V]
    pub template_vals: Vec<f32>,
    /// heavy-atom indices
    pub heavy: Vec<usize>,
    pub pairs: relax::RelaxPairs,
    pub h_frames: Vec<hydrogens::HFrame>,
}

/// The flanking-angle table applied to one glycan's template.
#[derive(Clone, Debug)]
pub struct FlankApplied {
    /// one row per glycosidic linkage: the level of the table that gave its angles, and its context
    pub links: Vec<LinkReport>,
    /// the template before the table (centred, f32)
    pub plain_template: Vec<P3>,
}

impl FlankApplied {
    /// Linkages whose angles the table set (the others kept the template's).
    pub fn n_set(&self) -> usize {
        self.links.iter().filter(|l| l.level.is_some()).count()
    }
}

/// A GlycoFlow-Tree model: weights and `glycoflow.json`, and optionally the flanking-angle table of the template.
pub struct TreeModel {
    net: TreeNet,
    meta: TreeMeta,
    flank: Option<FlankTable>,
    relax_mode: RelaxMode,
}

impl TreeModel {
    /// Load from `glycoflow.safetensors` bytes (PyTorch parameter names; F32, F16 or BF16) and the text of `glycoflow.json`.
    pub fn load(weights: &[u8], meta_json: &str) -> Result<Self> {
        let meta = TreeMeta::from_json_str(meta_json)?;
        let net = TreeNet::load(weights, &meta.config, &meta.constants)?;
        Ok(Self {
            net,
            meta,
            flank: None,
            relax_mode: RelaxMode::Auto,
        })
    }

    /// Choose the relaxation of the conformers (default [`RelaxMode::Auto`]). [`RelaxMode::Shape`] fails for a model without the
    /// shape-preserving settings.
    pub fn set_relaxation(&mut self, mode: RelaxMode) -> Result<()> {
        if mode == RelaxMode::Shape && self.meta.relax.is_none() {
            return Err(Error::Invalid(
                "this model has no shape-preserving relaxation (glycoflow.json has no \"relax\" block); export it with the v13 exporter".into(),
            ));
        }
        self.relax_mode = mode;
        Ok(())
    }

    /// The shape-preserving settings if `mode` (resolved: `Auto` is `Shape` when the model has the block) is the shape-preserving
    /// relaxation, else `None` (legacy).
    fn shape_of(&self, mode: RelaxMode) -> Option<&ShapeRelax> {
        match mode {
            RelaxMode::Legacy => None,
            _ => self.meta.relax.as_ref(),
        }
    }

    /// The shape-preserving settings if the model's relaxation is the shape-preserving one, else `None` (legacy).
    pub fn shape_relaxation(&self) -> Option<&ShapeRelax> {
        self.shape_of(self.relax_mode)
    }

    /// Steps of the relaxation `mode` selects when none are requested: the model's setting.
    fn relax_steps_as(&self, requested: usize, mode: RelaxMode) -> usize {
        if requested != 0 {
            requested
        } else {
            self.shape_of(mode)
                .map_or(self.meta.polish.steps, |r| r.steps)
        }
    }

    fn relax_conformer(
        &self,
        g: &TreeGlycan,
        h: &mut [P3],
        steps: usize,
        mode: RelaxMode,
    ) -> Result<()> {
        match self.shape_of(mode) {
            Some(r) => {
                relax::relax_shape(&g.pairs, h, steps, r)?;
            }
            None => {
                relax::relax(&g.pairs, h, steps, &self.meta.polish);
            }
        }
        Ok(())
    }

    /// [`TreeModel::load`] with the text of the model directory's `flank_table.json` (`None`: no table, the plain template,
    /// as before). The table is applied to every glycan's template in [`TreeModel::prepare`].
    pub fn load_with_flank(
        weights: &[u8],
        meta_json: &str,
        flank_json: Option<&str>,
    ) -> Result<Self> {
        let mut m = Self::load(weights, meta_json)?;
        if let Some(text) = flank_json {
            m.flank = Some(FlankTable::from_json_str(text)?);
        }
        Ok(m)
    }

    /// The training support of every linkage of a prepared glycan (`None` without a flanking-angle table, which holds the counts).
    pub fn support(&self, g: &TreeGlycan) -> Option<Vec<LinkSupport>> {
        self.flank
            .as_ref()
            .map(|t| link_support(&g.glycan, &g.tables, t))
    }

    /// Use `table` (or none) for the templates of the glycans prepared from now on.
    pub fn set_flank_table(&mut self, table: Option<FlankTable>) {
        self.flank = table;
    }

    /// The flanking-angle table of the template, if the model has one.
    pub fn flank_table(&self) -> Option<&FlankTable> {
        self.flank.as_ref()
    }

    /// What the model is, for an engine's info call: its size and whether the flanking-angle table is in use.
    pub fn info(&self) -> serde_json::Value {
        serde_json::json!({
            "kind": "tree",
            "parameters": self.n_parameters(),
            "flank_table": self.flank.as_ref().map(|t| t.info()),
            "atom_graph": self.meta.config.atom_graph,
            "residue_tokens": self.meta.config.use_res_tokens,
            "relaxation": match self.shape_relaxation() {
                Some(r) => serde_json::json!({"kind": "shape-preserving", "name": r.name, "steps": r.steps}),
                None => serde_json::json!({"kind": "legacy", "steps": self.meta.polish.steps}),
            },
        })
    }

    pub fn meta(&self) -> &TreeMeta {
        &self.meta
    }

    /// Parameters held (f32 count).
    pub fn n_parameters(&self) -> usize {
        self.net.n_parameters()
    }

    /// Tables, template and the topology encoder's output of a built glycan. The template has the flanking angles of the
    /// model's table, if it has one.
    pub fn prepare(&self, built: &BuiltGlycan) -> Result<TreeGlycan> {
        self.prepare_with(built, self.flank.is_some())
    }

    /// [`TreeModel::prepare`], choosing whether the flanking-angle table is applied (`false`: the plain template, whatever
    /// the model holds; `true` needs a table).
    pub fn prepare_with(&self, built: &BuiltGlycan, use_flank: bool) -> Result<TreeGlycan> {
        let glycan = Glycan::from_builds(std::slice::from_ref(built))?;
        let vocab = &self.meta.vocab;
        let tables =
            TreeTables::with_chiral_volume(&glycan, vocab, self.meta.constants.chiral_min_volume)?;
        let tokens = glycan.tokens(vocab);
        let mut template = glycan.templates[0].clone();
        let flank = match (&self.flank, use_flank) {
            (Some(table), true) => {
                let plan = FlankPlan::new(&glycan, &tables, table)?;
                let plain_template = template.clone();
                template = plan.apply_f32(&tables, &plain_template);
                Some(FlankApplied {
                    links: plan.report().to_vec(),
                    plain_template,
                })
            }
            (None, true) => {
                return Err(Error::Invalid(
                    "this model has no flanking-angle table (load it with load_with_flank)".into(),
                ))
            }
            _ => None,
        };
        let t = &tables;
        let enc = self.net.encode(&tokens, t);
        let ds = self.meta.config.dim;
        let q0 = {
            let n = self.net.query_in_ln.apply(&enc.s, t.n_sugars);
            self.net.query_in.apply(&n, t.n_sugars)
        };
        debug_assert_eq!(q0.len(), t.n_sugars * ds);
        let template_vals = geom::slot_values(t, &self.meta.constants, &template);
        let heavy: Vec<usize> = (0..glycan.n_atoms())
            .filter(|&a| glycan.elements[a] != "H")
            .collect();
        let mut pairs = relax::RelaxPairs::new(
            &glycan.topology,
            &glycan.res_ids,
            &glycan.elements,
            &heavy,
            &self.meta.polish,
        );
        if let Some(r) = &self.meta.relax {
            pairs = pairs.with_shape(
                &glycan.topology,
                &glycan.res_ids,
                &glycan.elements,
                &glycan.bonds,
                &heavy,
                r,
            );
        }
        let h_frames = hydrogens::hydrogen_frames(&glycan.elements, &glycan.bonds);
        Ok(TreeGlycan {
            glycan,
            tables,
            tokens,
            template,
            flank,
            enc,
            q0,
            template_vals,
            heavy,
            pairs,
            h_frames,
        })
    }

    /// `n` conformers of a built glycan (`opts.start`/`opts.count` select a slice of them): the whole path from a
    /// sequence to coordinates. Conformer `i` is drawn from its own random stream (`seed`, `i`), so the result does not
    /// depend on how the ensemble is split over calls or workers.
    pub fn sample(
        &self,
        built: &BuiltGlycan,
        n: usize,
        seed: u64,
        opts: &TreeOptions,
    ) -> Result<TreeEnsemble> {
        let g = self.prepare(built)?;
        self.sample_prepared(&g, n, seed, opts)
    }

    /// [`TreeModel::sample`] for a glycan already prepared with [`TreeModel::prepare`].
    pub fn sample_prepared(
        &self,
        g: &TreeGlycan,
        n: usize,
        seed: u64,
        opts: &TreeOptions,
    ) -> Result<TreeEnsemble> {
        self.check_pairs(g)?;
        let count = if opts.count == 0 {
            n.saturating_sub(opts.start)
        } else {
            opts.count
        };
        if count == 0 || opts.start + count > n {
            return Err(Error::Invalid(format!(
                "sample range {}..{} is outside a run of {n}",
                opts.start,
                opts.start + count
            )));
        }
        let chunk = self.chunk_size(g, count);
        let starts: Vec<usize> = (opts.start..opts.start + count).step_by(chunk).collect();
        let run = |s: &usize| -> Vec<Row> {
            let m = chunk.min(opts.start + count - s);
            self.chunk(g, seed, *s, m, opts)
        };
        #[cfg(feature = "parallel")]
        let parts: Vec<Vec<Row>> = {
            use rayon::prelude::*;
            starts.par_iter().map(run).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let parts: Vec<Vec<Row>> = starts.iter().map(run).collect();
        let atoms: Vec<usize> = if opts.hydrogens {
            (0..g.glycan.n_atoms()).collect()
        } else {
            g.heavy.clone()
        };
        let mut coords = Vec::with_capacity(count * atoms.len());
        let mut values = Vec::with_capacity(count * g.tables.n_sugars * g.tables.n_slots);
        let mut slot_nll = Vec::with_capacity(count * g.tables.n_sugars * g.tables.n_slots);
        let mut log_q = Vec::with_capacity(count);
        for row in parts.into_iter().flatten() {
            coords.extend(row.coords);
            values.extend(row.values);
            log_q.push(-row.slot_nll.iter().sum::<f64>());
            slot_nll.extend(row.slot_nll);
        }
        Ok(TreeEnsemble {
            start: opts.start,
            count,
            atoms,
            coords,
            values,
            slot_nll,
            log_q,
            n_sugars: g.tables.n_sugars,
            n_slots: g.tables.n_slots,
        })
    }

    /// Conformers per batch: the run is split over the threads that will work on it, in batches of 16 to 64, fewer when
    /// the glycan is so large that the keys and values of a batch would take too much memory.
    fn chunk_size(&self, g: &TreeGlycan, count: usize) -> usize {
        #[cfg(feature = "parallel")]
        let threads = rayon::current_num_threads().max(1);
        #[cfg(not(feature = "parallel"))]
        let threads = 1;
        let cfg = &self.meta.config;
        let per_conformer = 4 * cfg.dec_depth * (g.tables.n_sugars + 1) * cfg.dim * 4;
        let by_memory = (CACHE_BUDGET / per_conformer.max(1)).max(1);
        count
            .div_ceil(threads)
            .clamp(MIN_CHUNK, MAX_CHUNK)
            .min(by_memory)
    }

    /// Conformers `first .. first + m` of the run, as rows.
    fn chunk(
        &self,
        g: &TreeGlycan,
        seed: u64,
        first: usize,
        m: usize,
        opts: &TreeOptions,
    ) -> Vec<Row> {
        let t = &g.tables;
        let (r, nv, n) = (t.n_sugars, t.n_slots, t.n_atoms);
        let mut rngs: Vec<_> = (0..m)
            .map(|i| draw::conformer_stream(seed, (first + i) as u64))
            .collect();
        let mut xs = Vec::new();
        let mut nll = vec![0f64; m * r * nv];
        let vals = place(
            &self.net,
            g,
            &t.order,
            m,
            Geometry::Rebuilt,
            Driver::Sample(&mut rngs),
            None,
            Some(&mut xs),
            Some(&mut nll),
            None,
        );
        let steps = self.relax_steps_as(opts.polish_steps, self.relax_mode);
        (0..m)
            .map(|i| {
                let x = &xs[i * n..(i + 1) * n];
                let mut y: Vec<P3> = x.to_vec();
                if opts.polish {
                    let mut h: Vec<P3> = g.heavy.iter().map(|&a| x[a]).collect();
                    self.relax_conformer(g, &mut h, steps, self.relax_mode)
                        .expect("the relaxation of the model is valid for its glycans");
                    for (k, &a) in g.heavy.iter().enumerate() {
                        y[a] = h[k];
                    }
                }
                let coords = if opts.hydrogens {
                    hydrogens::place_hydrogens(x, &mut y, &g.h_frames);
                    y
                } else {
                    g.heavy.iter().map(|&a| y[a]).collect()
                };
                Row {
                    coords,
                    values: vals[i * r * nv..(i + 1) * r * nv].to_vec(),
                    slot_nll: nll[i * r * nv..(i + 1) * r * nv].to_vec(),
                }
            })
            .collect()
    }

    // -- hooks for the parity tests and for tools -------------------------------------------------------------------

    /// Mixture parameters of a teacher-forced pass: the geometry `x` [B*N] and the slot values `vals` [B*R*V] are given,
    /// the sugars are visited in `order`. The record holds the logits of the head each slot's kind uses.
    pub fn forward_given(&self, g: &TreeGlycan, order: &[usize], x: &[P3], vals: &[f32]) -> Record {
        let t = &g.tables;
        let b = x.len() / t.n_atoms;
        let mut rec = self.new_record(g, b);
        place(
            &self.net,
            g,
            order,
            b,
            Geometry::Fixed(x),
            Driver::Given(vals),
            Some(&mut rec),
            None,
            None,
            None,
        );
        rec
    }

    /// Replay a run: the values are given, the coordinates rebuilt as in sampling. Returns the record and the final
    /// coordinates [B*N].
    pub fn replay(&self, g: &TreeGlycan, order: &[usize], vals: &[f32]) -> (Record, Vec<P3>) {
        let t = &g.tables;
        let b = vals.len() / (t.n_sugars * t.n_slots);
        let mut rec = self.new_record(g, b);
        let mut x = Vec::new();
        place(
            &self.net,
            g,
            order,
            b,
            Geometry::Rebuilt,
            Driver::Given(vals),
            Some(&mut rec),
            Some(&mut x),
            None,
            None,
        );
        (rec, x)
    }

    /// The negative log density of every slot value of `vals` [B*R*V] under the model, the sugars placed in `order` and the
    /// geometry rebuilt from the values placed so far (the density of a draw of the sampler: `glycoflow.tree.logprob.draw_log_prob`;
    /// the order of the sampler is `g.tables.order`). Returns the per-slot values [B*R*V] (0 at a padded slot); `-sum` over a
    /// conformer's slots is its log q. Fails unless `vals` holds whole conformers of this glycan and `order` places every sugar
    /// after its parent.
    pub fn slot_nll(&self, g: &TreeGlycan, order: &[usize], vals: &[f32]) -> Result<Vec<f64>> {
        let t = &g.tables;
        let row = t.n_sugars * t.n_slots;
        if row == 0 || vals.len() % row != 0 {
            return Err(Error::Invalid(format!(
                "slot_nll: {} values are not whole conformers of {} sugars x {} slots",
                vals.len(),
                t.n_sugars,
                t.n_slots
            )));
        }
        let mut rank = vec![usize::MAX; t.n_sugars];
        for (p, &s) in order.iter().enumerate() {
            if s >= t.n_sugars || rank[s] != usize::MAX {
                return Err(Error::Invalid(
                    "slot_nll: the placement order is not a permutation of the sugars".into(),
                ));
            }
            rank[s] = p;
        }
        if order.len() != t.n_sugars
            || (0..t.n_sugars).any(|s| t.parent[s] != s && rank[t.parent[s]] >= rank[s])
        {
            return Err(Error::Invalid(
                "slot_nll: the placement order must place every sugar after its parent".into(),
            ));
        }
        if vals.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("slot_nll: non-finite slot values".into()));
        }
        if vals.is_empty() {
            return Ok(Vec::new());
        }
        let b = vals.len() / row;
        let mut nll = vec![0f64; vals.len()];
        place(
            &self.net,
            g,
            order,
            b,
            Geometry::Rebuilt,
            Driver::Given(vals),
            None,
            None,
            Some(&mut nll),
            None,
        );
        Ok(nll)
    }

    fn new_record(&self, g: &TreeGlycan, b: usize) -> Record {
        let t = &g.tables;
        let m = self.meta.config.mixtures;
        Record {
            circ: vec![0.0; b * t.n_sugars * t.n_slots * 4 * m],
            real: vec![0.0; b * t.n_sugars * t.n_slots * 3 * m],
        }
    }

    /// Slot values [R*V] of one conformer (`tree.slot_values`).
    pub fn slot_values(&self, g: &TreeGlycan, x: &[P3]) -> Vec<f32> {
        geom::slot_values(&g.tables, &self.meta.constants, x)
    }

    /// The template with the given slot values (`tree.rebuild`).
    pub fn rebuild(&self, g: &TreeGlycan, vals: &[f32]) -> Vec<P3> {
        geom::rebuild(&g.tables, &self.meta.constants, &g.template, vals)
    }

    /// Pair features of the sugars of one conformer [R*R*52] (`tree.geo_features`).
    pub fn geo_features(&self, g: &TreeGlycan, x: &[P3]) -> Vec<f32> {
        geom::geo_features(&g.tables, &self.meta.constants, x)
    }

    /// Relax the heavy atoms of one conformer in place (`x` holds every atom) with the model's relaxation ([`RelaxMode`]) for exactly
    /// `steps` steps (the default number of the relaxation in use is [`TreeModel::relax_steps`]).
    pub fn relax(&self, g: &TreeGlycan, x: &mut [P3], steps: usize) {
        self.relax_as(g, x, steps, self.relax_mode)
            .expect("the model's own relaxation mode is valid");
    }

    /// [`TreeModel::relax`] with a chosen relaxation (the parity tests of the legacy and the shape-preserving one share a model); fails
    /// for [`RelaxMode::Shape`] on a model without the shape-preserving settings.
    pub fn relax_as(
        &self,
        g: &TreeGlycan,
        x: &mut [P3],
        steps: usize,
        mode: RelaxMode,
    ) -> Result<()> {
        if mode == RelaxMode::Shape && self.meta.relax.is_none() {
            return Err(Error::Invalid(
                "this model has no shape-preserving relaxation (glycoflow.json has no \"relax\" block)".into(),
            ));
        }
        if x.len() != g.tables.n_atoms {
            return Err(Error::Invalid(format!(
                "relax: {} atoms given, {} expected",
                x.len(),
                g.tables.n_atoms
            )));
        }
        if mode == RelaxMode::Shape || mode == RelaxMode::Auto {
            if let Some(r) = self.shape_of(mode) {
                if g.pairs.shape.as_ref().map(|sp| sp.key) != Some(r.pair_key()) {
                    return Err(Error::Invalid(
                        "this glycan was prepared for other relaxation settings".into(),
                    ));
                }
            }
        }
        let mut h: Vec<P3> = g.heavy.iter().map(|&a| x[a]).collect();
        self.relax_conformer(g, &mut h, steps, mode)?;
        for (k, &a) in g.heavy.iter().enumerate() {
            x[a] = h[k];
        }
        Ok(())
    }

    /// Steps of the relaxation `mode` selects when none are asked for: the model's setting (300 legacy, 600 shape-preserving).
    pub fn relax_steps(&self, mode: RelaxMode) -> Result<usize> {
        if mode == RelaxMode::Shape && self.meta.relax.is_none() {
            return Err(Error::Invalid(
                "this model has no shape-preserving relaxation".into(),
            ));
        }
        Ok(self.relax_steps_as(0, mode))
    }

    /// Fails unless the pair lists of `g` fit the relaxation the model will run (a glycan prepared by another model instance with other
    /// contact settings would not).
    fn check_pairs(&self, g: &TreeGlycan) -> Result<()> {
        if let Some(r) = self.shape_relaxation() {
            match &g.pairs.shape {
                Some(sp) if sp.key == r.pair_key() => {}
                _ => {
                    return Err(Error::Invalid(
                        "this glycan was prepared for other relaxation settings: prepare it again with this model".into(),
                    ))
                }
            }
        }
        Ok(())
    }
}

struct Row {
    coords: Vec<P3>,
    values: Vec<f32>,
    slot_nll: Vec<f64>,
}
