//! The placement loop: sugars are placed one at a time, each from its context (the topology and the realised 3D
//! arrangement of the sugars placed before it) and each slot of a sugar from the slots before it
//! (`tree.sample` / `TreeNet.decode` / `TreeNet.slot_params`).
//!
//! The Python reference recomputes the whole decoder for every sugar. Here the content stream and the query stream keep
//! the keys and values of the placed sugars (what a placed sugar contributes never changes), so a step computes one
//! content token and one query token per conformer. The same loop serves three uses:
//!
//! * sampling: values are drawn from the mixture parameters, the coordinates rebuilt after every sugar;
//! * replay: the values are given (a recorded run), the coordinates rebuilt;
//! * teacher forcing: the values and the coordinates are given, so the mixture parameters of a Python forward pass can
//!   be compared.

use super::draw::{draw_circ, draw_real, nll_circ, nll_real};
use super::geom::{geo_pair, rebuild, ring_frame, RingFrame};
use super::net::TreeNet;
use super::nn::{attend_one, silu, Ln};
use super::tables::{TreeTables, KIND_ANGLE, KIND_PAD, KIND_PUCK, KIND_TORS};
use super::TreeGlycan;
use crate::geometry::P3;
use crate::rng::SplitMix64;

/// Where the geometry the decoder looks at comes from.
pub(crate) enum Geometry<'a> {
    /// rebuilt from the values placed so far (sampling and replay)
    Rebuilt,
    /// given, one conformer after another [B*N] (teacher forcing)
    Fixed(&'a [P3]),
}

/// Where the values of the slots come from.
pub(crate) enum Driver<'a> {
    /// drawn from the mixture, with one random stream per conformer
    Sample(&'a mut [SplitMix64]),
    /// given [B*R*V]
    Given(&'a [f32]),
}

/// Mixture parameters (logits) of every slot that was sampled, for the head its kind uses.
pub struct Record {
    /// [B, R, V, 4M], zero for a slot that is not a torsion
    pub circ: Vec<f32>,
    /// [B, R, V, 3M], zero for a torsion or a padded slot
    pub real: Vec<f32>,
}

/// 7 features of a slot value (`tree.value_features`).
fn value_features(kind: u8, v: f32, out: &mut [f32]) {
    out.fill(0.0);
    match kind {
        KIND_TORS => {
            out[0] = v.sin();
            out[1] = v.cos();
            out[2] = (2.0 * v).sin();
            out[3] = (2.0 * v).cos();
            out[4] = (3.0 * v).sin();
            out[5] = (3.0 * v).cos();
        }
        KIND_ANGLE | KIND_PUCK => out[6] = (v / 3.0).clamp(-3.0, 3.0),
        _ => {}
    }
}

fn add_into(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// `m` rows of `x[m, d]` through a Linear and write the rows' layer norm first.
fn ln_lin(ln: &Ln, lin: &super::nn::Lin, x: &[f32], m: usize) -> Vec<f32> {
    lin.apply(&ln.apply(x, m), m)
}

impl TreeNet {
    /// Embedding of a slot with its value, rows `[m, slot_dim]` (zero for a padded slot).
    fn slot_embed(&self, kind: u8, vals: &[f32], slot_id: &[f32], m: usize) -> Vec<f32> {
        let dh = self.cfg.slot_dim;
        if kind == KIND_PAD {
            return vec![0f32; m * dh];
        }
        let mut feat = vec![0f32; m * 7];
        for (i, v) in vals.iter().enumerate().take(m) {
            value_features(kind, *v, &mut feat[i * 7..(i + 1) * 7]);
        }
        let mut h = self.val_in.apply(&feat, m);
        for row in h.chunks_mut(dh) {
            add_into(row, slot_id);
        }
        let mut h = self.val_mlp0.apply(&h, m);
        silu(&mut h);
        self.val_mlp2.apply(&h, m)
    }
}

/// Place the sugars of `g` in `order` for `b` conformers and return the slot values [B*R*V].
///
/// `order` lists the sugars so that every sugar comes after its parent. `rec` receives the mixture parameters of every
/// slot the loop visits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place(
    net: &TreeNet,
    g: &TreeGlycan,
    order: &[usize],
    b: usize,
    geometry: Geometry<'_>,
    mut driver: Driver<'_>,
    mut rec: Option<&mut Record>,
    mut final_x: Option<&mut Vec<P3>>,
    mut slot_nll: Option<&mut Vec<f64>>,
    mut ctx_out: Option<&mut Vec<f32>>,
) -> Vec<f32> {
    let t: &TreeTables = &g.tables;
    let cfg = &net.cfg;
    let (ds, dz, dh, hh) = (cfg.dim, cfg.pair_dim, cfg.slot_dim, cfg.heads);
    let (nl, mm) = (cfg.dec_depth, cfg.mixtures);
    let lh = nl * hh;
    let (r, nv, n) = (t.n_sugars, t.n_slots, t.n_atoms);
    let consts = &net.consts;
    let enc = &g.enc;
    let rank: Vec<usize> = {
        let mut rk = vec![0; r];
        for (p, &s) in order.iter().enumerate() {
            rk[s] = p;
        }
        rk
    };
    debug_assert!(order
        .iter()
        .all(|&s| s == t.parent[s] || rank[t.parent[s]] < rank[s]));

    let mut vals: Vec<f32> = (0..b)
        .flat_map(|_| g.template_vals.iter().copied())
        .collect();
    let mut xs: Vec<P3> = match &geometry {
        Geometry::Rebuilt => (0..b).flat_map(|_| g.template.iter().copied()).collect(),
        Geometry::Fixed(x) => x.to_vec(),
    };
    // keys and values of the placed sugars, per layer: [B][R][D] (content stream, self attention) and
    // [B][1 + R][D] (what the query stream attends to; entry 0 is the start token)
    let mut kc = vec![vec![0f32; b * r * ds]; nl];
    let mut vc = vec![vec![0f32; b * r * ds]; nl];
    let mut kq = vec![vec![0f32; b * (r + 1) * ds]; nl];
    let mut vq = vec![vec![0f32; b * (r + 1) * ds]; nl];
    for l in 0..nl {
        for bi in 0..b {
            kq[l][bi * (r + 1) * ds..bi * (r + 1) * ds + ds].copy_from_slice(&net.bos_k[l]);
            vq[l][bi * (r + 1) * ds..bi * (r + 1) * ds + ds].copy_from_slice(&net.bos_v[l]);
        }
    }
    // sum over the slots of a placed sugar of their embeddings, per conformer
    let mut semb_sum = vec![0f32; b * r * dh];
    let mut frames: Vec<RingFrame> = Vec::new();
    let mut scores = vec![0f32; r.max(nv) + 2];
    let mut geo = vec![0f32; consts.geo_dim];

    let refresh_frames = |xs: &[P3], frames: &mut Vec<RingFrame>| {
        frames.clear();
        for bi in 0..b {
            for ring in &t.rings {
                frames.push(ring_frame(&xs[bi * n..(bi + 1) * n], ring));
            }
        }
    };

    for step in 0..r {
        let k = order[step];
        if matches!(geometry, Geometry::Fixed(_)) && step == 0 {
            refresh_frames(&xs, &mut frames);
        }
        // ---- the content token of the sugar placed last: it sees the sugars placed before it and itself -------------
        if step >= 1 {
            let p = step - 1;
            let i = order[p];
            let len = p + 1;
            // input: the sugar's token and its slots' embeddings
            let mut h = net.content_in.apply(
                &(0..b)
                    .flat_map(|bi| {
                        semb_sum[(bi * r + i) * dh..(bi * r + i + 1) * dh]
                            .iter()
                            .copied()
                    })
                    .collect::<Vec<_>>(),
                b,
            );
            for row in h.chunks_mut(ds) {
                add_into(row, &enc.s[i * ds..(i + 1) * ds]);
            }
            // attention biases from the pair track and the geometry: [B*len, L*H]
            let mut zrows = vec![0f32; b * len * consts.geo_dim];
            for bi in 0..b {
                for (jp, &j) in order[..len].iter().enumerate() {
                    let o = (bi * len + jp) * consts.geo_dim;
                    geo_pair(
                        &frames[bi * r + i],
                        &frames[bi * r + j],
                        &consts.rbf_dist,
                        &net.rbf_dist_centers,
                        &consts.rbf_dmin,
                        &net.rbf_dmin_centers,
                        &mut geo,
                    );
                    zrows[o..o + consts.geo_dim].copy_from_slice(&geo);
                }
            }
            let bc = pair_bias(
                net,
                true,
                &zrows[..b * len * consts.geo_dim],
                enc,
                i,
                &order[..len],
                b,
                dz,
            );
            let mut o = vec![0f32; b * ds];
            for l in 0..nl {
                let blk = &net.content[l];
                let nq = blk.nq.apply(&h, b);
                let q = blk.q.apply(&nq, b);
                let kv = blk.kv.apply(&nq, b);
                for bi in 0..b {
                    let at = (bi * r + p) * ds;
                    kc[l][at..at + ds].copy_from_slice(&kv[bi * 2 * ds..bi * 2 * ds + ds]);
                    vc[l][at..at + ds].copy_from_slice(&kv[bi * 2 * ds + ds..(bi + 1) * 2 * ds]);
                }
                for bi in 0..b {
                    let bias = |hd: usize, j: usize| bc[(bi * len + j) * lh + l * hh + hd];
                    attend_one(
                        &q[bi * ds..(bi + 1) * ds],
                        &kc[l][bi * r * ds..],
                        &vc[l][bi * r * ds..],
                        ds,
                        len,
                        hh,
                        Some(&bias),
                        &mut scores,
                        &mut o[bi * ds..(bi + 1) * ds],
                    );
                }
                blk.finish(&mut h, &o, b);
                // what the query stream reads of this token at layer l
                let qb = &net.query[l];
                let kvq = qb.kv.apply(&qb.nk.apply(&h, b), b);
                for bi in 0..b {
                    let at = (bi * (r + 1) + 1 + p) * ds;
                    kq[l][at..at + ds].copy_from_slice(&kvq[bi * 2 * ds..bi * 2 * ds + ds]);
                    vq[l][at..at + ds].copy_from_slice(&kvq[bi * 2 * ds + ds..(bi + 1) * 2 * ds]);
                }
            }
        }
        // ---- the query token of the sugar being placed: it sees the sugars placed before it and the start token ---
        let mut gq: Vec<f32> = (0..b)
            .flat_map(|_| g.q0[k * ds..(k + 1) * ds].iter().copied())
            .collect();
        {
            let len = step; // placed sugars
            let kb = t.parent[k];
            let mut zrows = vec![0f32; b * len.max(1) * consts.geo_dim];
            for bi in 0..b {
                for (jp, &j) in order[..len].iter().enumerate() {
                    geo_pair(
                        &frames[bi * r + kb],
                        &frames[bi * r + j],
                        &consts.rbf_dist,
                        &net.rbf_dist_centers,
                        &consts.rbf_dmin,
                        &net.rbf_dmin_centers,
                        &mut geo,
                    );
                    let o = (bi * len + jp) * consts.geo_dim;
                    zrows[o..o + consts.geo_dim].copy_from_slice(&geo);
                }
            }
            let bq = if len > 0 {
                pair_bias(
                    net,
                    false,
                    &zrows[..b * len * consts.geo_dim],
                    enc,
                    k,
                    &order[..len],
                    b,
                    dz,
                )
            } else {
                Vec::new()
            };
            let mut o = vec![0f32; b * ds];
            for l in 0..nl {
                let blk = &net.query[l];
                let nq = blk.nq.apply(&gq, b);
                let q = blk.q.apply(&nq, b);
                for bi in 0..b {
                    let bias = |hd: usize, j: usize| {
                        if j == 0 {
                            0.0
                        } else {
                            bq[(bi * len + j - 1) * lh + l * hh + hd]
                        }
                    };
                    attend_one(
                        &q[bi * ds..(bi + 1) * ds],
                        &kq[l][bi * (r + 1) * ds..],
                        &vq[l][bi * (r + 1) * ds..],
                        ds,
                        len + 1,
                        hh,
                        Some(&bias),
                        &mut scores,
                        &mut o[bi * ds..(bi + 1) * ds],
                    );
                }
                blk.finish(&mut gq, &o, b);
            }
        }
        // ---- the slots of the sugar, one after the other ------------------------------------------------------------
        let cg = ln_lin(&net.ctx_ln, &net.ctx, &gq, b);
        if let Some(c) = ctx_out.as_deref_mut() {
            for bi in 0..b {
                c[(bi * r + k) * dh..(bi * r + k + 1) * dh]
                    .copy_from_slice(&cg[bi * dh..(bi + 1) * dh]);
            }
        }
        let used = t.used[k];
        let ns = net.slot_blocks.len();
        let sh = net.consts.head_dim_slots;
        // keys / values of the slot tokens per block: [B][V][dh]
        let mut ks = vec![vec![0f32; b * nv * dh]; ns];
        let mut vs = vec![vec![0f32; b * nv * dh]; ns];
        let mut prev = vec![0f32; b * dh];
        let mut new_vals = vec![0f32; b * nv];
        let mut oo = vec![0f32; b * dh];
        for v in 0..used {
            let kind = t.slot_kind[k * nv + v];
            let sid = &enc.slot_id[(k * nv + v) * dh..(k * nv + v + 1) * dh];
            let mut x = cg.clone();
            for bi in 0..b {
                add_into(&mut x[bi * dh..(bi + 1) * dh], sid);
                add_into(
                    &mut x[bi * dh..(bi + 1) * dh],
                    &prev[bi * dh..(bi + 1) * dh],
                );
            }
            for (s, blk) in net.slot_blocks.iter().enumerate() {
                let nq = blk.nq.apply(&x, b);
                let q = blk.q.apply(&nq, b);
                let kv = blk.kv.apply(&nq, b);
                for bi in 0..b {
                    let at = (bi * nv + v) * dh;
                    ks[s][at..at + dh].copy_from_slice(&kv[bi * 2 * dh..bi * 2 * dh + dh]);
                    vs[s][at..at + dh].copy_from_slice(&kv[bi * 2 * dh + dh..(bi + 1) * 2 * dh]);
                    attend_one(
                        &q[bi * dh..(bi + 1) * dh],
                        &ks[s][bi * nv * dh..],
                        &vs[s][bi * nv * dh..],
                        dh,
                        v + 1,
                        sh,
                        None,
                        &mut scores,
                        &mut oo[bi * dh..(bi + 1) * dh],
                    );
                }
                blk.finish(&mut x, &oo, b);
            }
            if kind == KIND_PAD {
                prev.fill(0.0);
                continue;
            }
            let xn = net.slot_norm.apply(&x, b);
            let circ = kind == KIND_TORS;
            let logits = if circ {
                net.out_circ.apply(&xn, b)
            } else {
                net.out_real.apply(&xn, b)
            };
            let w = logits.len() / b;
            let mut chosen = vec![0f32; b];
            for bi in 0..b {
                let lg = &logits[bi * w..(bi + 1) * w];
                chosen[bi] = match &mut driver {
                    Driver::Sample(rngs) => {
                        if circ {
                            draw_circ(lg, mm, consts.kappa_clamp, &mut rngs[bi])
                        } else {
                            draw_real(lg, mm, consts.log_scale_clamp, &mut rngs[bi])
                        }
                    }
                    Driver::Given(v_in) => v_in[(bi * r + k) * nv + v],
                };
                new_vals[bi * nv + v] = chosen[bi];
                if let Some(nl) = slot_nll.as_deref_mut() {
                    nl[(bi * r + k) * nv + v] = if circ {
                        nll_circ(lg, mm, consts.kappa_clamp, chosen[bi])
                    } else {
                        nll_real(lg, mm, consts.log_scale_clamp, chosen[bi])
                    };
                }
                if let Some(rc) = rec.as_deref_mut() {
                    if circ {
                        rc.circ[((bi * r + k) * nv + v) * 4 * mm
                            ..((bi * r + k) * nv + v + 1) * 4 * mm]
                            .copy_from_slice(lg);
                    } else {
                        rc.real[((bi * r + k) * nv + v) * 3 * mm
                            ..((bi * r + k) * nv + v + 1) * 3 * mm]
                            .copy_from_slice(lg);
                    }
                }
            }
            let semb = net.slot_embed(kind, &chosen, sid, b);
            for bi in 0..b {
                add_into(
                    &mut semb_sum[(bi * r + k) * dh..(bi * r + k + 1) * dh],
                    &semb[bi * dh..(bi + 1) * dh],
                );
            }
            prev = semb;
        }
        for bi in 0..b {
            vals[(bi * r + k) * nv..(bi * r + k + 1) * nv]
                .copy_from_slice(&new_vals[bi * nv..(bi + 1) * nv]);
        }
        if matches!(geometry, Geometry::Rebuilt) && step + 1 < r {
            for bi in 0..b {
                let x = rebuild(
                    t,
                    consts,
                    &g.template,
                    &vals[bi * r * nv..(bi + 1) * r * nv],
                );
                xs[bi * n..(bi + 1) * n].copy_from_slice(&x);
            }
            refresh_frames(&xs, &mut frames);
        }
    }
    if let (Geometry::Rebuilt, Some(out)) = (&geometry, final_x.as_mut()) {
        out.clear();
        for bi in 0..b {
            out.extend(rebuild(
                t,
                consts,
                &g.template,
                &vals[bi * r * nv..(bi + 1) * r * nv],
            ));
        }
    }
    vals
}

/// Attention biases of the pair track for one sugar against `js` (placed sugars): `zrows[B*len, geo_dim]` are the
/// geometry features of the pairs; the result is `[B*len, L*H]` (`norm_zc/zq(z + geo_c/q(geo))` through `bias_c/q`).
#[allow(clippy::too_many_arguments)]
fn pair_bias(
    net: &TreeNet,
    content: bool,
    zrows: &[f32],
    enc: &super::net::Encoded,
    i: usize,
    js: &[usize],
    b: usize,
    dz: usize,
) -> Vec<f32> {
    let len = js.len();
    let m = b * len;
    let (l0, l2, ln, lin) = if content {
        (&net.geo_c0, &net.geo_c2, &net.norm_zc, &net.bias_c)
    } else {
        (&net.geo_q0, &net.geo_q2, &net.norm_zq, &net.bias_q)
    };
    let mut h = l0.apply(zrows, m);
    silu(&mut h);
    let mut z = l2.apply(&h, m);
    let r = enc.s.len() / net.cfg.dim;
    for bi in 0..b {
        for (jp, &j) in js.iter().enumerate() {
            let row = &mut z[(bi * len + jp) * dz..(bi * len + jp + 1) * dz];
            add_into(row, &enc.z[(i * r + j) * dz..(i * r + j + 1) * dz]);
        }
    }
    lin.apply(&ln.apply(&z, m), m)
}

/// The slots of one sugar for `rows` rows that share nothing but the model: each row has its decoder context `cg` (`ctx.1(ctx.0(g))`,
/// `[rows, slot_dim]`, what [`place`] computes before a sugar's slots) and the values `given` `[rows, V]` of the slots before
/// `first_v`; the slots `first_v ..= last_v - 1` are drawn from the model (`rngs`, one stream per row) after the given ones, and the
/// head of slot `last_v` is returned as it stands after them. This is the conditional of a linkage's own slots given everything the
/// draw placed before them, which the nested Rao-Blackwell estimator of the linkage states re-draws.
///
/// Returns (the values of slots `0 ..= last_v - 1` of every row `[rows, V]`, the circular head's logits at slot `last_v`
/// `[rows, 4M]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn slot_chain(
    net: &TreeNet,
    g: &TreeGlycan,
    k: usize,
    cg: &[f32],
    given: &[f32],
    rows: usize,
    first_v: usize,
    last_v: usize,
    rngs: &mut [SplitMix64],
) -> (Vec<f32>, Vec<f32>) {
    let t = &g.tables;
    let cfg = &net.cfg;
    let (dh, mm) = (cfg.slot_dim, cfg.mixtures);
    let nv = t.n_slots;
    let consts = &net.consts;
    let ns = net.slot_blocks.len();
    let sh = consts.head_dim_slots;
    let enc = &g.enc;
    if rows == 0 {
        return (Vec::new(), Vec::new());
    }
    assert!(
        k < t.n_sugars
            && first_v <= last_v
            && last_v < nv
            && t.slot_kind[k * nv + last_v] == KIND_TORS
            && cg.len() == rows * dh
            && given.len() == rows * nv
            && rngs.len() == rows,
        "slot_chain: the sugar, the slots or the rows do not fit the glycan"
    );
    let mut ks = vec![vec![0f32; rows * nv * dh]; ns];
    let mut vs = vec![vec![0f32; rows * nv * dh]; ns];
    let mut prev = vec![0f32; rows * dh];
    let mut values = vec![0f32; rows * nv];
    let mut scores = vec![0f32; nv + 2];
    let mut oo = vec![0f32; rows * dh];
    for v in 0..=last_v {
        let kind = t.slot_kind[k * nv + v];
        let sid = &enc.slot_id[(k * nv + v) * dh..(k * nv + v + 1) * dh];
        let mut x = cg.to_vec();
        for bi in 0..rows {
            add_into(&mut x[bi * dh..(bi + 1) * dh], sid);
            add_into(
                &mut x[bi * dh..(bi + 1) * dh],
                &prev[bi * dh..(bi + 1) * dh],
            );
        }
        for (s, blk) in net.slot_blocks.iter().enumerate() {
            let nq = blk.nq.apply(&x, rows);
            let q = blk.q.apply(&nq, rows);
            let kv = blk.kv.apply(&nq, rows);
            for bi in 0..rows {
                let at = (bi * nv + v) * dh;
                ks[s][at..at + dh].copy_from_slice(&kv[bi * 2 * dh..bi * 2 * dh + dh]);
                vs[s][at..at + dh].copy_from_slice(&kv[bi * 2 * dh + dh..(bi + 1) * 2 * dh]);
                attend_one(
                    &q[bi * dh..(bi + 1) * dh],
                    &ks[s][bi * nv * dh..],
                    &vs[s][bi * nv * dh..],
                    dh,
                    v + 1,
                    sh,
                    None,
                    &mut scores,
                    &mut oo[bi * dh..(bi + 1) * dh],
                );
            }
            blk.finish(&mut x, &oo, rows);
        }
        if kind == KIND_PAD {
            prev.fill(0.0);
            continue;
        }
        let xn = net.slot_norm.apply(&x, rows);
        if v == last_v {
            return (values, net.out_circ.apply(&xn, rows));
        }
        let circ = kind == KIND_TORS;
        let logits = if circ {
            net.out_circ.apply(&xn, rows)
        } else {
            net.out_real.apply(&xn, rows)
        };
        let w = logits.len() / rows;
        let mut chosen = vec![0f32; rows];
        for bi in 0..rows {
            let lg = &logits[bi * w..(bi + 1) * w];
            chosen[bi] = if v < first_v {
                given[bi * nv + v]
            } else if circ {
                draw_circ(lg, mm, consts.kappa_clamp, &mut rngs[bi])
            } else {
                draw_real(lg, mm, consts.log_scale_clamp, &mut rngs[bi])
            };
            values[bi * nv + v] = chosen[bi];
        }
        prev = net.slot_embed(kind, &chosen, sid, rows);
    }
    (values, Vec::new())
}
