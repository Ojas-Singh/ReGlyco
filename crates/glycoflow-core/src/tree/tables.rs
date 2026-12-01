//! Sugar tree and slot tables of one glycan (`glycoflow.tree.tree_tables`).
//!
//! A sugar is a residue with a ring; every other residue (aglycone, sulfate, acetyl, ...) belongs to the sugar it hangs
//! from. A conformer is one value per *slot*: for every sugar its ring pucker (Cremer-Pople vector), the torsions of the
//! linkage to its parent, the bridge angle of that linkage and its own side torsions that move heavy atoms.

use std::collections::{HashMap, VecDeque};

use crate::error::{Error, Result};
use crate::pucker::Ring;
use crate::topology::{Glycan, Vocab};

pub const KIND_PAD: u8 = 0;
pub const KIND_TORS: u8 = 1;
pub const KIND_ANGLE: u8 = 2;
pub const KIND_PUCK: u8 = 3;

#[derive(Clone, Debug)]
pub struct TreeTables {
    pub n_atoms: usize,
    /// number of sugars R
    pub n_sugars: usize,
    /// slots per sugar V (padded)
    pub n_slots: usize,
    /// sugar of every atom
    pub sug: Vec<usize>,
    /// parent sugar (the root is its own parent)
    pub parent: Vec<usize>,
    pub depth: Vec<usize>,
    pub nchild: Vec<usize>,
    pub link_tok: Vec<[u32; 2]>,
    /// tree distance bin between two sugars [R*R]
    pub sdist: Vec<u32>,
    /// relation of two sugars [R*R]: 1 j is the parent of i, 2 j is a child of i, 3 siblings, 4 self
    pub rel: Vec<u32>,
    /// the torsions that move heavy atoms: index into the topology's quads
    pub htors: Vec<usize>,
    pub hquads: Vec<[usize; 4]>,
    pub hdistal: Vec<Vec<usize>>,
    /// [R*V]
    pub slot_type: Vec<u32>,
    pub slot_kind: Vec<u8>,
    pub slot_ref: Vec<usize>,
    pub slot_tok: Vec<[u32; 4]>,
    /// bridge angle (a, b, c) of every sugar, the slot holding it and the heavy torsion whose distal side it turns
    pub ang_tri: Vec<[usize; 3]>,
    pub ang_tor: Vec<usize>,
    pub ang_slot: Vec<usize>,
    pub has_ang: Vec<bool>,
    /// the ring of every sugar (canonical order, substituents)
    pub rings: Vec<Ring>,
    pub ring_n: Vec<usize>,
    /// breadth-first placement order from the reducing end, and each sugar's rank in it
    pub order: Vec<usize>,
    pub rank: Vec<usize>,
    /// slots of a sugar up to the last one that is not padding
    pub used: Vec<usize>,
}

impl TreeTables {
    pub fn new(g: &Glycan, vocab: &Vocab) -> Result<Self> {
        let n = g.n_atoms();
        let names = &g.atom_names;
        let topo = &g.topology;
        let heavy: Vec<bool> = g.elements.iter().map(|e| e != "H").collect();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b] in &g.bonds {
            adj[a].push(b);
            adj[b].push(a);
        }

        // sugars and the atoms that belong to them
        let mut sugar_of_res: HashMap<i64, usize> = HashMap::new();
        let mut sug_ring: Vec<usize> = Vec::new();
        for (ri, ring) in topo.rings.iter().enumerate() {
            let r = g.res_ids[ring.atoms[0]];
            sugar_of_res.entry(r).or_insert_with(|| {
                sug_ring.push(ri);
                sug_ring.len() - 1
            });
        }
        let nr = sug_ring.len();
        if nr == 0 {
            return Err(Error::Topology("no sugar ring".into()));
        }
        let mut sug: Vec<Option<usize>> = g
            .res_ids
            .iter()
            .map(|r| sugar_of_res.get(r).copied())
            .collect();
        let mut frontier: Vec<usize> = (0..n).filter(|&a| sug[a].is_some()).collect();
        while !frontier.is_empty() {
            let mut next = Vec::new();
            for &a in &frontier {
                for &b in &adj[a] {
                    if sug[b].is_none() {
                        sug[b] = sug[a];
                        next.push(b);
                    }
                }
            }
            frontier = next;
        }
        let sug: Vec<usize> = sug
            .into_iter()
            .map(|s| s.ok_or_else(|| Error::Topology("atom not attached to a sugar".into())))
            .collect::<Result<_>>()?;
        let rings: Vec<Ring> = sug_ring.iter().map(|&ri| topo.rings[ri].clone()).collect();
        let ring_set: Vec<Vec<bool>> = rings
            .iter()
            .map(|r| {
                let mut m = vec![false; n];
                for &a in &r.atoms {
                    m[a] = true;
                }
                m
            })
            .collect();
        let ring_n: Vec<usize> = rings.iter().map(|r| r.atoms.len()).collect();

        // tree from the sugar of atom 0 (the reducing end)
        let mut nb: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); nr];
        for &[a, b] in &g.bonds {
            if sug[a] != sug[b] {
                nb[sug[a]].push((sug[b], a, b));
                nb[sug[b]].push((sug[a], b, a));
            }
        }
        let root = sug[0];
        let mut parent = vec![usize::MAX; nr];
        let mut depth = vec![0usize; nr];
        let mut link_atoms = vec![[0usize; 2]; nr];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); nr];
        parent[root] = root;
        let mut bfs = vec![root];
        let mut seen = vec![false; nr];
        seen[root] = true;
        let mut qi = 0;
        while qi < bfs.len() {
            let k = bfs[qi];
            qi += 1;
            let mut list = nb[k].clone();
            list.sort_by(|a, b| names[a.1].cmp(&names[b.1]).then(a.0.cmp(&b.0)));
            for (s, a_k, a_s) in list {
                if !seen[s] {
                    seen[s] = true;
                    parent[s] = k;
                    depth[s] = depth[k] + 1;
                    link_atoms[s] = [a_k, a_s];
                    children[k].push(s);
                    bfs.push(s);
                }
            }
        }
        if bfs.len() != nr {
            return Err(Error::Topology("sugar graph is not connected".into()));
        }
        let lookup = |name: &str| -> u32 {
            vocab
                .atom_names
                .iter()
                .position(|x| x == name)
                .map(|i| i as u32)
                .unwrap_or(1)
        };
        let mut link_tok = vec![[0u32; 2]; nr];
        for s in 0..nr {
            if s != root {
                link_tok[s] = [
                    lookup(&names[link_atoms[s][0]]),
                    lookup(&names[link_atoms[s][1]]),
                ];
            }
        }

        // tree distance and relation of every sugar pair
        let sbins = 16u32;
        let mut sdist = vec![sbins - 1; nr * nr];
        for s in 0..nr {
            let mut d = vec![usize::MAX; nr];
            d[s] = 0;
            let mut queue = VecDeque::from([s]);
            while let Some(u) = queue.pop_front() {
                let mut nbrs = children[u].clone();
                if u != root {
                    nbrs.push(parent[u]);
                }
                for v in nbrs {
                    if d[v] == usize::MAX {
                        d[v] = d[u] + 1;
                        queue.push_back(v);
                    }
                }
            }
            for v in 0..nr {
                if d[v] != usize::MAX {
                    sdist[s * nr + v] = d[v].min(sbins as usize - 2) as u32;
                }
            }
        }
        let mut rel = vec![0u32; nr * nr];
        for i in 0..nr {
            rel[i * nr + i] = 4;
            for j in 0..nr {
                if i != j && i != root && parent[i] == j {
                    rel[i * nr + j] = 1;
                    rel[j * nr + i] = 2;
                } else if i != j && i != root && j != root && parent[i] == parent[j] {
                    rel[i * nr + j] = 3;
                }
            }
        }

        // the torsions that move heavy atoms, each owned by one sugar
        let mut htors: Vec<usize> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        let mut is_link: Vec<bool> = Vec::new();
        for (t, q) in topo.quads.iter().enumerate() {
            let c = q[2];
            let mut mask = vec![false; n];
            for &a in &topo.distal[t] {
                mask[a] = true;
            }
            let n_heavy = (0..n).filter(|&a| mask[a] && heavy[a]).count();
            if (n_heavy as i64) - (heavy[c] as i64) < 1 {
                continue; // only hydrogens turn: a hydroxyl
            }
            let inside: Vec<usize> = (0..nr)
                .filter(|&s| (0..n).all(|a| !ring_set[s][a] || mask[a]))
                .collect();
            htors.push(t);
            if let Some(&best) = inside.iter().min_by_key(|&&s| depth[s]) {
                owner.push(best);
                is_link.push(true);
            } else {
                owner.push(sug[c]);
                is_link.push(false);
            }
        }
        let tok4 = |q: &[usize; 4]| -> [u32; 4] {
            [
                lookup(&names[q[0]]),
                lookup(&names[q[1]]),
                lookup(&names[q[2]]),
                lookup(&names[q[3]]),
            ]
        };
        // (type, kind, ref, tokens) per slot
        type Slot = (u32, u8, usize, [u32; 4]);
        let mut slots: Vec<Vec<Slot>> = vec![Vec::new(); nr];
        let mut ang_tri = vec![[0usize; 3]; nr];
        let mut ang_tor = vec![0usize; nr];
        let mut ang_slot = vec![0usize; nr];
        let mut has_ang = vec![false; nr];
        for s in 0..nr {
            for comp in 0..3usize {
                let real = comp < 2 || ring_n[s] == 6;
                slots[s].push(if real {
                    (4 + comp as u32, KIND_PUCK, comp, [0; 4])
                } else {
                    (0, KIND_PAD, comp, [0; 4])
                });
            }
            let mine: Vec<usize> = (0..htors.len()).filter(|&h| owner[h] == s).collect();
            for &h in &mine {
                if is_link[h] {
                    slots[s].push((1, KIND_TORS, h, tok4(&topo.quads[htors[h]])));
                }
            }
            for &h in &mine {
                let q = &topo.quads[htors[h]];
                if is_link[h] && ring_set[s][q[2]] {
                    ang_tri[s] = [q[0], q[1], q[2]];
                    ang_tor[s] = h;
                    has_ang[s] = true;
                    ang_slot[s] = slots[s].len();
                    slots[s].push((
                        3,
                        KIND_ANGLE,
                        0,
                        [
                            lookup(&names[q[0]]),
                            lookup(&names[q[1]]),
                            lookup(&names[q[2]]),
                            0,
                        ],
                    ));
                    break;
                }
            }
            for &h in &mine {
                if !is_link[h] {
                    slots[s].push((2, KIND_TORS, h, tok4(&topo.quads[htors[h]])));
                }
            }
        }
        let nv = slots.iter().map(Vec::len).max().unwrap_or(0);
        let mut slot_type = vec![0u32; nr * nv];
        let mut slot_kind = vec![KIND_PAD; nr * nv];
        let mut slot_ref = vec![0usize; nr * nv];
        let mut slot_tok = vec![[0u32; 4]; nr * nv];
        let mut used = vec![0usize; nr];
        for s in 0..nr {
            for (v, &(ty, kind, r, tok)) in slots[s].iter().enumerate() {
                slot_type[s * nv + v] = ty;
                slot_kind[s * nv + v] = kind;
                slot_ref[s * nv + v] = r;
                slot_tok[s * nv + v] = tok;
                if kind != KIND_PAD {
                    used[s] = v + 1;
                }
            }
        }
        let mut rank = vec![0usize; nr];
        for (r, &s) in bfs.iter().enumerate() {
            rank[s] = r;
        }
        Ok(Self {
            n_atoms: n,
            n_sugars: nr,
            n_slots: nv,
            sug,
            parent,
            depth,
            nchild: children.iter().map(Vec::len).collect(),
            link_tok,
            sdist,
            rel,
            hquads: htors.iter().map(|&t| topo.quads[t]).collect(),
            hdistal: htors.iter().map(|&t| topo.distal[t].clone()).collect(),
            htors,
            slot_type,
            slot_kind,
            slot_ref,
            slot_tok,
            ang_tri,
            ang_tor,
            ang_slot,
            has_ang,
            rings,
            ring_n,
            order: bfs,
            rank,
            used,
        })
    }

    pub fn n_torsions(&self) -> usize {
        self.htors.len()
    }
}
