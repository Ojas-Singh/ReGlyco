//! The flanking-angle table of the rigid template (`glycoflow/flank.py`).
//!
//! The tree model rebuilds a conformer from slot values (ring puckers, bridge angles, torsions) on a rigid template. Whatever
//! the slots do not carry comes from the template, and a template is one snapshot: the bond angles that flank each
//! glycosidic bridge are off by about one thermal standard deviation (3 degrees), and accumulated along the tree they are
//! the largest part of what separates a rebuilt conformer from MD. With a flanking-angle table the template's angles are
//! replaced, before sampling, by the mean value of the linkage's context in the 859 training glycans, and every slot value
//! is given back, so the template differs from the plain one in those angles only.
//!
//! **The angles** of one glycosidic bridge (4 plus the number of chain atoms, "group a" of the Python):
//!
//! * `x1`, `x2`: the two angles at the anomeric carbon C1' between the glycosidic oxygen and its two ring neighbours
//!   (ring neighbours in atom-name order);
//! * chain: for a linkage to a chain atom Cx (the 6-position, Neu5Ac 8- and 9-position) the angle at every chain atom from
//!   the glycosidic oxygen down to the acceptor's ring;
//! * `y1`, `y2`: the two angles at the acceptor's first ring atom (Cx itself for a ring position) between the bond towards
//!   the glycosidic oxygen and its two ring neighbours (name order).
//!
//! Each is set by a rigid rotation of one side of a bond about the atom that holds the angle. All two-angle operations
//! (x and y of every linkage, in sugar order) are applied first, then the chain angles; the chirality side of every centre
//! is that of the input, and finally the bridge angles and all heavy torsions of the input are restored (puckers and bond
//! lengths are untouched by the operations).
//!
//! **The table** is `flank_table.json` of the model directory (`scripts/export_flank_table.py` writes it from the Python
//! pickle): per context level the mean angles in degrees. The context of a linkage is looked up from the finest level
//! to the coarsest and the first level that holds it is used:
//!
//! | level | context |
//! |---|---|
//! | d | donor (monosaccharide, anomer), its anomeric carbon, acceptor position and sugar, the acceptor's other substituents, the donor's substituents and the acceptor's own link |
//! | c | d without the acceptor's own link |
//! | b | c without the donor's substituents |
//! | a | the donor, its anomeric carbon, the acceptor position and sugar |
//! | e | donor, anomeric carbon and position, and whether the linkage has an omega torsion |
//! | f | anomeric carbon and position, and whether the linkage has an omega torsion |
//!
//! A linkage that no level holds keeps the template's angles. A glycan with no linkage is not changed.
//!
//! A model without a table (`TreeModel::load`) samples from the plain template exactly as before.

use std::collections::{BTreeSet, HashMap, VecDeque};

use serde::Deserialize;

use super::tables::TreeTables;
use crate::error::{Error, Result};
use crate::geometry::{dihedrals, set_torsions, P3};
use crate::topology::Glycan;

/// The file name of the table in a model directory.
pub const FLANK_TABLE_FILE: &str = "flank_table.json";
/// The format versions this engine reads: 1 (angle means) and 2 (adds the bridge-angle mean of every context and the support
/// counts of the linkage types).
pub const FLANK_TABLE_VERSION: u32 = 2;
/// The context levels, finest first (the order of the back-off).
pub const LEVELS: [char; 6] = ['d', 'c', 'b', 'a', 'e', 'f'];

// ------------------------------------------------------------------------------------------------------------------
// the table
// ------------------------------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawTable {
    kind: String,
    version: u32,
    #[serde(default)]
    source: serde_json::Value,
    levels: Vec<String>,
    counts: HashMap<String, usize>,
    code_table: HashMap<String, [String; 2]>,
    tables: HashMap<String, Vec<Row>>,
    #[serde(default)]
    support: Option<RawSupport>,
}

/// `[context text, chain atoms, training glycans, linkages, mean angles (degrees)]` and, from version 2, the bridge-angle mean.
#[derive(Deserialize)]
struct Row(
    String,
    usize,
    u32,
    u32,
    Vec<f64>,
    #[serde(default)] Option<f64>,
);

#[derive(Deserialize)]
struct RawSupport {
    n_train: u64,
    #[serde(default = "rare_below")]
    rare_below: u32,
    link_types: HashMap<String, u32>,
}

fn rare_below() -> u32 {
    5
}

/// One context of the table.
#[derive(Clone, Debug)]
pub struct FlankEntry {
    /// mean angles in degrees: x1, x2, one per chain atom, y1, y2
    pub mean: Vec<f64>,
    /// training glycans holding the context
    pub n_glycans: u32,
    /// linkages of those glycans with the context
    pub n_instances: u32,
    /// mean bridge angle C1'-O-Cx of the context (degrees; version 2 tables): GlycoFlow, which has no bridge-angle slot, takes it as
    /// its template's bridge angle ([`FlankPlan::apply_bridge`]); GlycoFlow-Tree samples the bridge angle and does not use it
    pub bridge_mean: Option<f64>,
}

/// The flanking-angle table: mean angles per linkage context and level.
#[derive(Clone, Debug)]
pub struct FlankTable {
    pub version: u32,
    /// where the table comes from (the exporter writes the pickle's name and SHA-256, the training set and its size)
    pub source: serde_json::Value,
    /// contexts per level, in the order of [`LEVELS`]
    pub counts: [usize; 6],
    code_table: HashMap<String, (String, String)>,
    levels: [HashMap<(String, usize), FlankEntry>; 6],
    /// training glycans that contain each linkage type (level-a text of the donor, anomeric carbon, position and acceptor): the
    /// number the support flags of the populations read; the maximum over the type's chain-angle variants
    support: HashMap<String, u32>,
    /// glycans the table (and so the support counts) was built from
    n_train: Option<u64>,
    rare_below: u32,
}

/// How well the training set covers a linkage type (the flag of `basins.support_flag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    /// the linkage could not be matched to a type of the table
    Unknown,
    /// no training glycan holds the linkage type: the model's densities and populations there are over-confident or wrong
    Unseen,
    /// fewer than `rare_below` (5) training glycans
    Rare,
    Ok,
}

impl Support {
    pub fn as_str(&self) -> &'static str {
        match self {
            Support::Unknown => "unknown",
            Support::Unseen => "unseen",
            Support::Rare => "rare",
            Support::Ok => "ok",
        }
    }
}

/// What a model reports about its table (for an engine's info call).
#[derive(Clone, Debug, serde::Serialize)]
pub struct FlankInfo {
    pub version: u32,
    pub n_train: Option<u64>,
    pub n_instances: Option<u64>,
    /// contexts per level
    pub contexts: HashMap<String, usize>,
    pub source: serde_json::Value,
    /// the table holds bridge-angle means (version 2)
    pub bridge_means: bool,
    /// linkage types with a support count
    pub link_types: usize,
}

impl FlankTable {
    /// Read `flank_table.json`.
    pub fn from_json_str(text: &str) -> Result<Self> {
        let raw: RawTable = serde_json::from_str(text)?;
        if raw.kind != "flank_table" {
            return Err(Error::Invalid(format!(
                "flank table: kind is {:?}, not \"flank_table\"",
                raw.kind
            )));
        }
        if raw.version == 0 || raw.version > FLANK_TABLE_VERSION {
            return Err(Error::Invalid(format!(
                "flank table: format version {} (this engine reads versions 1 to {FLANK_TABLE_VERSION})",
                raw.version
            )));
        }
        let want: Vec<String> = LEVELS.iter().map(|c| c.to_string()).collect();
        if raw.levels != want {
            return Err(Error::Invalid(format!(
                "flank table: levels {:?}, expected {want:?}",
                raw.levels
            )));
        }
        if raw.version >= 2 && raw.support.is_none() {
            return Err(Error::Invalid(
                "flank table: a version 2 table needs its support block".into(),
            ));
        }
        let mut levels: [HashMap<(String, usize), FlankEntry>; 6] = Default::default();
        let mut counts = [0usize; 6];
        for (i, lv) in want.iter().enumerate() {
            let rows = raw
                .tables
                .get(lv)
                .ok_or_else(|| Error::Invalid(format!("flank table: no level {lv}")))?;
            if raw.counts.get(lv) != Some(&rows.len()) {
                return Err(Error::Invalid(format!(
                    "flank table: level {lv} has {} contexts, the header says {:?}",
                    rows.len(),
                    raw.counts.get(lv)
                )));
            }
            for Row(key, n_chain, n_glycans, n_instances, mean, bridge) in rows {
                if raw.version >= 2 && bridge.is_none() {
                    return Err(Error::Invalid(format!(
                        "flank table: level {lv}, context {key}: a version 2 row has its bridge-angle mean"
                    )));
                }
                if mean.len() != n_chain + 4
                    || mean.iter().any(|a| !(*a > 0.0 && *a < 180.0))
                    || bridge.is_some_and(|b| !(b > 0.0 && b < 180.0))
                {
                    return Err(Error::Invalid(format!(
                        "flank table: level {lv}, context {key}: {} angles for {n_chain} chain atoms",
                        mean.len()
                    )));
                }
                let entry = FlankEntry {
                    mean: mean.clone(),
                    n_glycans: *n_glycans,
                    n_instances: *n_instances,
                    bridge_mean: *bridge,
                };
                if levels[i].insert((key.clone(), *n_chain), entry).is_some() {
                    return Err(Error::Invalid(format!(
                        "flank table: level {lv}: context {key} twice"
                    )));
                }
            }
            counts[i] = rows.len();
        }
        // support of a linkage type: the table's block, else the largest count of the type's contexts at level a
        let (support, n_train, rare) = match raw.support {
            Some(sp) => {
                match raw.source.get("n_train") {
                    Some(v) => match v.as_u64() {
                        Some(src) if src == sp.n_train => {}
                        _ => {
                            return Err(Error::Invalid(format!(
                                "flank table: the support block counts {} training glycans, the source says {v}",
                                sp.n_train
                            )))
                        }
                    },
                    None => {}
                }
                // a linkage type cannot be in more training glycans than there are, nor in fewer than a context of it
                let mut level_a: HashMap<&str, u32> = HashMap::new();
                for ((k, _), e) in &levels[3] {
                    let c = level_a.entry(k.as_str()).or_insert(0);
                    *c = (*c).max(e.n_glycans);
                }
                for (k, &c) in &sp.link_types {
                    if u64::from(c) > sp.n_train
                        || c < level_a.get(k.as_str()).copied().unwrap_or(0)
                    {
                        return Err(Error::Invalid(format!(
                            "flank table: the support of {k} ({c} glycans) is inconsistent with the {} training glycans and its contexts",
                            sp.n_train
                        )));
                    }
                }
                (sp.link_types, Some(sp.n_train), sp.rare_below)
            }
            None => {
                let mut m: HashMap<String, u32> = HashMap::new();
                for ((k, _), e) in &levels[3] {
                    let c = m.entry(k.clone()).or_insert(0);
                    *c = (*c).max(e.n_glycans);
                }
                let n = match raw.source.get("n_train") {
                    Some(v) => Some(v.as_u64().ok_or_else(|| {
                        Error::Invalid(format!("flank table: source.n_train is {v}, not a count"))
                    })?),
                    None => None,
                };
                (m, n, rare_below())
            }
        };
        Ok(Self {
            version: raw.version,
            source: raw.source,
            support,
            n_train,
            rare_below: rare,
            counts,
            code_table: raw
                .code_table
                .into_iter()
                .map(|(k, [m, a])| (k, (m, a)))
                .collect(),
            levels,
        })
    }

    /// The entry of the finest level that holds the context (with `n_chain` chain angles): the level's index in
    /// [`LEVELS`] and the entry.
    pub fn lookup(&self, keys: &[String; 6], n_chain: usize) -> Option<(usize, &FlankEntry)> {
        (0..6).find_map(|i| {
            self.levels[i]
                .get(&(keys[i].clone(), n_chain))
                .map(|e| (i, e))
        })
    }

    /// Training glycans that contain the linkage type with the level-a text `type_key` (0: the model has never seen it).
    pub fn support_of(&self, type_key: &str) -> u32 {
        self.support.get(type_key).copied().unwrap_or(0)
    }

    /// The flag of a count (`basins.support_flag`).
    pub fn support_flag(&self, count: u32) -> Support {
        match count {
            0 => Support::Unseen,
            c if c < self.rare_below => Support::Rare,
            _ => Support::Ok,
        }
    }

    /// Number of glycans the table was built from.
    pub fn n_train(&self) -> Option<u64> {
        self.n_train
    }

    /// Whether the table holds bridge-angle means (version 2).
    pub fn has_bridge_means(&self) -> bool {
        self.levels
            .iter()
            .flat_map(|l| l.values())
            .all(|e| e.bridge_mean.is_some())
            && self.levels.iter().any(|l| !l.is_empty())
    }

    /// `(monosaccharide, anomer)` of a residue code (`resname[1:]`); an unknown code stands for itself.
    fn mono<'a>(&'a self, code: &'a str) -> (&'a str, &'a str) {
        match self.code_table.get(code) {
            Some((m, a)) => (m.as_str(), a.as_str()),
            None => (code, ""),
        }
    }

    /// Facts for an info call.
    pub fn info(&self) -> FlankInfo {
        let u = |k: &str| self.source.get(k).and_then(|v| v.as_u64());
        FlankInfo {
            version: self.version,
            n_train: self.n_train,
            n_instances: u("n_instances"),
            contexts: LEVELS
                .iter()
                .zip(self.counts)
                .map(|(c, n)| (c.to_string(), n))
                .collect(),
            source: self.source.clone(),
            bridge_means: self.has_bridge_means(),
            link_types: self.support.len(),
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// linkage contexts (`flank.linkage_records` and `_lkey`)
// ------------------------------------------------------------------------------------------------------------------

/// The text of a set of members: `{a,b,...}`, members sorted as text and without repeats (the exporter's `key_text`).
fn set_text(members: BTreeSet<String>) -> String {
    format!("{{{}}}", members.into_iter().collect::<Vec<_>>().join(","))
}

/// The number in an atom name (`C4` -> `4`, `O6` -> `6`), or the name itself.
fn pos_of(name: &str) -> String {
    let b = name.as_bytes();
    match b.iter().position(|c| c.is_ascii_digit()) {
        Some(s) => {
            let e = b[s..]
                .iter()
                .position(|c| !c.is_ascii_digit())
                .map_or(b.len(), |k| s + k);
            name[s..e].to_string()
        }
        None => name.to_string(),
    }
}

/// `str[1:]`
fn tail(s: &str) -> &str {
    let mut it = s.chars();
    it.next();
    it.as_str()
}

struct Link {
    parent: i64,
    child: i64,
    root: bool,
    pos: String,
    d_c: String,
    d_code: String,
    a_code: String,
    omega: bool,
}

/// The six context texts (levels d, c, b, a, e, f) of every glycosidic linkage of a glycan, by (parent residue id, child
/// residue id); the reducing-end link to the aglycone is left out. `glycoflow/flank.py::linkage_records`.
pub fn linkage_keys(g: &Glycan, table: &FlankTable) -> HashMap<(i64, i64), [String; 6]> {
    let rid = &g.res_ids;
    let rn = &g.res_names;
    let nm = &g.atom_names;
    let ring = &g.topology.ring_atoms;
    let q = &g.topology.quads;
    let sug: BTreeSet<i64> = (0..rid.len())
        .filter(|&a| ring[a])
        .map(|a| rid[a])
        .collect();

    let mut links: Vec<Link> = Vec::new();
    for &[_, b, c, _] in q {
        let digits_after_first =
            !tail(&nm[b]).is_empty() && tail(&nm[b]).bytes().all(|x| x.is_ascii_digit());
        let anomeric =
            nm[c].len() == 2 && nm[c].starts_with('C') && nm[c].as_bytes()[1].is_ascii_digit();
        if rid[b] == rid[c] || !digits_after_first || !anomeric {
            continue;
        }
        let omega = match q.iter().find(|qq| qq[2] == b && rid[qq[1]] == rid[b]) {
            Some(psi) => {
                let cx = psi[1];
                q.iter()
                    .any(|qq| qq[2] == cx && rid[qq[1]] == rid[cx] && !ring[cx])
            }
            None => false,
        };
        links.push(Link {
            parent: rid[b],
            child: rid[c],
            root: rn[b] == "ROH" || rn[c] == "ROH",
            pos: pos_of(&nm[b]),
            d_c: pos_of(&nm[c]),
            d_code: tail(&rn[c]).to_string(),
            a_code: tail(&rn[b]).to_string(),
            omega,
        });
    }

    // children (position on the parent, identity, child) of every residue; substituents; the link each residue hangs by
    let mut children: HashMap<i64, Vec<(String, String)>> = HashMap::new();
    let mut child_ids: HashMap<i64, Vec<i64>> = HashMap::new();
    for k in links.iter().filter(|k| !k.root) {
        let (dm, da) = table.mono(&k.d_code);
        children
            .entry(k.parent)
            .or_default()
            .push((k.pos.clone(), format!("{dm}{da}{}", k.d_c)));
        child_ids.entry(k.parent).or_default().push(k.child);
    }
    let mut parent_link: HashMap<i64, usize> = HashMap::new();
    for (i, k) in links.iter().enumerate() {
        parent_link.insert(k.child, i);
    }
    let mut subs: HashMap<i64, Vec<(String, String)>> = HashMap::new();
    for &[a, b] in &g.bonds {
        let (ra, rb) = (rid[a], rid[b]);
        if ra == rb || g.elements[a] == "H" || g.elements[b] == "H" {
            continue;
        }
        for (x, y, rx, ry) in [(a, b, ra, rb), (b, a, rb, ra)] {
            if sug.contains(&rx) && !sug.contains(&ry) && rn[y] != "ROH" {
                subs.entry(rx)
                    .or_default()
                    .push((pos_of(&nm[x]), rn[y].clone()));
            }
        }
    }
    let member = |(p, ident): &(String, String)| format!("({p},{ident})");

    let mut out = HashMap::new();
    for k in links.iter().filter(|k| !k.root) {
        let (dm, da) = table.mono(&k.d_code);
        let (am, _) = table.mono(&k.a_code);
        // the acceptor's other substituents: its other children and its non-sugar substituents
        let mut others: BTreeSet<String> = BTreeSet::new();
        if let (Some(ch), Some(ids)) = (children.get(&k.parent), child_ids.get(&k.parent)) {
            for (c, id) in ch.iter().zip(ids) {
                if *id != k.child {
                    others.insert(member(c));
                }
            }
        }
        for s in subs.get(&k.parent).into_iter().flatten() {
            others.insert(member(s));
        }
        // the donor's substituents
        let mut dchild: BTreeSet<String> = BTreeSet::new();
        for c in children.get(&k.child).into_iter().flatten() {
            dchild.insert(member(c));
        }
        for s in subs.get(&k.child).into_iter().flatten() {
            dchild.insert(member(s));
        }
        let apar = match parent_link.get(&k.parent) {
            None => "(none)".to_string(),
            Some(&i) if links[i].root => format!("(ROH,{})", k.a_code),
            Some(&i) => {
                let pl = &links[i];
                let (gm, _) = table.mono(&pl.a_code);
                format!("({},{},{},{gm})", k.a_code, pl.d_c, pl.pos)
            }
        };
        let omega = if k.omega { "T" } else { "F" };
        let a = format!("({dm}{da},{},{},{am})", k.d_c, k.pos);
        let b = format!("({a},{})", set_text(others));
        let c = format!("({b},{})", set_text(dchild));
        let d = format!("({c},{apar})");
        let e = format!("(({dm},{da},{},{}),{omega})", k.d_c, k.pos);
        let f = format!("(({},{}),{omega})", k.d_c, k.pos);
        out.insert((k.parent, k.child), [d, c, b, a, e, f]);
    }
    out
}

/// The training support of every linkage of a glycan (`basins.full_support`): for each sugar, the number of training glycans that
/// hold its linkage type to its parent (`-1`: the linkage could not be matched to a type of the table; `-2`: the root has no
/// linkage), the type's label (`DManpa1-6DManp`) and the flag. A count of 0 means the model has never seen the linkage type; its
/// densities and populations there are over-confident or wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkSupport {
    pub count: i64,
    pub label: String,
    pub flag: Support,
}

pub fn link_support(g: &Glycan, t: &TreeTables, table: &FlankTable) -> Vec<LinkSupport> {
    let keys = linkage_keys(g, table);
    // the first atom of every residue gives its sugar
    let mut res_to_sugar: HashMap<i64, usize> = HashMap::new();
    for (a, &s) in t.sug.iter().enumerate() {
        res_to_sugar.entry(g.res_ids[a]).or_insert(s);
    }
    let mut by_sugar: HashMap<usize, (i64, String)> = HashMap::new();
    for (&(_parent, child), k) in &keys {
        let Some(&s) = res_to_sugar.get(&child) else {
            continue;
        };
        let a = &k[3]; // level a: (donor+anomer,anomeric C,position,acceptor)
        let inner = a.trim_start_matches('(').trim_end_matches(')');
        let parts: Vec<&str> = inner.split(',').collect();
        let label = if parts.len() == 4 {
            format!("{}{}-{}{}", parts[0], parts[1], parts[2], parts[3])
        } else {
            a.clone()
        };
        by_sugar.insert(s, (table.support_of(a) as i64, label));
    }
    (0..t.n_sugars)
        .map(|s| {
            if t.parent[s] == s {
                return LinkSupport {
                    count: -2,
                    label: String::new(),
                    flag: Support::Unknown,
                };
            }
            match by_sugar.remove(&s) {
                Some((c, label)) => LinkSupport {
                    count: c,
                    flag: table.support_flag(c as u32),
                    label,
                },
                None => LinkSupport {
                    count: -1,
                    label: "?".to_string(),
                    flag: Support::Unknown,
                },
            }
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------------------------
// vectors (float64, as the Python does the operations)
// ------------------------------------------------------------------------------------------------------------------

type V = [f64; 3];

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}
/// `v / max(|v|, eps)`
fn unit_eps(a: V, eps: f64) -> V {
    scale(a, 1.0 / norm(a).max(eps))
}
fn unit(a: V) -> V {
    unit_eps(a, 1e-12)
}
/// The angle between two vectors, `flank._angle`.
fn angle(u: V, v: V) -> f64 {
    dot(unit(u), unit(v))
        .clamp(-1.0 + 1e-12, 1.0 - 1e-12)
        .acos()
}
/// Bond angle a-b-c, `geometry.bond_angle` (radians).
fn bond_angle(a: V, b: V, c: V) -> f64 {
    dot(unit_eps(sub(a, b), 1e-8), unit_eps(sub(c, b), 1e-8))
        .clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        .acos()
}

/// Rotate the atoms of `mask` about the axis through `pivot` (unit `axis`) by `ang` (`flank._rot`).
fn rot(x: &mut [V], pivot: V, axis: V, ang: f64, mask: &[usize]) {
    let (s, c) = ang.sin_cos();
    for &i in mask {
        let v = sub(x[i], pivot);
        let w = add(
            add(scale(v, c), scale(cross(axis, v), s)),
            scale(axis, dot(axis, v) * (1.0 - c)),
        );
        x[i] = add(pivot, w);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// the plan of one glycan
// ------------------------------------------------------------------------------------------------------------------

/// An operation that sets the two angles at `a` between the bond to `x` and the ring neighbours `n`, turning `mask`.
struct TwoAngles {
    a: usize,
    x: usize,
    n: [usize; 2],
    mask: Vec<usize>,
}

/// An operation that sets the angle p-a-q, turning the side of `q` (`mask`).
struct OneAngle {
    a: usize,
    p: usize,
    q: usize,
    mask: Vec<usize>,
}

/// One glycosidic linkage of the plan.
#[derive(Clone, Debug)]
pub struct LinkReport {
    /// the sugar (index into the tree tables) that holds the linkage to its parent
    pub sugar: usize,
    /// the level that gave the angles (one of [`LEVELS`]), `None` if no level holds the linkage
    pub level: Option<char>,
    /// training glycans holding the context at that level
    pub n_glycans: Option<u32>,
    /// chain atoms between the glycosidic oxygen and the acceptor's ring
    pub n_chain: usize,
    /// the target angles (degrees: x1, x2, chain..., y1, y2)
    pub angles: Option<Vec<f64>>,
    /// the context's mean bridge angle C1'-O-Cx (degrees), when the table has it
    pub bridge_mean: Option<f64>,
    /// the context texts at levels d, c, b, a, e, f
    pub keys: Option<[String; 6]>,
}

struct Link2 {
    /// the sugar that holds the linkage to its parent
    sugar: usize,
    x: usize,
    chain: Vec<usize>,
    y: usize,
    entry: Option<Vec<f64>>,
    /// mean bridge angle of the context (degrees)
    bridge: Option<f64>,
}

/// The linkages of one glycan, their table values and the operations that set them: build once, apply to any template.
pub struct FlankPlan {
    ops2: Vec<TwoAngles>,
    ops1: Vec<OneAngle>,
    links: Vec<Link2>,
    report: Vec<LinkReport>,
    n: usize,
}

impl FlankPlan {
    /// `glycoflow/flank.py::FlankPlan.__init__` for the glycan `g` with its tree `tables`.
    pub fn new(g: &Glycan, t: &TreeTables, table: &FlankTable) -> Result<Self> {
        let n = g.n_atoms();
        let names = &g.atom_names;
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &[a, b] in &g.bonds {
            adj[a].push(b);
            adj[b].push(a);
        }
        let nsug = t.n_sugars;
        let rings: Vec<&Vec<usize>> = t.rings.iter().map(|r| &r.atoms).collect();
        let mut ring_of: HashMap<usize, usize> = HashMap::new();
        for (r, atoms) in rings.iter().enumerate() {
            for &a in atoms.iter() {
                ring_of.insert(a, r);
            }
        }
        let root = (0..nsug)
            .find(|&r| t.parent[r] == r)
            .ok_or_else(|| Error::Topology("flank: no root sugar".into()))?;
        // the parent of every atom in a breadth-first search from the reducing end's first ring atom
        let start = rings[root][0];
        let mut parent = vec![usize::MAX; n];
        let mut seen = vec![false; n];
        seen[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    parent[v] = u;
                    queue.push_back(v);
                }
            }
        }
        // atoms on `x`'s side of the (non-ring) bond cut - x
        let comp = |x: usize, cut: usize| -> Result<Vec<usize>> {
            let mut m = vec![false; n];
            m[x] = true;
            let mut q = VecDeque::from([x]);
            while let Some(u) = q.pop_front() {
                for &v in &adj[u] {
                    if !m[v] && !(u == x && v == cut) {
                        m[v] = true;
                        q.push_back(v);
                    }
                }
            }
            if m[cut] {
                return Err(Error::Topology(
                    "flank: the bond to turn is in a ring".into(),
                ));
            }
            Ok((0..n).filter(|&a| m[a]).collect())
        };
        // the two ring neighbours of a ring atom, in atom-name order
        let ring_nbrs = |a: usize| -> Result<[usize; 2]> {
            let r = *ring_of
                .get(&a)
                .ok_or_else(|| Error::Topology("flank: atom is not in a ring".into()))?;
            let mut nb: Vec<usize> = adj[a]
                .iter()
                .copied()
                .filter(|b| ring_of.get(b) == Some(&r))
                .collect();
            nb.sort_by(|&p, &q| names[p].cmp(&names[q]));
            if nb.len() != 2 {
                return Err(Error::Topology(
                    "flank: a ring atom without two ring neighbours".into(),
                ));
            }
            Ok([nb[0], nb[1]])
        };

        let keys = linkage_keys(g, table);
        let mut ops2 = Vec::new();
        let mut ops1 = Vec::new();
        let mut links = Vec::new();
        let mut report = Vec::new();
        for r in 0..nsug {
            if r == root || !t.has_ang[r] {
                continue;
            }
            let [cx, o, c1] = t.ang_tri[r];
            let ix = ops2.len();
            ops2.push(TwoAngles {
                a: c1,
                x: o,
                n: ring_nbrs(c1)?,
                mask: comp(o, c1)?,
            });
            let (mut chain, mut prev, mut cur) = (Vec::new(), o, cx);
            while !ring_of.contains_key(&cur) {
                let p = parent[cur];
                if p == usize::MAX || chain.len() > n {
                    return Err(Error::Topology(
                        "flank: the chain does not reach a ring".into(),
                    ));
                }
                chain.push(ops1.len());
                ops1.push(OneAngle {
                    a: cur,
                    p,
                    q: prev,
                    mask: comp(prev, cur)?,
                });
                prev = cur;
                cur = p;
            }
            let iy = ops2.len();
            ops2.push(TwoAngles {
                a: cur,
                x: prev,
                n: ring_nbrs(cur)?,
                mask: comp(prev, cur)?,
            });
            // the linkage's context; a linkage the record walk does not find keeps the template's angles
            let k = keys.get(&(g.res_ids[o], g.res_ids[c1]));
            let hit = k.and_then(|k| table.lookup(k, chain.len()));
            report.push(LinkReport {
                sugar: r,
                level: hit.map(|(i, _)| LEVELS[i]),
                n_glycans: hit.map(|(_, e)| e.n_glycans),
                n_chain: chain.len(),
                angles: hit.map(|(_, e)| e.mean.clone()),
                bridge_mean: hit.and_then(|(_, e)| e.bridge_mean),
                keys: k.cloned(),
            });
            links.push(Link2 {
                sugar: r,
                x: ix,
                chain,
                y: iy,
                entry: hit.map(|(_, e)| e.mean.clone()),
                bridge: hit.and_then(|(_, e)| e.bridge_mean),
            });
        }
        Ok(Self {
            ops2,
            ops1,
            links,
            report,
            n,
        })
    }

    /// One row per linkage: the level that gave its angles and the context texts.
    pub fn report(&self) -> &[LinkReport] {
        &self.report
    }

    /// Linkages whose angles the table sets.
    pub fn n_set(&self) -> usize {
        self.links.iter().filter(|l| l.entry.is_some()).count()
    }

    /// `FlankPlan.apply` for one conformer: the coordinates `x0` with the table's flanking angles and the slots of `x0`.
    pub fn apply(&self, t: &TreeTables, x0: &[[f64; 3]]) -> Vec<[f64; 3]> {
        self.apply_impl(t, x0, false)
    }

    /// `FlankPlan.apply(x, bridge=...)` with the table's bridge-angle means: the flanking angles as [`FlankPlan::apply`], and the
    /// bridge angle C1'-O-Cx of every linkage with a table entry set to its context's mean instead of given back as the input's
    /// (`flank_template(..., bridge=True)`): for a sampler without a bridge-angle slot (GlycoFlow). Fails if a linkage with an
    /// entry has no bridge mean (a version 1 table). GlycoFlow-Tree samples the bridge angle and must not use this.
    pub fn apply_bridge(&self, t: &TreeTables, x0: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
        if self
            .links
            .iter()
            .any(|l| l.entry.is_some() && l.bridge.is_none())
        {
            return Err(Error::Invalid(
                "this flank table has no bridge-angle means (a version 1 table): rebuild it with scripts/tree/build_flank_table.py".into(),
            ));
        }
        Ok(self.apply_impl(t, x0, true))
    }

    fn apply_impl(&self, t: &TreeTables, x0: &[[f64; 3]], use_bridge: bool) -> Vec<[f64; 3]> {
        assert_eq!(x0.len(), self.n, "flank: coordinates of another glycan");
        if self.links.is_empty() {
            return x0.to_vec();
        }
        let mut y: Vec<V> = x0.to_vec();
        // the chirality side of every two-angle operation, from the input
        let sign: Vec<f64> = self
            .ops2
            .iter()
            .map(|op| {
                let pa = x0[op.a];
                let u0 = unit(sub(x0[op.n[0]], pa));
                let u1 = unit(sub(x0[op.n[1]], pa));
                let s = dot(unit(sub(x0[op.x], pa)), cross(u0, u1));
                if s > 0.0 {
                    1.0
                } else if s < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect();
        // target angles (radians)
        let mut ang2: Vec<Option<(f64, f64)>> = vec![None; self.ops2.len()];
        let mut ang1: Vec<Option<f64>> = vec![None; self.ops1.len()];
        for l in &self.links {
            let Some(mean) = &l.entry else { continue };
            let a: Vec<f64> = mean.iter().map(|d| d.to_radians()).collect();
            ang2[l.x] = Some((a[0], a[1]));
            for (j, &k) in l.chain.iter().enumerate() {
                ang1[k] = Some(a[2 + j]);
            }
            ang2[l.y] = Some((a[a.len() - 2], a[a.len() - 1]));
        }
        // all two-angle operations, then the chain angles
        for (k, op) in self.ops2.iter().enumerate() {
            let Some((t1, t2)) = ang2[k] else { continue };
            let (c1, c2) = (t1.cos(), t2.cos());
            let pa = y[op.a];
            let u1 = unit(sub(y[op.n[0]], pa));
            let u2 = unit(sub(y[op.n[1]], pa));
            let e = unit(sub(y[op.x], pa));
            let cg = dot(u1, u2);
            let det = (1.0 - cg * cg).max(1e-9);
            let a_ = (c1 - cg * c2) / det;
            let b_ = (c2 - cg * c1) / det;
            let v = add(scale(u1, a_), scale(u2, b_));
            let cz = (1.0 - (a_ * a_ + b_ * b_ + 2.0 * a_ * b_ * cg))
                .max(0.0)
                .sqrt();
            let xh = add(v, scale(unit(cross(u1, u2)), sign[k] * cz));
            let ax = cross(e, xh);
            let sn = norm(ax);
            rot(
                &mut y,
                pa,
                scale(ax, 1.0 / sn.max(1e-12)),
                sn.atan2(dot(e, xh)),
                &op.mask,
            );
        }
        for (k, op) in self.ops1.iter().enumerate() {
            let Some(target) = ang1[k] else { continue };
            let pa = y[op.a];
            let p = sub(y[op.p], pa);
            let q = sub(y[op.q], pa);
            rot(
                &mut y,
                pa,
                unit(cross(p, q)),
                target - angle(p, q),
                &op.mask,
            );
        }
        // give the slots back: the bridge angles first, then every torsion (`tree.rebuild`'s order)
        let tri: Vec<(usize, [usize; 3])> = (0..t.n_sugars)
            .filter(|&s| t.has_ang[s] && t.parent[s] != s)
            .map(|s| (s, t.ang_tri[s]))
            .collect();
        // the bridge angle each linkage takes: its input value, or (bridge means) its context's mean; `links` and `tri` list the
        // linkages in the same (sugar) order
        let delta: Vec<f64> = tri
            .iter()
            .map(|&(s, [a, b, c])| {
                let link = self.links.iter().find(|l| l.sugar == s);
                let want = match (use_bridge, link.and_then(|l| l.bridge)) {
                    (true, Some(deg)) => deg.to_radians(),
                    _ => bond_angle(x0[a], x0[b], x0[c]),
                };
                want - bond_angle(y[a], y[b], y[c])
            })
            .collect();
        for (&(s, [a, b, c]), &d) in tri.iter().zip(&delta) {
            let (pa, pb, pc) = (y[a], y[b], y[c]);
            let u = unit_eps(cross(sub(pa, pb), sub(pc, pb)), 1e-8);
            rot(&mut y, pb, u, d, &t.hdistal[t.ang_tor[s]]);
        }
        let target = dihedrals(x0, &t.hquads);
        set_torsions(&mut y, &t.hquads, &t.hdistal, &target);
        y
    }

    /// The flanking angles (degrees: x1, x2, chain..., y1, y2) of every linkage of `x`, the quantities the table sets
    /// (`flank._link_angles`).
    pub fn link_angles(&self, x: &[[f64; 3]]) -> Vec<Vec<f64>> {
        let at = |op: &TwoAngles| -> [f64; 2] {
            let pa = x[op.a];
            [0, 1].map(|k| angle(sub(x[op.x], pa), sub(x[op.n[k]], pa)).to_degrees())
        };
        self.links
            .iter()
            .map(|l| {
                let mut v = at(&self.ops2[l.x]).to_vec();
                for &k in &l.chain {
                    let op = &self.ops1[k];
                    let pa = x[op.a];
                    v.push(angle(sub(x[op.p], pa), sub(x[op.q], pa)).to_degrees());
                }
                v.extend(at(&self.ops2[l.y]));
                v
            })
            .collect()
    }

    /// [`FlankPlan::apply`] for an f32 template (the engine's): computed in f64, returned as f32.
    pub fn apply_f32(&self, t: &TreeTables, template: &[P3]) -> Vec<P3> {
        let x64: Vec<[f64; 3]> = template
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        self.apply(t, &x64)
            .into_iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect()
    }

    /// [`FlankPlan::apply_bridge`] for an f32 template.
    pub fn apply_bridge_f32(&self, t: &TreeTables, template: &[P3]) -> Result<Vec<P3>> {
        let x64: Vec<[f64; 3]> = template
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
            .collect();
        Ok(self
            .apply_bridge(t, &x64)?
            .into_iter()
            .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> String {
        // two levels' worth of contexts are enough to test the reader and the back-off
        let mut tables = String::new();
        for (i, lv) in LEVELS.iter().enumerate() {
            let rows = if i == 3 {
                r#"[["(DGalpb,1,4,DGlcpNAc)",0,5,17,[109.0,110.0,111.0,112.0]]]"#
            } else if i == 5 {
                r#"[["((1,4),F)",0,7,30,[100.0,101.0,102.0,103.0]],["((1,4),F)",1,2,2,[1.0,2.0,3.0,4.0,5.0]]]"#
            } else {
                "[]"
            };
            tables += &format!("{}\"{lv}\":{rows}", if i == 0 { "" } else { "," });
        }
        format!(
            r#"{{"kind":"flank_table","version":1,"source":{{"n_train":859,"n_instances":5063}},
               "levels":["d","c","b","a","e","f"],
               "counts":{{"d":0,"c":0,"b":0,"a":1,"e":0,"f":2}},
               "code_table":{{"YB":["DGlcpNAc","b"]}},"tables":{{{tables}}}}}"#
        )
    }

    /// A valid version 2 table: the version 1 table of the tests with its bridge means and the support of its one linkage type.
    fn tiny_v2() -> String {
        let t = tiny()
            .replace("\"version\":1", "\"version\":2")
            .replace(
                "[109.0,110.0,111.0,112.0]",
                "[109.0,110.0,111.0,112.0],118.5",
            )
            .replace(
                "[100.0,101.0,102.0,103.0]",
                "[100.0,101.0,102.0,103.0],117.0",
            )
            .replace("[1.0,2.0,3.0,4.0,5.0]", "[1.0,2.0,3.0,4.0,5.0],90.0");
        t.trim_end().strip_suffix('}').expect("a json object").to_string()
            + ",\"support\":{\"n_train\":859,\"rare_below\":5,\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":5}}}"
    }

    fn bad_in(doc: &str, from: &str, to: &str) {
        assert!(doc.contains(from), "the fixture does not contain {from}");
        assert!(
            FlankTable::from_json_str(&doc.replace(from, to)).is_err(),
            "accepted after replacing {from} by {to}"
        );
    }

    #[test]
    fn reads_a_table_and_backs_off() {
        let t = FlankTable::from_json_str(&tiny()).unwrap();
        assert_eq!(t.counts, [0, 0, 0, 1, 0, 2]);
        let keys = |a: &str, f: &str| {
            [
                "d".to_string(),
                "c".to_string(),
                "b".to_string(),
                a.to_string(),
                "e".to_string(),
                f.to_string(),
            ]
        };
        // the finest level that holds the context wins
        let (lv, e) = t
            .lookup(&keys("(DGalpb,1,4,DGlcpNAc)", "((1,4),F)"), 0)
            .unwrap();
        assert_eq!((LEVELS[lv], e.n_glycans), ('a', 5));
        // another a-context falls back to f
        let (lv, e) = t.lookup(&keys("(x)", "((1,4),F)"), 0).unwrap();
        assert_eq!((LEVELS[lv], e.n_glycans), ('f', 7));
        // the number of chain angles is part of the context
        let (lv, e) = t.lookup(&keys("(x)", "((1,4),F)"), 1).unwrap();
        assert_eq!((LEVELS[lv], e.mean.len()), ('f', 5));
        assert!(t.lookup(&keys("(x)", "((1,4),T)"), 0).is_none());
        assert!(t.lookup(&keys("(x)", "((1,4),F)"), 2).is_none());
        assert_eq!(t.mono("YB"), ("DGlcpNAc", "b"));
        assert_eq!(t.mono("ZZ"), ("ZZ", ""));
        let info = t.info();
        assert_eq!((info.n_train, info.n_instances), (Some(859), Some(5063)));
    }

    #[test]
    fn refuses_a_table_that_is_not_one() {
        let bad = |from: &str, to: &str| {
            assert!(
                FlankTable::from_json_str(&tiny().replace(from, to)).is_err(),
                "{to}"
            )
        };
        bad("\"flank_table\"", "\"other\"");
        bad("\"version\":1", "\"version\":3");
        // a version 2 table has its bridge means and its support block, each checked on its own
        let v2 = tiny_v2();
        FlankTable::from_json_str(&v2).expect("the v2 fixture is valid");
        bad_in(&v2, ",\"support\":{\"n_train\":859,\"rare_below\":5,\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":5}}", "");
        bad_in(&v2, ",118.5", ""); // a row without its bridge mean
        bad_in(
            &v2,
            "\"n_train\":859,\"rare_below\"",
            "\"n_train\":860,\"rare_below\"",
        );
        bad_in(
            &v2,
            "\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":5}",
            "\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":900}",
        );
        bad_in(
            &v2,
            "\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":5}",
            "\"link_types\":{\"(DGalpb,1,4,DGlcpNAc)\":2}",
        );
        bad("\"counts\":{\"d\":0", "\"counts\":{\"d\":3");
        bad("[109.0,110.0,111.0,112.0]", "[109.0,110.0,111.0]");
        bad("[109.0,110.0,111.0,112.0]", "[109.0,110.0,111.0,181.0]");
        bad("\"levels\":[\"d\",\"c\"", "\"levels\":[\"c\",\"d\"");
    }

    #[test]
    fn text_helpers() {
        assert_eq!(pos_of("C4"), "4");
        assert_eq!(pos_of("O6"), "6");
        assert_eq!(pos_of("C2N"), "2");
        assert_eq!(pos_of("HO1"), "1");
        assert_eq!(pos_of("ROH"), "ROH");
        assert_eq!(tail("UYB"), "YB");
        assert_eq!(tail("ROH"), "OH");
        let set: BTreeSet<String> = ["(6,DGalpb1)", "(3,DNeup5Aca2)", "(6,DGalpb1)"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(set_text(set), "{(3,DNeup5Aca2),(6,DGalpb1)}");
        assert_eq!(set_text(BTreeSet::new()), "{}");
    }

    #[test]
    fn rotation_sets_an_angle() {
        // turn one atom about the origin until its angle with another is 60 degrees
        let mut x = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        let (p, q) = (sub(x[0], x[2]), sub(x[1], x[2]));
        assert!((angle(p, q) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let target = 60f64.to_radians();
        let pivot = x[2];
        rot(&mut x, pivot, unit(cross(p, q)), target - angle(p, q), &[1]);
        let a = angle(sub(x[0], x[2]), sub(x[1], x[2]));
        assert!((a - target).abs() < 1e-12, "{a}");
        assert!(
            (norm(x[1]) - 1.0).abs() < 1e-12,
            "a rotation keeps the length"
        );
        assert_eq!(x[0], [1.0, 0.0, 0.0]);
    }
}
