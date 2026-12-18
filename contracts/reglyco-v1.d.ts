export type ReGlycoProfile = 'public' | 'full';
export type WorkflowId = 'uniprot' | 'n_scan' | 'site_build' | 'ensemble' | 'relax' | 'validate' | 'refine' | 'density' | 'saxs';
export interface SiteKey { model: number; chain: string; residueNumber: number; insertionCode?: string | null }
export interface SiteAssignment {
  id: string; site: SiteKey; residueName: string; glycanId: string;
  anomer: 'alpha' | 'beta' | 'unknown'; level: 1 | 2 | 3;
  provenance: 'uniprot' | 'scan' | 'manual'; sourceDescription?: string;
  evidence?: string; glycanAsset?: string; excluded?: boolean; unresolved?: boolean;
  /** Explicitly replace the deposited glycan at this attachment site. */
  replaceExisting?: boolean;
  /** Identifier for the deposited glycan being replaced, when known. */
  existingGlycanId?: string | null;
  /** Residues in the deposited glycan tree, used as a parser-independent fallback. */
  existingGlycanResidues?: SiteKey[];
}
export interface ProgressEvent { stage: string; message: string; current?: number; total?: number; fraction?: number }
export interface ValidationFinding {
  code: string; severity: 'info' | 'warning' | 'error'; message: string;
  site?: SiteKey; observed?: number; expected?: string;
  domain?: string; origin?: 'inherited from input' | 'inherited from glycan asset' | 'introduced' | 'resolved' | string;
  stage?: string; frame?: number; glycanIndex?: number; glycan?: string; linkage?: string;
  involvedAtoms?: string[]; metric?: string; policy?: string; policyVersion?: string;
}
export interface StericPolicy {
  prescreenDistanceAngstrom: number; clearOverlapAngstrom: number;
  hardOverlapAngstrom: number; model: string;
}
export interface StericContact {
  first: number; second: number; distanceAngstrom: number; overlapAngstrom: number;
  class: 'clear' | 'advisory' | 'hard';
}
export interface StericSummary {
  contacts: StericContact[]; clearCount: number; advisoryCount: number; hardCount: number;
  maximumOverlapAngstrom: number; totalOverlapAngstrom: number;
}
export interface StrictSearchSiteDiagnostic {
  site: SiteKey; phiDegrees: number; psiDegrees: number;
  phiComponent: number; psiComponent: number;
  phiWithin95: boolean; psiWithin95: boolean;
  phiLower95Degrees?: number; phiUpper95Degrees?: number;
  psiLower95Degrees?: number; psiUpper95Degrees?: number;
  stericScore: number;
}
export interface StrictSearchDiagnostics {
  generation: number; frozenSites: number; evaluations: number; repaired: boolean;
  sites: StrictSearchSiteDiagnostic[]; outlierSites?: SiteKey[]; vdwOutlierSites?: SiteKey[];
  vdwHardContacts?: number; vdwAdvisoryContacts?: number;
  vdwMaxOverlapAngstrom?: number; vdwTotalOverlapAngstrom?: number;
  vdwContacts?: string[]; bestCandidatePdb: string;
}
export interface ValidationSummary {
  valid: boolean; findings: ValidationFinding[]; warnings: string[]; errors: string[];
  componentDictionaryVersion?: string; stericPolicy?: StericPolicy; stericSummary?: StericSummary;
}
export type TorsionAssessment = 'core' | 'allowed' | 'tail' | 'outlier' | 'no_reference';
export interface TorsionObservation {
  domain: string; origin: string; stage: string; frame?: number;
  site?: string; branchPath?: string[]; branch_path?: string[];
  glycanIndex: number; linkage: string; involvedAtoms?: string[];
  phiDegrees?: number; psiDegrees?: number; omegaDegrees?: number;
  populationPercentile?: number; assessment: TorsionAssessment;
  nearestPopulation?: number; selectedPopulation?: number; policyVersion?: string;
  /** Definitions φ/ψ/ω were measured with: those of the reference's GlycoShape entry
   * ('glycoshape-v1': ψ C(x±1), ω C4–C5–C6–O6; 'glycoshape-v2': IUPAC, ω O5–C5–C6–O6),
   * or ReGlyco's own ('glycoshape-v2') without a reference. */
  angleConvention?: string; conventionsVersion?: number | null;
}
export interface AttachmentTorsionObservation {
  domain?: string; origin?: string; site: string; stage: string; frame?: number; phiDegrees: number; psiDegrees: number;
  glycanIndex?: number; linkage?: string; involvedAtoms?: string[];
  populationPercentile?: number; assessment: TorsionAssessment;
  selectedPhiComponent?: number; selectedPsiComponent?: number; policyVersion?: string;
}
export interface SearchDiagnostics {
  selectionPolicy?: string; priorModel?: string; description?: string;
  populationSize?: number; generationLimit?: number; searchBudget?: number;
  evaluations?: number; validCandidates?: number;
  firstFeasibleScore?: number | null; finalPriorScore?: number | null;
  terminationReason?: string;
  sites?: Array<{ site?: unknown; conformerId?: string; conformerProbability?: number | null;
    attachmentLogDensity?: number | null; jointPriorScore?: number | null;
    phiDegrees?: number; psiDegrees?: number; stericScore?: number; populationSource?: string;
    /**
     * The verdict on the exported model for an N-glycan, by the rule Repack reports by: the glycan
     * overlaps an amino acid by more than 0.6 Å of van der Waals radii. `vdwOverlap` is the deepest
     * such overlap (Å), `severePartners` the residues, deepest first.
     */
    severeClash?: boolean; vdwOverlap?: number | null; severePartners?: string[] }>;
  populationSources?: string[];
}
export type SearchBudgetMode = 'auto' | 'manual';
export interface SearchBudgetResolution {
  version: string; requestedMode: SearchBudgetMode;
  populationSize: number; generations: number; totalBudget: number;
  requiredWork: number; autoCapPopulation: number; autoCapGenerations: number;
  capped: boolean; siteCount: number; componentSizes: number[]; graphEdges: number;
  maximumDegree: number; largestComponentSize: number; sitePoseNeeds: number[];
  conformerCounts: number[]; vmmBasinCounts: number[]; rotamerCounts: number[];
  terminationReason?: string | null;
}
export interface TorsionPopulation {
  index: number; level?: number; parentIndex?: number; color?: string; weight?: number;
  phiMean?: number; psiMean?: number; omegaMean?: number;
  phiKappa?: number; psiKappa?: number; omegaKappa?: number;
  medoidPhi?: number; medoidPsi?: number; medoidOmega?: number;
  sourceCluster?: number;
}
export interface TorsionContour {
  mass?: number; bins?: number; grid?: number[]; counts?: number[]; threshold?: number;
}
export interface TorsionClusterGrid {
  id?: number; pct?: number; color?: string;
  phiPsi?: TorsionContour; phiOmega?: TorsionContour; psiOmega?: TorsionContour;
  phiHist?: number[]; psiHist?: number[]; omegaHist?: number[];
}
export interface TorsionReference {
  version?: string; sourceDatabase?: string; source_database?: string; contentHash?: string; content_hash?: string;
  canonicalLinkage?: string; canonical_linkage?: string; branchPath?: string[]; branch_path?: unknown[];
  phiPsi?: TorsionContour; phiOmega?: TorsionContour; psiOmega?: TorsionContour;
  phiOmegaContours?: TorsionContour[]; phi_omega_contours?: TorsionContour[];
  psiOmegaContours?: TorsionContour[]; psi_omega_contours?: TorsionContour[];
  populations?: TorsionPopulation[]; contours?: TorsionContour[]; clusters?: TorsionClusterGrid[];
  /** Torsion definitions of the GlycoShape entry (`torsions.conventions.version`); absent = version 1. */
  angleConvention?: string; angle_convention?: string;
  conventionsVersion?: number; conventions_version?: number;
}
export interface AttachmentVmmComponent {
  index: number; meanDegrees: number; concentration: number; weight: number;
  lower95Degrees?: number; upper95Degrees?: number;
}
export interface AttachmentReference {
  site: string | SiteKey; phi: AttachmentVmmComponent[]; psi: AttachmentVmmComponent[];
  selectedPhiComponent?: number; selectedPsiComponent?: number;
  phiWithinVmm95?: boolean; psiWithinVmm95?: boolean;
}
export interface EnsembleTorsionSummary {
  frames: number; observedFrames?: number[]; outlierFrames?: number[];
  linkageOutlierRates?: Record<string, number>;
  circularMeans?: Record<string, [number, number]>;
  circularDispersion?: Record<string, [number, number]>;
  clusterCoverage?: Record<string, number>;
}
export interface TorsionClusterComparison {
  index: number; color?: string; referenceFraction: number; observedFraction: number;
  observedFrames: number; differencePercentagePoints: number;
}
export interface TorsionClusterDistribution {
  key: string; site?: string; glycanIndex?: number; branchPath: string[]; linkage: string;
  frames: number; unassignedFrames: number; clusters: TorsionClusterComparison[];
}
/** Geometry of one N-glycosylation site that a reader can judge. */
export interface RepackSiteGeometry {
  /** Largest van der Waals overlap (Å) of the first sugar or the Asn amide with the rest of the protein; above 0.6 it is a severe clash. */
  root_overlap: number;
  /** The same for the whole glycan. */
  glycan_overlap: number;
  /** Degrees of the CB–CG–ND2–C1 dihedral from planar; above 15 the amide is twisted. */
  amide_deviation: number;
  /** ND2–C1 distance (Å). */
  link_bond: number;
  /** CG–ND2–C1 angle (degrees). */
  link_angle: number;
  /** Degrees of the worst pyranose ring from the nearer chair pole (Cremer–Pople θ; ⁴C₁ or ¹C₄); 90 is a boat or a skew. */
  worst_ring_theta: number;
}
export interface RepackResidue { chain: string; number: number; insertion_code?: string | null }
export type RepackSite = { site: { anchor: RepackResidue; glycan: RepackResidue[] } } & (
  | { status: 'repaired'; before: RepackSiteGeometry; after: RepackSiteGeometry; root_shift: number; glycan_shift: number; neighbours: RepackResidue[]; glycan_residues: number; iterations: number; converged: boolean }
  | { status: 'kept'; reason: string }
);
/** `analysis.repack` of a run with `options.repack`. */
export interface RepackAnalysis { method: string; options: Record<string, unknown>; sites: RepackSite[] }
/** One relaxed candidate pose of a placed first sugar. */
export interface PlacedCandidate { index: number; stage1_score: number; energy: number | null; value: number; rmsd_to_chosen: number | null; terms: [number, number, number]; root: [number, number, number][] | null }
/** Where Place put the first sugar of an N-glycan (angles in degrees, lengths in Å). */
export interface Placement {
  anchor: RepackResidue; chi1: number; chi2: number; phi: number;
  /** CG, ND2, OD1. */
  side: [number, number, number][];
  /** The GlcNAc's heavy atoms: C1 C2 C3 C4 C5 C6 C7 C8 N2 O3 O4 O5 O6 O7. */
  root: [number, number, number][];
  neighbours: [RepackResidue, string, [number, number, number]][];
  candidates: PlacedCandidate[]; chosen: number;
  /** Relaxed candidates whose first sugar ends within 1 Å of the chosen one, itself included. */
  agreement: number;
  /** Deepest van der Waals overlap of the amide and the first sugar with the protein. */
  overlap: number; amide_deviation: number; ring_theta: number;
}
/**
 * `placed`: the glycan was built on the placement. `released`: the rest of the glycan could not
 * follow the placed first sugar without a clash, so the site was built from its attachment angles
 * (the asparagine keeps the placed side chain). `kept`: nothing could be placed.
 */
export type PlaceSite = { anchor: RepackResidue } & (
  | { status: 'placed'; placement: Placement }
  | { status: 'released'; placement: Placement; reason: string }
  | { status: 'kept'; reason: string }
);
/**
 * `analysis.place` of a Build with `options.repack` and the `packer.safetensors` asset: the
 * asparagines whose first sugar was placed before the glycan was built on it.
 */
export interface PlaceAnalysis { method: string; options: Record<string, unknown>; sites: PlaceSite[] }
export interface ReportAnalysis {
  torsionReferences?: TorsionReference[]; torsionObservations?: TorsionObservation[];
  attachmentReferences?: AttachmentReference[]; attachmentObservations?: AttachmentTorsionObservation[];
  ensembleTorsion?: EnsembleTorsionSummary; clusterDistributions?: TorsionClusterDistribution[];
  searchDiagnostics?: SearchDiagnostics;
  searchBudget?: SearchBudgetResolution;
  /** A GlcNAc scan: the sites (CHAIN:NUMBER) whose GlcNAc is in the output structure. */
  scanModel?: { sites: string[] };
  [key: string]: unknown;
}
export interface ReGlycoOptions {
  ensembleMode?: "sampled" | "conformer_collection";
  ensembleBurnInSteps?: number;
  ensembleThinningSteps?: number;
  computeBackend?: 'auto' | 'cpu' | 'webgpu';
  /** Numerical target for sampled energy/interaction ensembles. */
  samplingTarget?: 'cpu_reference_v1' | 'webgpu_f32_v1';
  preMinimization?: boolean;
  /** Optional in the editor; submitted Build/Ensemble requests contain the effective seed. */
  seed?: number;
  /** Provider residue-name convention for Build/Ensemble; omitted legacy requests mean PDB. */
  outputFormat?: 'PDB' | 'GLYCAM';
  /** Search budget selection for attachment Build/Ensemble workflows. */
  searchBudgetMode?: SearchBudgetMode;
  postRelax: boolean; scanRotamers: boolean;
  /**
   * Repack the attachment sites: a Build repairs the N-glycans it built, and `relax` repairs the
   * ones its input already has (a co-folded model, a deposit). The pose is kept; clashes of the
   * first sugar, the Asn–GlcNAc amide and the N–C1 bond are put right. `analysis.repack` lists
   * every site ({@link RepackAnalysis}); the coordinates before are the `pre-repack.pdb` artifact.
   *
   * A Build that is also given the asset `packer.safetensors` (the weights of the side-chain
   * packer, in the release bundle under `packer/`) first places the first sugar of every N-glycan
   * it is about to build: the asparagine's side chain and the sugar's pose are chosen from the
   * protein around the site, and the search then only chooses the conformer of the rest of the
   * glycan. `analysis.place` lists those sites ({@link PlaceAnalysis}).
   */
  repack?: boolean;
  ensembleFrames: number; ensembleTemperatureK: number;
  ensembleMhChains: number; ensembleBurnInSweeps: number;
  ensembleThinningAccepted: number; calculateSasa: boolean;
  calculateHotspots: boolean; scoringMode: 'steric_prior' | 'full_energy' | 'protein_glycan_interaction';
  useObc2: boolean; localRadius: number; populationSize: number; generations: number;
  /** Density workflow (GlycoFlow, native full profile only): map resolution; default: the input's REMARK 2 record. */
  densityResolution?: number;
  [key: string]: unknown;
}
export interface ReglycoRunRequestV1 {
  schemaVersion: 1; workflow: WorkflowId; profile: ReGlycoProfile;
  input: { kind: 'uniprot' | 'pdb_id' | 'upload' | 'job'; label: string; sourceId?: string; sourceUrl?: string; asset: string; sha256: string };
  assignments: SiteAssignment[]; options: ReGlycoOptions; parentJobId?: string; createdAt: string;
}
export interface WorkflowArtifact { name: string; mediaType: string; role: 'input' | 'structure' | 'analysis' | 'report' | 'provenance' | 'other'; data: string | Uint8Array }
export interface WorkflowReport {
  workflow: WorkflowId; title: string; summary: string; generatedAt: string;
  engineVersion: string; inputSha256: string;
  sites: Array<{ site: SiteKey; glycanId?: string; status: string; score?: number; details?: Record<string, unknown> }>;
  validation: ValidationSummary; analysis: ReportAnalysis; provenance: Record<string, unknown>;
}
export interface WorkflowBundle {
  schemaVersion: 1; status: 'succeeded' | 'partial' | 'failed' | 'cancelled'; workflow: WorkflowId;
  primaryStructure?: string; report: WorkflowReport; artifacts: WorkflowArtifact[]; warnings: string[]; error?: string;
}
