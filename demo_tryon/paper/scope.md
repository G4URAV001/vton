# Scope

## 1. Objectives
The hybrid virtual try-on pipeline targets high-fidelity garment transfer under diverse human poses while preserving identity (face, hair, skin tone) and garment characteristics (texture granularity, pattern integrity, logo fidelity). We focus on still-image virtual try-on (single-frame), emphasizing robustness across upper-body and full-body garments in publicly available benchmark datasets (VITON-HD, DressCode). The system is engineered for modular experimentation: each stage (parsing, masking, warping, composition, refinement) exposes explicit interfaces to enable isolated improvements.

## 2. Problem Boundary
Included:
- Single-person 2D image garment replacement.
- Garment categories: tops, dresses, outerwear, lower-body items (as supported by benchmark datasets).
- Semantic parsing, agnostic masking, TPS warping, coarse composition, diffusion refinement.
- Evaluation on perceptual, alignment, identity, and texture metrics.

Excluded (Non-Goals):
- Multi-person scenes, group try-on.
- Temporal/video consistency (future extension).
- 3D physics-based drape simulation or cloth-body collision modeling.
- Real-time (<100 ms) inference optimization.
- Text-to-garment synthesis or generative garment design.

## 3. Assumptions
- Input person image is front- or near-front-facing with sufficient body visibility for parsing and warping anchor extraction.
- Garment image is a clean product shot or dataset-provided item with minimal background clutter.
- Pre-trained component weights (parser, warper, generator, refiner) are available and loadable under consistent dependency versions.
- Computational environment provides a GPU with ≥8 GB VRAM for 1024×768 refinement using mixed precision.

## 4. Data & Preprocessing
Datasets:
- VITON-HD: High-resolution paired/unpaired person–garment examples including agnostic masks (or derivable).
- DressCode: Category-separated (upper, lower, dresses) with parsing-compatible resolution.

Preprocessing steps:
1. Resolution normalization (resize person and garment to canonical size); maintain aspect ratio with padding if required.
2. Parsing map generation (ACGPN parser) cached per person image.
3. Agnostic mask creation (SCHP + DensePose fusion) cached; hole filling and optional edge smoothing.
4. Garment warping (TPS) using parsing-derived anchors; fallback to affine if insufficient landmarks.

## 5. Interfaces & Contracts
- Parsing output S: int label map (H×W), optional one-hot tensor (C×H×W).
- Mask M: binary (H×W); identity-critical regions preserved.
- Warped garment G_w: RGB image tensor aligned to person coordinate frame.
- Coarse composition input set: (I_agn, G_w, S_onehot).
- Refiner conditioning: coarse image + optional garment crop + person image (face emphasis).

## 6. Evaluation Axes
1. Geometry & Fit: boundary IoU, sleeve/collar alignment error (distance between predicted and ground-truth edge contours).
2. Appearance & Texture: LPIPS, FID/KID, frequency energy retention in mid/high bands.
3. Identity Preservation: Face embedding cosine similarity, skin tone histogram divergence.
4. Garment Fidelity: Pattern structural similarity (SSIM restricted to garment mask), edge preservation (Canny overlap), color shift ΔE.
5. Robustness: Performance across pose difficulty buckets (categorize by joint angle variance) and occlusion severity.

## 7. Ablation Dimensions
- Remove warper (geometry learned implicitly).
- Replace AutoMasker with parsing-only garment removal.
- Omit diffusion refiner (coarse-only pipeline).
- Guidance scale sweep (refiner stability vs. detail).
- Warp fallback strategy (TPS vs. affine vs. flow-based alternative).

## 8. Success Criteria
- ≥5% improvement in LPIPS reduction and garment edge IoU over a diffusion-only baseline without warper.
- Preservation of identity (face similarity ≥ baseline - 1%).
- No statistically significant increase in garment color shift (ΔE) versus baseline.
- Qualitative preference: ≥60% user vote favoring hybrid outputs in a blind A/B study.

## 9. Risks & Mitigations Within Scope
| Risk | Manifestation | Mitigation |
|------|---------------|------------|
| Landmark scarcity | Poor warp on extreme pose | Fallback affine; dynamic anchor expansion via edge detection |
| Mask over-erasure | Missing body regions | Confidence thresholds; morphological closing |
| Diffusion drift | Altered garment pattern | Lower guidance scale; pattern-preservation perceptual loss |
| Dependency conflicts | Load/runtime failures | Isolated environment; pinned versions; module-level import guards |

## 10. Extensibility Hooks
- Video: insert temporal smoothing module before refinement.
- Multi-layer garments: extend mask to hierarchical semantic groups.
- 3D cues: integrate depth or UV prediction stage pre-warp.
- Fairness auditing: add evaluation scripts for demographic subsets.

## 11. Deliverables (In-Scope)
- Modular code under `demo_tryon/` with runnable CLI.
- Documentation for each interface (S, M, G_w, I_coarse, I_out). 
- Benchmark report on VITON-HD and DressCode with full metric table + ablations.
- Reproducibility artifact: environment YAML + seed logs + metadata JSON.

## 12. Out-of-Scope Justification
Features like physics-based draping and multi-frame temporal coherence require simulation or recurrent constraints beyond the current modular objective; including them would dilute the focus on compositional synergy and hinder clear attribution in component ablations.

---
End of Scope.
