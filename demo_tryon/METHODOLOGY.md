# Hybrid Virtual Try-On Pipeline Methodology

Date: 2025-11-07

## 1. Motivation
Single-architecture virtual try-on systems often face trade-offs between geometric alignment quality, garment detail preservation, and body realism. Vooncels in a simple concatenation-based diffusion workflow aided by robust automatic masking (SCHP + DensePose), but it omits explicit geometric warping and post-diffusion high-frequency garment refinement stages. This hybrid pipeline integrates specialized components to address distinct subproblems:
- Semantic understanding (ACGPN parsing)
- Source clothing removal with body preservation (VoontoMasker)
- Fine garment alignment (PF-AFN TPS warper)
- Coarse composition (ACGPN generator)
- High-fidelity refinement (StableVITON diffusion refiner)

## 2. Component Roles and Rationale
| Stage | Component | Role | Why it Matters |
|-------|-----------|------|----------------|
| Parsing | ACGPN Parser | Produce semantic label map S | Enables structured warping & targeted masking |
| Masking | VoontoMasker (SCHP + DensePose) | Create agnostic mask M | Prevent original garment leakage |
| Warping | PF-AFN Warper (TPS) | Generate warped garment G_w | Reduces spatial misalignment burden on generator |
| Coarse Gen | ACGPN Generator | Fuse I_agn + G_w | Produces plausible base try-on |
| Refinement | StableVITON Refiner | Enhance I_coarse → I_out | Restores detail, lighting consistency |

## 3. Data Contracts
### 3.1 Inputs
- Person image `I_p`: RGB uint8 (H×W×3). Typical sizes: 512×384, 1024×768.
- Garment image `I_g`: RGB uint8; resized to match `I_p` or canonical size.
- Optional precomputed: parsing map `S` (int labels), agnostic mask `M`, warped garment `G_w`.

### 3.2 Intermediates
| Symbol | Shape | Type | Description |
|--------|-------|------|-------------|
| S | H×W | int / one-hot | Semantic labels (face, hair, arms, torso, bg, etc.) |
| M | H×W | {0,1} | Agnostic body mask preserving parts, removing clothes |
| I_agn | H×W×3 | float | Person image masked: I_p * M |
| G_w | H×W×3 | float | Warped garment aligned to body |
| I_coarse | H×W×3 | float | Coarse try-on output from generator |
| I_out | H×W×3 | float | Final refined image |

### 3.3 Normalization
- Parsing network expects normalized tensors (e.g., ImageNet mean/std). Confirm each component’s required transform.
- Diffusion refiner typically expects `[-1,1]` scaled inputs; convert after coarse generation.
- Maintain consistent interpolation (bilinear for images, nearest for label maps).

## 4. Detailed Algorithmic Flow
```
Input: I_p, I_g
1. S = Parse(I_p)
2. M = AutoMask(I_p, S)  # SCHP + DensePose fusion
3. I_agn = I_p * M
4. G_w = TPSWarp(I_g, S)  # PF-AFN warper
5. I_coarse = Gen(I_agn, G_w, S)
6. I_out = DiffusionRefine(I_coarse, cond_person=I_p, cond_garment=I_g)
Output: I_out
```

## 5. Mask Generation Mechanics (VoontoMasker)
- SCHP produces semantic segmentation of body parts.
- DensePose yields UV / part indices for dense region localization.
- Combine: retain skin / face / hair / limbs; remove torso garment areas.
- Post-process:
  - Fill small holes inside preserved regions.
  - Optional erosion on removed garment region to prevent edge contamination.

## 6. Parsing (ACGPN)
- Network outputs per-pixel class probabilities; argmax to label map.
- Convert to one-hot channels for generator conditioning if required.
- May extract landmarks (e.g., neck, shoulders) from class boundaries for warper correspondences.

## 7. Warping (PF-AFN) with Thin-Plate Spline (TPS)
### 7.1 TPS Formulation
Given control points `P_src = {p_i}` on garment and target control points `P_tgt = {q_i}` on body (derived from parsing), solve for warp function `T(x)` minimizing:
$$
E(T) = \sum_i \|T(p_i) - q_i\|^2 + \lambda R(T)
$$
Where regularizer `R(T)` encodes second-order smoothness of the spline.
### 7.2 Implementation Notes
- PF-AFN predicts correspondence confidence maps; selects anchor points.
- Construct TPS parameters (weights + affine terms) → generate sampling grid.
- Resample `I_g` to produce `G_w`.
- Fallback: If insufficient anchors, degrade to affine transform.

## 8. Coarse Composition (ACGPN Generator)
### 8.1 Inputs
- Masked person `I_agn` (with removed torso clothing)
- Warped garment `G_w`
- Parsing map `S` (one-hot or embedding)
### 8.2 Architecture
- Encoder-decoder with spatially adaptive normalization (e.g., SPADE) driven by parsing channels.
- Multi-scale skip connections maintain body structure continuity.
### 8.3 Losses (optional fine-tune)
- Reconstruction: L1 / Charbonnier between `I_coarse` and ground truth try-on.
- Perceptual: VGG feature distance.
- Adversarial: PatchGAN for local realism.
- Style: Gram matrix to preserve texture style.
- Semantic consistency: Encourage garment region in `I_coarse` to match segmentation predictions.

## 9. Diffusion Refinement (StableVITON)
### 9.1 Conditioning Strategy
- Base image: `I_coarse` converted to latent space via VAE encoder.
- Additional conditioning: person identity (face region), garment crop, optional text prompt ("realistic fabric texture").
### 9.2 Denoising
- Scheduler (DDIM/DPMSolver) steps from noise_t to noise_0.
- Guidance scale: moderate (e.g., 3–7) to avoid hallucinating new garments.
### 9.3 Losses (if fine-tuning refiner)
- Latent reconstruction vs. ground truth high-quality image.
- Perceptual + LPIPS.
- Optional CLIP similarity for preserving overall appearance.

## 10. Caching & Efficiency
| Cache Item | Benefit |
|------------|---------|
| Parsing map S | Avoid re-running expensive segmentation for repeated garments |
| Agnostic mask M | Reuse for different garments on same person |
| Warped garment G_w | Test multiple refinement settings without re-warping |

- Batch operations: Group parsing & masking across multiple persons.
- Mixed precision: Enable fp16/bf16 in warper, generator, and diffusion stages.

## 11. CLI Design (Proposed)
```
python demo_tryon/run_pipeline.py \
  --person path/to/person.jpg \
  --garment path/to/garment.jpg \
  --output out.png \
  --cache_dir .cache \
  --no_refine  # (Optional) skip diffusion refiner
```
Options:
- `--save_intermediates`: store S, M, G_w, I_coarse
- `--warp_fallback affine`: force fallback mode
- `--guidance_scale 5.0`: diffusion guidance tuning
- `--resolution 1024x768`: override default

## 12. Evaluation Protocol
### 12.1 Metrics
- Structural: SSIM, PSNR (paired case)
- Perceptual: LPIPS, FID, KID
- Garment detail: Edge preservation (Canny overlap), texture contrast retention
- Fit quality: Overlap IoU between predicted garment mask and ground truth
- Human study: Preference ranking on realism & fit

### 12.2 Ablations
| Variant | Purpose |
|---------|---------|
| - Warper removed | Assess geometric impact |
| - Refiner removed | Impact of diffusion polish |
| - Mask replaced by simple parsing-based removal | Evaluate AutoMasker contribution |
| - Guidance scale sweep | Balance detail vs. stability |

### 12.3 Reporting
Produce table:
```
Model Variant | SSIM | LPIPS | FID | Edge Retention | User Pref (%)
Hybrid (full) | ...  | ...   | ... | ...            | ...
No Warper     | ...  | ...   | ... | ...            | ...
No Refiner    | ...  | ...   | ... | ...            | ...
```

## 13. Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|-----------|
| TPS failure with extreme poses | Misaligned garment | Fallback affine / multi-hypothesis warps |
| Over-refinement hallucination | Garment pattern drift | Lower guidance scale; add pattern-preservation loss |
| Version conflicts | Runtime errors | Isolated virtual env; dependency pinning |
| Mask errors (over-removal) | Missing body regions | Confidence thresholding; hole filling |

## 14. Extension Ideas
- Text-guided attribute editing ("add denim texture").
- Multi-garment layering (outer + inner). Extend mask logic to hierarchical composition.
- Video consistency: temporal smoothing and optical-flow guided warping.
- 3D surface mapping: combine DensePose UV alignment with learned depth for better drape simulation.

## 15. Minimal Pseudocode (Expanded)
```python
person = load_image(person_path)
garment = load_image(garment_path)
S = cache_or_compute_parse(person)
M = cache_or_compute_mask(person, S)  # AutoMasker
I_agn = apply_mask(person, M)
G_w = cache_or_compute_warp(garment, S)
I_coarse = generator_forward(I_agn, G_w, S)
if refine:
    I_out = diffusion_refine(I_coarse, cond_person=person, cond_garment=garment)
else:
    I_out = I_coarse
save(I_out)
```

## 16. Versioning & Reproducibility
Record:
- Git commits for each source repository (VoonCGPN, PF-AFN, StableVITON)
- Python + CUDA versions
- Exact dependency versions (diffusers, peft, torch, etc.)
- Random seed used for diffusion

Store metadata alongside output:
```json
{
  "person": "person.jpg",
  "garment": "garment.jpg",
  "seed": 555,
  "resolution": "1024x768",
  "modules": {
    "parser": "ACGPN@commit_hash",
    "mask": "VoontoMasker@commit_hash",
    "warper": "PF-AFN@commit_hash",
    "generator": "ACGPN Gen@commit_hash",
    "refiner": "StableVITON@commit_hash"
  },
  "guidance_scale": 5.0
}
```

## 17. Summary
The hybrid pipeline structurally decomposes virtual try-on into five specialized stages, each addressing a high-variance subtask: semantics, garment removal, alignment, composition, and detail enhancement. This modularity enables targeted upgrades, clearer debugging, and competitive image quality through synergy of geometry + diffusion refinement.

---
End of methodology.
