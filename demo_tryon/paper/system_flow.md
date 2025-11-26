# System Flow & Architecture

## 1. High-Level Overview
The hybrid Virtual Try-On (VTON) system is a **five-stage modular pipeline** operating on a single person image and a garment image:
1. Parsing (ACGPN) → semantic map `S`
2. Auto Masking (VtontoMasker: SCHP + DensePose) → agnostic mask `M`
3. Geometric Warping (PF-AFN TPS Warper) → warped garment `G_w`
4. Coarse Composition (ACGPN Generator) → coarse try-on `I_coarse`
5. Diffusion Refinement (StableVITON Refiner) → final image `I_out`

Each stage reads strongly typed intermediates and writes outputs back to a flow controller. Caching is applied after deterministic steps (parsing, masking, warping) to optimize multi-garment or multi-parameter inference.

## 2. Data Flow Diagram (Textual)
```
person.jpg ─┐                ┌─> Parsing (ACGPN) ─┐
            │                │                    v
            │                │               Semantic Map S
            │                │                    │
            │                └─> AutoMasker (SCHP+DensePose)
            │                         │
            │                         v
            │                     Mask M  ─┐
            │                               │
            └─> Apply M → I_agn              │
                                             │
garment.jpg ───────┐                         │
                    v                        │
              TPS Warper (PF-AFN) → G_w      │
                                             v
                                 Coarse Generator (ACGPN) → I_coarse
                                             │
                                             v
                                   Diffusion Refiner → I_out
```

## 3. Module Contracts
| Module | Input | Output | Deterministic | Cache Recommended |
|--------|-------|--------|---------------|-------------------|
| Parser | Person image | Semantic map S | Yes | Yes |
| AutoMasker | Person image + S | Binary mask M | Yes | Yes |
| Warper | Garment image + S | Warped garment G_w | Yes (given anchors) | Yes |
| Generator | I_agn + G_w + S | Coarse try-on I_coarse | Stochastic (dropout optional) | Optional |
| Refiner | I_coarse (+ cond) | Final image I_out | Stochastic (diffusion) | No |

## 4. Data Representations
- **person image**: RGB uint8 → tensor float32 `[0,1]` or normalized ImageNet.
- **garment image**: same normalization; optionally center-cropped/padded.
- **semantic map S**: int labels (e.g., 0=background, 1=hair, 2=face, ...). For conditioning: one-hot `C×H×W`.
- **mask M**: binary `H×W` (1 keep, 0 remove). Stored as PNG.
- **I_agn**: elementwise product `I_p * M` (broadcast mask to channels).
- **G_w**: warped garment aligned to `I_p` spatial frame.
- **I_coarse**: generator output `[H×W×3]`, may be in `[0,1]` or `[-1,1]` depending on refiner interface.
- **I_out**: final refined image `[0,1]` float32 or converted back to uint8.

## 5. Control Flow (Pseudo-Code)
```python
for pair in request_queue:
    person = load_person(pair.person_path)
    garment = load_garment(pair.garment_path)

    S = cache.get_or_compute("parse", person, parse_person)
    M = cache.get_or_compute("mask", (person, S), generate_mask)
    I_agn = apply_mask(person, M)
    G_w = cache.get_or_compute("warp", (garment, S), warp_garment)

    I_coarse = generate_coarse(I_agn, G_w, S)
    I_out = refine(I_coarse, cond_person=person, cond_garment=garment)
    save_result(I_out, pair.output_path)
```

## 6. Concurrency & Scaling
- **Batching**: Parsing and masking can batch multiple person images (shared model forward). Warping can batch garments with similar anchor extraction.
- **GPU Streams**: Warper and parser can execute concurrently if memory permits; generator waits on both outputs.
- **Caching Strategy**: Redis or local filesystem keyed by SHA256 of input image + version tag of model weights.

## 7. Error Handling & Fallbacks
| Stage | Failure | Fallback |
|-------|---------|----------|
| Parsing | Low confidence / incomplete map | Re-run at lower resolution; apply heuristic segmentation (skin detection) |
| Masking | Missing DensePose | Use parsing-only mask; mark partial reliability |
| Warping | Insufficient anchors | Switch to affine transform; log degradation flag |
| Generator | NaN loss / instability | Disable dropout; clamp inputs; revert to previous checkpoint |
| Refiner | Divergent denoising | Reduce guidance scale; switch scheduler (DDIM → Euler) |

## 8. Extensibility Layer
- **Plugin Interface**: Each module implements `forward(**inputs)` plus `describe_contract()` returning JSON describing tensor shapes & normalization.
- **Version Tagging**: Output metadata stores `{module: commit_hash, contract_version}` for reproducibility.
- **Hot-Swap**: New parser can register if it outputs identical semantic label schema; warper variants (flow-based) must produce same spatial shape for `G_w`.

## 9. Logging & Telemetry
- Per-stage timings (ms), GPU memory usage.
- Quality probes: compute garment edge overlap after warping to monitor alignment drift.
- Diffusion step metrics: average denoising residual magnitude to detect unstable guidance.

## 10. Security & Integrity
- Validate input image dimensions and channel count before processing.
- Sanitize file paths (avoid directory traversal).
- Optional watermark insertion post-refinement using lightweight frequency-domain mark.

## 11. Deployment Modes
| Mode | Purpose | Notes |
|------|---------|-------|
| Research CLI | Experimentation | Full metrics & intermediate saves |
| Service API | Production inference | Caching enabled; minimal logs |
| Batch Processor | Dataset evaluation | Parallel parsing/masking; aggregated metric export |

## 12. Performance Targets (Reference)
- 1024×768 single sample: ~ Parsing 80–120 ms, Mask 60–100 ms, Warping 40–70 ms, Coarse Gen 300–500 ms, Refinement (50 diffusion steps) 1.2–1.8 s (fp16), Total < 3 s/sample.
- Memory: <8 GB (bf16) with caching and sequential execution; concurrency increases peak usage.

## 13. Diagram Placeholder
A figure should visualize the pipeline with color-coded modules (semantic / geometry / composition / refinement) and labeled intermediates (S, M, G_w, I_coarse). Include legend referencing contract shapes.

---
End of System Flow & Architecture.
