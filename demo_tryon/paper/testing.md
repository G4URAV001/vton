# Testing Strategy and Procedures

This document defines the testing taxonomy and concrete procedures for the hybrid VTON pipeline. It covers unit tests, integration tests, regression checks, performance profiling, dataset evaluation, fairness audits, and basic CI suggestions.

## 1. Test Objectives
- Verify correctness of each module contract (shapes, dtypes, normalization).
- Ensure deterministic modules (parser, mask, warper) produce cacheable outputs and stable results across runs.
- Validate end-to-end behavior (coarse + refine) on representative pairs.
- Establish performance/latency baselines and memory footprints.
- Run ablations and metric-driven comparisons vs. baselines.
- Audit fairness across demographic slices (skin tone, body shape, gender) and pose difficulty.

## 2. Test Environments
- CPU dev: quick unit tests and linting.
- GPU dev (single-GPU): functional/integration testing (8+ GB VRAM recommended for moderate resolution).
- CI runner: CPU-based tests for most units; GPU-backed integration tests optionally on scheduled runners.
- Use isolated virtual environment (conda/venv) with pinned dependencies; store `environment.yml` or `requirements.txt`.

## 3. Unit Tests (per-module)
Create unit tests under `demo_tryon/tests/unit/` with pytest. Each test should be fast (<2s) and deterministic.

### Parser Tests
- Input: small synthetic person images + known semantic patterns.
- Asserts:
  - Output label set is a subset of allowed labels.
  - Shape == input H×W.
  - One-hot conversion yields channels == label_count.

### Mask Generator Tests
- Input: synthetic person mask examples and small real image patches.
- Asserts:
  - Output is binary; no NaNs.
  - When given a person image without clothing region, mask preserves body parts (spot-check heuristics).
  - Morphological postprocessing produces no disconnected islands of size < threshold (configurable).

### Warper Tests
- Input: simple garment quad + target anchor points.
- Asserts:
  - Warped image aligns control points within tolerance ε (pixel distance).
  - If anchors are insufficient, affine fallback completes and logs a warning.

### Generator Unit Tests
- Input: tiny tensors (downsampled) for `I_agn`, `G_w`, `S`.
- Asserts:
  - Output shape == expected H×W×3.
  - No NaNs or Infs; pixel range within expected bounds after un-normalization.

### Refiner Unit Tests
- Input: small coarse image and trivial conditioning.
- Asserts:
  - Refiner returns same-shape output.
  - Running with `seed=0` returns deterministic result for fixed scheduler seeds (if supported).

## 4. Integration Tests (end-to-end)
Place in `demo_tryon/tests/integration/`. Use 2–5 small real person–garment pairs stored in `demo_tryon/tests/data/sample_pairs/`.

### End-to-End Smoke Test
- Run entire pipeline with `--save_intermediates` on a single pair.
- Asserts:
  - Intermediates exist: `S`, `M`, `G_w`, `I_coarse`, `I_out`.
  - `I_out` is not identical to `I_p` (pixel-wise diff > small ε) and not identical to `I_coarse` when refiner enabled.

### Determinism Test (for deterministic stages)
- Rerun parsing, masking, warping twice; outputs must be bitwise-identical (or within quantization tolerance).

### Regression Test
- Compare current `I_coarse` and `I_out` to stored golden outputs; fail if LPIPS or Δ > threshold.

## 5. Performance & Profiling Tests
- Scripts in `demo_tryon/tools/profile_*` produce per-stage timing and peak GPU memory.
- Targets (example):
  - Parsing: <150 ms
  - Masking: <120 ms
  - Warping: <80 ms
  - Generator: <500 ms
  - Refiner (50 steps): <2 s
- Use `torch.profiler` or `nvprof`/`nsys` for precise traces.
- Emit CSV summary for aggregated runs.

## 6. Dataset-Scale Evaluation Tests
- Write evaluation harness `demo_tryon/eval/run_eval.py` that:
  - Loads a dataset split (VITON-HD / DressCode test set)
  - Runs pipeline in batched mode (optionally without refiner for throughput)
  - Calculates metrics: SSIM, PSNR, LPIPS, FID (requires reference set), edge IoU, garment IoU
  - Outputs per-image JSON with metadata (module versions, seed)

## 7. Fairness & Robustness Tests
- Partition evaluation sets by demographics/pose bucket.
- For each partition, compute primary metrics and compare per-partition deltas.
- Flag if performance drop > configured tolerance (e.g., 10% worse than median) for any group.

## 8. Ablation Tests
Automate runs for the variants listed in METHODOLOGY: remove warper, remove refiner, parse-only mask, guidance-scale sweep. Collect metrics and produce a summary CSV for plotting.

## 9. Automation & CI
- Suggested GitHub Actions workflow:
  - `unit-tests.yml`: runs unit tests on push; caches venv.
  - `integration-tests.yml` (optional): runs on schedule or manually; uses GPU runner or third-party GPU CI.
  - `eval-benchmark.yml`: runs evaluation on a small validation subset and uploads artifacts (metrics CSV, sample images).
- Use `tox` or `nox` to orchestrate environments and test matrices (python versions, cuda/non-cuda).

## 10. Test Data and Golden Outputs
- Store small golden outputs for regression under `demo_tryon/tests/golden/` with checksum manifests.
- For large-scale evaluation, do not check in full generated outputs; instead store metrics and small visual montages.

## 11. Failure Modes & Debugging Checklist
- If `I_out` equals `I_p` (no new garment applied):
  - Check pair file / pairing logic
  - Verify agnostic mask `M` actually removes garment region
  - Check `G_w` existence and whether it contains valid garment pixels
- If hallucination occurs (garment pattern changed):
  - Reduce diffusion guidance scale
  - Inspect conditioning passed to refiner (garment crop present?)
- If warper fails (artifacts or empty region):
  - Check anchor detection; run affine fallback
  - Visualize correspondence heatmaps

## 12. Example Commands
Run unit tests:
```bash
source Vtonn/activate
pip install -r requirements.txt
pytest demo_tryon/tests/unit -q
```
End-to-end smoke test (single pair):
```bash
python demo_tryon/demo_inference.py --person demo_tryon/tests/data/sample_pairs/p1_person.jpg \
  --garment demo_tryon/tests/data/sample_pairs/p1_garment.jpg \
  --output demo_tryon/tests/output/p1_out.png --save_intermediates
```
Run evaluation on VITON-HD subset (example):
```bash
python demo_tryon/eval/run_eval.py --dataset vitonhd --data_root /path/to/VITON-HD --output metrics/viton_subset.csv --batch_size 4
```

## 13. Acceptance Criteria
- All unit tests pass on PRs.
- Smoke integration test produces intermediates and a visually non-trivial `I_out` for a sample pair.
- Performance reports meet the reference targets for the dev GPU (allow ±20% variance).
- Evaluation metrics show positive deltas for ablated vs. baseline per the success criteria in `scope.md`.

## 14. Documentation & Reporting
- Store test artifacts & metric CSVs under `demo_tryon/tests/artifacts/`.
- Add a `TESTING.md` at repo root summarizing how to run tests and interpret outputs.

---
End of Testing Strategy.
