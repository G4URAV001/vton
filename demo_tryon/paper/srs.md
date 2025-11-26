# Software Requirements Specification (SRS)

Version: 1.0  
Date: 2025-11-09

## 1. Introduction
- Purpose: Define the functional and nonfunctional requirements for a modular hybrid virtual try-on (VTON) system built on Vtonth auto-masking (SCHP + DensePose), geometry-aware warping (PF-AFN style), semantics-guided composition (ACGPN generator), and diffusion-based refinement (StableVITON-like).
- Scope: Ingest a person image and a target garment, produce a photorealistic try-on image preserving identity and garment details. Support batch and API modes, reproducible evaluation, and component interchangeability.
- Definitions/Abbreviations: VTON, SCHP (parsing), DensePose, TPS (thin-plate spline), ACGPN, PF-AFN, SDE/Diffusion.
- References: See `demo_tryon/paper/introduction.md`, `system_flow.md`, `testing.md`, `future_scope.md`.

## 2. Overall Description
- Product Perspective: A modular pipeline with discrete stages and clean interfaces, deployable as CLI and REST service.
- Product Functions:
  - Auto-mask generation for person images
  - Garment parsing/segmentation
  - Garment warping to target body geometry
  - Coarse composition and diffusion refinement
  - Batch processing and reproducible evaluation
  - Optional fine-tuning of modules
- User Classes:
  - Researcher/Engineer: experiments, ablations, fine-tuning
  - Operator: runs batch jobs and monitors quality
  - API Client: consumes REST service for single-image try-on
- Operating Environment: Linux, Python 3.9–3.10, NVIDIA GPU (Ampere+ recommended), CUDA-compatible PyTorch.
- Design Constraints: GPU memory, external model licenses, privacy constraints for user images, local detectron2/densepose builds.
- Assumptions/Dependencies: Availability of pre-trained weights, datasets (e.g., VITON-HD/DressCode), stable internet for initial downloads or local mirrors.

## 3. System Features (Functional Requirements)
Each requirement includes an ID, description, and acceptance criteria.

- FR-01 Ingest Person Image
  - System accepts RGB person images (PNG/JPEG), ≥ 512 px on the smallest side.
  - Acceptance: Valid files load; invalid formats return clear error.

- FR-02 Ingest Garment Image
  - System accepts RGB garment product images (transparent PNG or cropped JPEG).
  - Acceptance: Missing alpha handled via auto mask or default full-garment region.

- FR-03 Auto Mask Generation
  - Generate body/garment/hair/background masks using SCHP + DensePose.
  - Acceptance: Saves binary/soft masks to disk; APIs return in-memory tensors.

- FR-04 Garment Parsing
  - Segment garment into semantic parts (e.g., sleeve, collar) when a parser is available.
  - Acceptance: Produces class-index or color map aligned to input resolution.

- FR-05 Geometry Warping
  - Warp garment to person geometry using TPS- or flow-based warper.
  - Acceptance: Outputs warped garment aligned to DensePose/body landmarks.

- FR-06 Coarse Composition
  - Compose warped garment onto person preserving skin/hair regions.
  - Acceptance: No major bleeding into background on standard test images.

- FR-07 Diffusion Refinement
  - Refine coarse output to enhance realism and textures.
  - Acceptance: Output at target resolution with reduced artifacts vs. input.

- FR-08 Batch Processing CLI
  - Provide CLI to process a directory with configurable flags (e.g., `--dataset`, `--batch_size`, `--mixed_precision`).
  - Acceptance: Processes N images without crash; logs progress and summary.

- FR-09 Deterministic Mode
  - Seeds and fixed configs produce repeatable results within tolerance.
  - Acceptance: LPIPS/SSIM variance across runs ≤ defined threshold on a fixed seed.

- FR-10 Evaluation Reports
  - Compute alignment, identity, and texture metrics; dump CSV + visual grids.
  - Acceptance: Metrics files generated and validated for schema.

- FR-11 REST API (Optional)
  - Stateless POST endpoint accepts person + garment; returns image URL/bytes.
  - Acceptance: P95 latency within configured SLO on recommended hardware.

- FR-12 Caching of Intermediates
  - Cache masks, parses, and warps keyed by content hash.
  - Acceptance: Cache hits reduce end-to-end time by ≥30% on repeats.

- FR-13 Error Handling & Retries
  - Robust I/O handling, model warm-up, and retries for transient failures.
  - Acceptance: Clear error codes/messages; no silent data loss.

- FR-14 Configuration Management
  - All parameters configurable via CLI flags and YAML/JSON config.
  - Acceptance: Overrides logged; effective config emitted with run artifacts.

- FR-15 Observability
  - Structured logging, counters for throughput/latency/errors, optional tracing.
  - Acceptance: Metrics visible in logs and exported to files.

- FR-16 Security/Privacy Controls
  - Option to disable network calls; configurable temp storage lifetime.
  - Acceptance: Artifacts auto-cleaned per retention policy; no uploads by default.

- FR-17 Multi-GPU Compatibility (Inference)
  - Ability to run multiple worker processes on a multi-GPU host.
  - Acceptance: Workers pin to devices and do not oversubscribe memory.

- FR-18 Graceful Degradation
  - If parser/warper confidence is low, fallback to simpler compose + refine.
  - Acceptance: System returns best-effort output rather than failing hard.

- FR-19 Versioning & Reproducibility
  - Record model hashes, git commit, and environment snapshot with outputs.
  - Acceptance: Artifacts include a run.json with versions and seeds.

- FR-20 Extensibility
  - Pluggable registry to swap modules (e.g., different warpers/refiners).
  - Acceptance: Adding a new module requires minimal scaffolding.

## 4. External Interface Requirements
- User Interface: CLI with clear help; optional web UI (gradio) for demos.
- API Interface: REST/JSON with multipart form for images; returns image bytes/URL and metadata.
- Hardware Interface: NVIDIA CUDA GPU; detects device count and memory.
- Software Interfaces: PyTorch, diffusers, detectron2/densepose, optional xFormers; local filesystem and optional object storage.

## 5. Nonfunctional Requirements
- Performance
  - P95 latency targets (1024×768, recommended GPU): preview < 3s; high-quality < 8s.
  - Throughput: ≥ 20 images/min on batch mode with caching (recommended GPU).
- Reliability & Availability
  - Batch jobs resume from last completed item; API provides health checks.
- Security & Privacy
  - Process images locally; configurable data retention; no third-party uploads by default.
- Usability
  - Sensible defaults; verbose errors; example configs and sample data.
- Maintainability
  - Modular code; unit tests per component; CI lint/type checks.
- Portability
  - Linux-first; containers/Dockerfile for reproducible deployments.
- Compatibility
  - Support for Python 3.9–3.10 and common CUDA/PyTorch combos.

## 6. Data Requirements
- Input image formats: PNG, JPEG; RGB, sRGB color space assumed.
- Intermediate artifacts: masks (binary/soft), parses (class maps), warps (RGBA), logs/metrics.
- Output: PNG/JPEG, with optional alpha for analysis.
- Metadata: run.json capturing config, seeds, versions, timings.

## 7. Error Handling & Logging
- Standardized error codes with messages and remediation hints.
- Retries for transient I/O; circuit-breaker for repeated model init failures.
- Structured logging (JSON lines) for easy parsing; log rotation for long runs.

## 8. Installation & Deployment
- Local: Python venv + `requirements.txt` install; optional editable installs for detectron2/densepose included in repo.
- Container: Base on CUDA-enabled PyTorch image; copy repo; install dependencies; expose CLI/API.
- Caching: Pre-download model weights; warm up models on service start.

## 9. Acceptance Criteria (Summary)
- Functional: FR-01..FR-20 satisfied with passing unit/integration tests per `demo_tryon/paper/testing.md`.
- Performance: Meets latency/throughput targets on recommended hardware.
- Reliability: Batch resume and API health checks verified.
- Security/Privacy: Data retention policy enforced; no unintended external calls.

## 10. Appendices
- A. Example CLI usage: see repository `README.md` and `inference.py --help`.
- B. Datasets: VITON-HD, DressCode (user to obtain per their licenses).
- C. Licenses: Respect third-party model and dataset licenses; see `LICENSE` and upstream sources.
