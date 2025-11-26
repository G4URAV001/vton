# Hardware Requirements (1 page)

This describes practical hardware profiles to develop, run inference, and optionally fine-tune the hybrid Vtonpeline on Linux. Choose the tier that matches your target resolution, throughput, and budget.

## Target Operating Environment
- OS: Linux x86_64
- Python: 3.9–3.10 (project includes Detectron2/DensePose compiled for py39)
- GPU: NVIDIA Ampere+ recommended for BF16/TF32 acceleration (e.g., RTX 30/40 series, A-series)
- CUDA/cuDNN: Version compatible with the installed PyTorch build (follow requirements.txt); keep NVIDIA driver up to date
- Storage: NVMe SSD strongly recommended for datasets, caches, and checkpoints

## Workload Profiles
- Development/Notebooks: Single-image experiments, stepping through modules
- Batch Inference: Process folders (e.g., VITON-HD, DressCode)
- Real-time Inference API: Low-latency single requests with queueing
- Optional Fine-tuning: Updating specific components on curated data

## Recommended Tiers

- Minimal (CPU-only, for docs/tests only)
  - CPU: 4 cores
  - RAM: 16 GB
  - GPU: None
  - Storage: 30 GB free (code + minimal models + small samples)
  - Notes: For reading docs, running unit tests that skip GPU, and preprocessing demos; not suitable for full inference.

- Baseline GPU (entry-level interactive inference @ 768–1024px)
  - CPU: 8 cores
  - RAM: 32 GB
  - GPU: 8–12 GB VRAM (e.g., RTX 3060 12GB)
  - Storage: 60–120 GB free (models, caches, a subset of datasets, outputs)
  - Notes: Enable mixed precision (bf16) and TF32. Use batch_size=1–2. Expect 6–12s per image at 1024×768 depending on flags.

- Recommended GPU (faster, higher fidelity, stable @ 1024×768+)
  - CPU: 12–16 cores
  - RAM: 32–64 GB
  - GPU: 16–24 GB VRAM (e.g., RTX 4090 24GB, A5000 24GB)
  - Storage: 120–300 GB free (full datasets + checkpoints + outputs)
  - Notes: batch_size=2–4 feasible; diffusion steps can be increased; DensePose/SCHP preprocess runs in parallel.

- High-end / Multi-user API (throughput-oriented)
  - CPU: 24+ cores
  - RAM: 64–128 GB
  - GPU: 24–48 GB VRAM (single) or multiple 12–24 GB GPUs (no model parallelism needed for inference)
  - Storage: 1 TB NVMe pool for datasets, artifacts, caching
  - Notes: Run as a microservice with a work queue; pin GPU affinity; pre-warm models; keep intermediate caches on NVMe.

## Networking
- Model/downloads: Reliable connection for first-time weight pulls (tens of GB across all components over time). Allow retries and caching.
- Optional: Private artifact mirror or offline cache to eliminate repeated external downloads in production.

## Practical Tips
- Enable TF32 on Ampere+ for matrix multiplies; use `--mixed_precision bf16` when supported to reduce memory and latency.
- Use xFormers/Flash-Attention if compatible to reduce memory footprint during diffusion steps.
- Keep driver/CUDA coherent with PyTorch; mismatches are a common source of runtime errors.
- Store intermediate artifacts (masks/warps/parses) on NVMe to avoid recomputation; clean periodically to reclaim space.
