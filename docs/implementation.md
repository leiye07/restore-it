Below is a **Codex implementation reference** designed to be saved as `docs/implementation.md` in the repository.

It covers Milestone 0 through Milestone 5, with implementation boundaries, datasets, architecture, acceptance criteria, and explicit instructions to prevent Codex from implementing the entire project prematurely.

# Faithful Image Super-Resolution — Implementation Roadmap

**Version:** 1.0\
**Status:** Approved architecture; implementation pending\
**Target:** 4× single-image super-resolution\
**Development approach:** Incremental, experiment-driven ML engineering\
**Primary language:** Python\
**ML framework:** PyTorch\
**Execution environment:** Local machine with optional NVIDIA GPU

---

## 1. Project Objective

Build a reproducible ML research system that compares four generations of image super-resolution:

1. Bicubic — mathematical interpolation.
2. EDSR — supervised CNN reconstruction.
3. Real-ESRGAN — perceptual and adversarial reconstruction.
4. Diffusion SR — generative-prior reconstruction.

The goal is to understand how modern algorithms recover or synthesize missing pixel information when enlarging a low-resolution image.

The final system must support comparative evaluation of reconstruction quality, perceptual quality, visual fidelity, inference cost, and hallucination risk.

### 1.1 Primary use case

A small, low-resolution image must be enlarged for:

- Large displays.
- High-resolution presentation.
- Photo printing.
- General image enhancement.

Input example: 512×512 RGB image.

Output example: 2048×2048 RGB image.

### 1.2 Non-goals

Do not implement:

- Outpainting or canvas expansion.
- Text-to-image generation.
- Conversational image editing.
- Video super-resolution.
- Face replacement or identity modification.
- Production SaaS infrastructure.
- Online model serving in the initial milestones.
- Training a foundation diffusion model from scratch.

### 1.3 Image fidelity requirements

The result must remain recognizably the same image to human observers.

Preserve:

- Subject identity.
- Image composition and field of view.
- Object count and object positions.
- Geometric structure.
- Facial features.
- Distinctive clothing, patterns, and ornaments.
- Text and symbols.
- Overall color characteristics.

Models may infer missing fine texture, but should not invent or replace recognizable content.

A sharper image is not necessarily a better reconstruction.

**Priority: source fidelity first, perceptual sharpness second.**

---

## 2. Scientific Questions

Each stage must answer a distinct research question.

| Stage        | Research question                                                                   |
| ------------ | ----------------------------------------------------------------------------------- |
| Bicubic      | How much information can local interpolation reconstruct?                           |
| EDSR         | What improvement comes from learning LR-to-HR reconstruction?                       |
| Real-ESRGAN  | How do perceptual and adversarial objectives affect detail and source fidelity?     |
| Diffusion SR | How much can a generative prior improve detail without introducing visible changes? |

Additional cross-stage questions:

- How does reconstruction accuracy relate to visual sharpness?
- Why can a perceptually better image have worse PSNR?
- What happens when test degradation differs from training degradation?
- Which model performs best on illustrations versus photographs?
- How stable are generative outputs across random seeds?
- When should a model favor conservative reconstruction over synthesized details?

---

## 3. Dataset Strategy

### 3.1 Primary sources

| Dataset               | Role                                                                      | Source                                                                                                                                                         |
| --------------------- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DIV2K                 | Primary supervised training and controlled evaluation                     | [https://data.vision.ee.ethz.ch/cvl/DIV2K/](https://data.vision.ee.ethz.ch/cvl/DIV2K/)                                                                         |
| Flickr2K              | Optional training expansion for GAN experiments                           | [https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md](https://github.com/XPixelGroup/BasicSR/blob/master/docs/DatasetPreparation.md) |
| RealSR                | External evaluation on real LR/HR pairs                                   | [https://github.com/csjcai/RealSR](https://github.com/csjcai/RealSR)                                                                                           |
| Custom domain holdout | Evaluation of illustrations, faces, clothing, text, and geometric details | User-curated images with documented provenance                                                                                                                 |

### 3.2 Dataset partitioning

DIV2K:

- Training: IDs 0001–0800.
- Validation: IDs 0801–0850.
- Internal test: IDs 0851–0900.

The validation and internal-test subsets come from the publicly available DIV2K validation partition.

Do not use test samples for training, checkpoint selection, hyperparameter selection, or prompt tuning.

Flickr2K, if introduced, is training-only.

RealSR remains an external benchmark.

The custom illustration holdout remains excluded from training unless a separate domain-adaptation experiment is explicitly approved.

### 3.3 Degradation tracks

**Track A: Controlled bicubic x4**

Use reference bicubic degradation compatible with the benchmark protocol.

Store fixed LR/HR pairs.

The exact interpolation implementation and library version must be recorded.

**Track B: Realistic degradation x4**

Include configurable:

- Gaussian and other blur kernels.
- Noise.
- Resizing artifacts.
- JPEG compression.
- Degradation seed.

Use deterministic degradation manifests for evaluation.

More complex degradation pipelines may be introduced during Stage 3 but must not silently modify the fixed benchmarks.

### 3.4 Dataset provenance

Every sample record must contain:

- Sample ID.
- Source dataset.
- Source image identifier.
- Source URL or dataset reference.
- License/usage reference.
- HR artifact URI and SHA256.
- LR artifact URI and SHA256.
- Original and effective dimensions.
- Color space.
- Split.
- Upscaling factor.
- Degradation configuration and version.
- Random seed.
- Preprocessing version.

Do not commit downloaded image archives into Git.

Record dataset licenses before any commercial use or redistribution.

---

## 4. System Architecture

```
Data Sources
    |
    v
Dataset Ingestion
    |
    v
Integrity / Provenance Validation
    |
    v
Dataset Registry + Immutable Manifests
    |
    v
Degradation Pipeline
    |
    +-----------------------------+
    |                             |
    v                             v
Controlled LR/HR             Realistic LR/HR
Benchmark                    Benchmark
    |                             |
    +---------------+-------------+
                    |
                    v
             Model Adapters
                    |
       +------------+------------+
       |            |            |
    Bicubic       EDSR       Real-ESRGAN
                                  |
                               Diffusion
                    |
                    v
             Evaluation Engine
                    |
          +---------+---------+
          |         |         |
        Metrics   Images   Human Review
          |         |         |
          +---------+---------+
                    |
                    v
          Experiment Registry
                    |
                    v
             Research Report
```

All four stages must use the same evaluation interfaces.

Model-specific preprocessing must be explicitly implemented inside model adapters and must not alter the canonical benchmark inputs.

---

## 5. Technology Decisions

| Concern                        | Initial choice                                                     |
| ------------------------------ | ------------------------------------------------------------------ |
| Language                       | Python                                                             |
| Deep learning                  | PyTorch                                                            |
| Image processing               | Pillow, OpenCV                                                     |
| Configuration                  | YAML + typed configuration validation                              |
| Numeric operations             | NumPy                                                              |
| Dataset manifests              | Parquet                                                            |
| Dataset patch loading          | PyTorch Dataset / DataLoader                                       |
| Optional patch cache           | LMDB                                                               |
| Experiment tracking            | MLflow                                                             |
| Metrics                        | torchmetrics / piq / official LPIPS implementations as appropriate |
| Local metadata                 | Filesystem + Parquet                                               |
| Human review records           | SQLite                                                             |
| Testing                        | pytest                                                             |
| Code quality                   | Ruff                                                               |
| CLI                            | Typer or argparse                                                  |
| Dependency management          | pyproject.toml with pinned resolved environment                    |
| Version control                | Git                                                                |
| Optional large-data versioning | DVC                                                                |

Prefer mature libraries and official pretrained model implementations.

Avoid custom infrastructure where reliable existing implementations are sufficient.

Do not introduce cloud services, distributed training, Kubernetes, online feature stores, or microservices without a demonstrated requirement.

---

## 6. Repository Structure

```
faithful-super-resolution/
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── datasets/
│   ├── models/
│   ├── training/
│   └── experiments/
├── docs/
│   ├── IMPLEMENTATION_ROADMAP.md
│   ├── ARCHITECTURE.md
│   ├── DATA_CONTRACT.md
│   ├── EVALUATION_PROTOCOL.md
│   ├── EXPERIMENT_LOG.md
│   └── DECISIONS/
├── src/
│   └── faithful_sr/
│       ├── cli.py
│       ├── config.py
│       ├── contracts.py
│       ├── data/
│       │   ├── ingest.py
│       │   ├── validate.py
│       │   ├── manifests.py
│       │   ├── degradation.py
│       │   ├── datasets.py
│       │   └── patches.py
│       ├── models/
│       │   ├── base.py
│       │   ├── bicubic.py
│       │   ├── edsr.py
│       │   ├── realesrgan.py
│       │   └── diffusion.py
│       ├── training/
│       │   ├── trainer.py
│       │   ├── losses.py
│       │   └── checkpoints.py
│       ├── inference/
│       │   ├── pipeline.py
│       │   └── tiling.py
│       ├── evaluation/
│       │   ├── metrics.py
│       │   ├── evaluator.py
│       │   ├── fidelity.py
│       │   └── reporting.py
│       └── storage/
│           ├── artifacts.py
│           ├── experiments.py
│           └── features.py
├── scripts/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── data/
│   ├── raw/
│   ├── manifests/
│   ├── derived/
│   ├── patches/
│   └── features/
├── checkpoints/
├── experiments/
└── reports/
```

Use a `src/` layout with installable package imports.

No production implementation is required for future stages before their respective milestones.

Empty directories may be represented by placeholders when useful.

---

## 7. Storage and Feature Management

### 7.1 Raw data

Store original HR images and official LR/HR pairs unchanged.

Maintain hashes and source attribution.

Raw files must never be overwritten by preprocessing jobs.

### 7.2 Derived data

Store:

- Fixed benchmark LR images.
- Aligned HR target images when cropping is needed.
- Degradation manifests.
- Optional cached training patches.

Derived data must be reproducible from raw data and its configuration.

### 7.3 Feature storage

Do not introduce a general-purpose online feature store.

Intermediate training activations do not need persistence.

Optionally cache:

- Frozen reference perceptual embeddings.
- Edge maps used by evaluation.
- Other expensive, deterministic evaluation features.

Every cached feature must be keyed by:

- Sample ID.
- Source image hash.
- Feature extractor version.
- Preprocessing version.
- Feature configuration.

### 7.4 Experiment storage

For each run, record:

- Run ID.
- Git commit.
- Configuration.
- Dataset manifest digest.
- Model implementation version.
- Pretrained checkpoint identity/hash.
- Random seed.
- Hardware environment.
- Metrics.
- Inference/training duration.
- Peak GPU memory.
- Output artifact locations.

### 7.5 Lifecycle

Permanent:

- Source images.
- Provenance records.
- Versioned manifests.
- Final checkpoints.
- Final reports.

Rebuildable:

- Derived LR images.
- Cached patches.
- Reference embeddings.

Transient:

- Intermediate network activations.
- Gradients.
- Temporary inference tensors.

---

# 8. Milestone 0 — Repository and Data Foundation

**Objective:** Establish reproducible infrastructure before implementing the first model.

## M0.1 Repository setup

Implement:

- Python package.
- Dependency configuration.
- Development/test commands.
- Linting.
- Structured logging.
- Typed configuration.
- Seed management.
- CLI entry point.

## M0.2 Data contracts

Define contracts for:

- Source image.
- Dataset sample.
- LR/HR pair.
- Degradation specification.
- Dataset manifest.
- Model input/output.
- Experiment run.
- Evaluation result.

Use explicit validation for dimensions, scale factors, color channels, and data types.

## M0.3 Dataset ingestion

Implement dataset-specific import/download adapters.

Requirements:

- Explicit source URLs or user-supplied archives.
- Download retries and integrity checks.
- Safe archive extraction.
- Clear offline mode.
- License/provenance metadata.
- Idempotent ingestion.
- No uncontrolled repeated downloads.
- Fail visibly on invalid or missing data.

Avoid hardcoding unverifiable download endpoints.

## M0.4 Dataset validation

Validate:

- Image decodability.
- Dimensions.
- RGB conversion behavior.
- Duplicate hashes.
- Train/validation/test separation.
- Expected image count.
- Source license metadata.
- HR/LR alignment.

Prevent leakage caused by duplicate or near-duplicate source images when detectable.

## M0.5 Degradation pipeline

Implement:

- Fixed bicubic x4.
- Configurable realistic degradation.
- Deterministic random seeds.
- Parameter logging.
- LR/HR pair generation.
- Correct handling of dimensions not divisible by four.

For fixed benchmarks, persist exact generated inputs.

## M0.6 Artifact storage

Implement:

- Local artifact URI abstraction.
- SHA256 checksums.
- Atomic file writes where practical.
- Manifest versioning.
- Output collision protection.

Do not add remote object storage in M0.

## M0.7 Evaluation foundation

Implement:

- PSNR.
- SSIM.
- LPIPS integration.
- Image dimension checks.
- Aligned image comparison.
- Metric protocol configuration.
- Basic comparison grid generation.
- CSV/Parquet metric export.

For metrics with pretrained weights, record exact weight provenance.

Evaluation must document RGB versus Y-channel scoring, pixel range, border cropping, and preprocessing.

## M0.8 Readiness checks

Provide a command that verifies:

- Python and dependency compatibility.
- CPU availability.
- Optional CUDA capability.
- Dataset paths.
- Manifest validity.
- Config validity.
- Writable artifact directories.
- Small synthetic image processing test.
- Metric calculation on known fixtures.

## Milestone 0 acceptance

- Package installs successfully.
- Tests pass on CPU.
- A tiny synthetic dataset can be ingested and processed.
- One real dataset sample can be imported if source files are available.
- LR/HR alignment is correct.
- Fixed degradation is deterministic.
- Dataset split overlap is rejected.
- Every output is traceable to its source.
- Evaluation functions pass fixture tests.
- No model training code is required yet.

**Stop after M0 and report results for review.**

---

# 9. Milestone 1 — Bicubic Baseline

**Objective:** Establish a reproducible non-learned reconstruction baseline.

## Implementation

Implement a shared model adapter contract:

```
class SuperResolutionModel(Protocol):
    def upscale(
        self,
        image: ImageInput,
        scale: int,
    ) -> ImageOutput:
        ...
```

The final types must be defined in the project's data contracts.

Implement:

- Bicubic x4.
- Bilinear x4.
- Lanczos x4.
- Optional unsharp-mask ablation.

## Experiments

Run all methods on fixed controlled and realistic benchmark pairs.

Record:

- PSNR.
- SSIM.
- LPIPS.
- Runtime.
- Representative crop comparisons.

## Acceptance

- Exact output dimensions.
- Deterministic outputs.
- Correct color handling.
- Reproducible metrics.
- Baseline report generated.

**Stop after M1 and report results.**

---

# 10. Milestone 2 — EDSR

**Objective:** Implement and train a supervised CNN super-resolution model.

## M2.1 Architecture

Implement EDSR-style:

- Feature extraction.
- Residual blocks.
- Residual scaling where configured.
- Upsampling by PixelShuffle.
- RGB reconstruction.

Start with a baseline-sized model.

Do not immediately implement the largest published architecture.

## M2.2 Training dataset

Use DIV2K:

- 800 HR training images.
- Bicubic x4 degradation.
- 128×128 HR training patches.
- 32×32 LR patches.

Training augmentation:

- Horizontal flips.
- Vertical flips.
- 90-degree rotations.

Validation and test remain fixed.

## M2.3 Initial training configuration

- Adam optimizer.
- Learning rate: 1e-4.
- Batch size: initially 8.
- Training budget: initially 50,000 optimizer steps.
- Validation every 2,000 steps.
- Checkpoints every 5,000 steps.
- Seed: 42.

Allow memory-aware batch-size adjustment.

## M2.4 Loss experiments

Compare:

1. L1 loss.
2. MSE loss.
3. L1 plus edge consistency.

## M2.5 Training requirements

Implement:

- Checkpoint save/resume.
- Deterministic validation.
- Learning-rate scheduling.
- Gradient and loss diagnostics.
- NaN/Inf detection.
- MLflow tracking.
- Best-checkpoint selection using validation metrics.

## M2.6 Evaluation

Compare EDSR against Bicubic on identical inputs.

Evaluate:

- Controlled bicubic benchmark.
- Realistic degradation benchmark.
- External RealSR benchmark.
- Illustration holdout.

## Acceptance

- Model forward/backward tests pass.
- Training loss decreases on a small controlled fixture.
- Checkpoint restore reproduces inference.
- Validation/test leakage is absent.
- Comparison report documents improvements and failures.

If EDSR fails to improve the controlled benchmark, investigate before proceeding.

**Stop after M2 and report results.**

---

# 11. Milestone 3 — Real-ESRGAN

**Objective:** Evaluate perceptual GAN super-resolution.

Official implementation:

[https://github.com/xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)

## M3.1 Pretrained inference

Integrate a compatible official checkpoint.

Record:

- Checkpoint URL.
- File hash.
- License.
- Model architecture.
- Code revision.
- Required dependencies.

Use a dedicated adapter, not direct model-specific calls throughout the application.

## M3.2 Evaluation

Evaluate the fixed benchmark inputs.

Compare:

- Bicubic.
- EDSR.
- Real-ESRGAN.

Measure both perceptual sharpness and fidelity.

## M3.3 Controlled output blending

Optional experiment:

Blend GAN output with Bicubic reconstruction using specified weights.

Evaluate whether blending reduces hallucination or merely reintroduces blur.

## M3.4 Optional fine-tuning

Proceed only if pretrained results justify domain adaptation.

Training data:

- DIV2K training set.
- Optional Flickr2K expansion.

Fine-tuning objective:

- Reconstruction loss.
- Perceptual loss.
- Adversarial loss, if justified.

Record all loss coefficients.

Prefer conservative reconstruction when fidelity and perceptual quality conflict.

## Acceptance

- Pretrained checkpoint provenance recorded.
- Model integrates through shared interface.
- Outputs have correct scale and alignment.
- Evaluation detects visible content changes.
- Source-fidelity analysis is included.
- Fine-tuning, if performed, is reproducible.

**Stop after M3 and report results.**

---

# 12. Milestone 4 — Diffusion Super-Resolution

**Objective:** Evaluate reconstruction using generative image priors.

Candidate models:

- StableSR: [https://github.com/IceClear/StableSR](https://github.com/IceClear/StableSR)
- SUPIR: [https://github.com/Fanghua-Yu/SUPIR](https://github.com/Fanghua-Yu/SUPIR)

Default candidate: StableSR, subject to license, checkpoint availability, and runtime compatibility review.

## M4.1 Compatibility investigation

Before implementing the adapter:

- Verify selected checkpoint.
- Verify weight license.
- Verify model code revision.
- Verify supported CUDA/PyTorch versions.
- Verify inference on target GPU.
- Determine minimum working VRAM.
- Verify image-size and scale constraints.

Use the smallest practical validation run first.

## M4.2 Model adapter

Implement a common inference interface.

Support:

- Explicit random seed.
- Configurable inference parameters.
- Output dimension validation.
- Source preservation configuration where supported.
- Optional tiling if supported by the model.

Do not assume all diffusion models support the same schedulers, prompts, or guidance mechanisms.

## M4.3 Seed stability

Run repeated inference with different seeds.

Measure:

- LPIPS between generations.
- Structural consistency.
- Content changes.
- Human fidelity judgments.

## M4.4 Fidelity evaluation

Evaluate:

- Object preservation.
- Distinctive patterns.
- Facial identity consistency.
- Geometry.
- Text and symbols.
- Low-resolution re-degradation consistency.

## M4.5 Optional adapter fine-tuning

Only attempt if pretrained inference is successful and a specific fidelity deficiency has been demonstrated.

Do not train a foundation diffusion model from scratch.

## Acceptance

- Compatible pretrained pipeline runs successfully.
- Model/config/checkpoint identity recorded.
- Repeatable seed-controlled experiment.
- Fidelity comparison against all earlier stages.
- Failure cases documented.
- Runtime and memory requirements documented.

**Stop after M4 and report results.**

---

# 13. Milestone 5 — Comparative Evaluation and Research Report

This is a reporting milestone, not a fifth image-generation algorithm.

## Required evaluation

All four model families must be tested on the same fixed datasets.

| Evaluation                       | Required              |
| -------------------------------- | --------------------- |
| PSNR                             | Yes                   |
| SSIM                             | Yes                   |
| LPIPS                            | Yes                   |
| DISTS                            | Optional, recommended |
| LR consistency                   | Yes                   |
| Inference latency                | Yes                   |
| Peak VRAM                        | Yes where applicable  |
| Human fidelity                   | Yes                   |
| Human visual quality             | Yes                   |
| Random seed stability            | Diffusion             |
| Illustration-specific evaluation | Yes                   |

## Model selection rule

1. Reject outputs with critical visible source alterations.
2. Compare accepted outputs for perceptual quality.
3. Compare runtime and memory cost.
4. Select recommended methods by input category rather than requiring one universal winner.

## Final report sections

1. Research objectives.
2. Dataset provenance.
3. Degradation modeling.
4. Algorithm descriptions.
5. Training configurations.
6. Quantitative results.
7. Visual comparisons.
8. Fidelity and hallucination findings.
9. Ablation studies.
10. Runtime and hardware requirements.
11. Limitations and threats to validity.
12. Final model recommendations.
13. Reproduction instructions.

Include the original Bicubic/EDSR example as an illustrative motivating case, but do not treat its previous metric values as newly measured benchmark results.

---

# 14. Cross-Cutting Engineering Requirements

## Reproducibility

- Pin dependencies.
- Record Git revisions.
- Record dataset manifests and hashes.
- Record random seeds.
- Record checkpoint hashes.
- Preserve evaluation settings.
- Make runs restartable.
- Distinguish measured values from assumptions.

## Testing

Required test classes:

- Unit tests.
- Data-contract tests.
- Degradation determinism tests.
- Image alignment tests.
- Model shape tests.
- Metric regression tests.
- Checkpoint round-trip tests.
- Small integration smoke tests.

GPU tests must be optional when CUDA is unavailable.

Do not require complete dataset downloads for ordinary unit tests.

## Error handling

Failures should identify:

- Dataset sample.
- Stage.
- Operation.
- Configuration.
- Cause.
- Recoverability.

Do not silently skip failed samples without reporting them.

## Performance

- Stream datasets rather than loading all images into RAM.
- Use DataLoader workers when beneficial.
- Profile bottlenecks before optimizing.
- Add inference tiling when required.
- Prevent GPU memory leaks.
- Avoid retaining unnecessary intermediate feature tensors.

## Security and provenance

- Validate archive paths before extraction.
- Validate external files before decoding.
- Do not load untrusted pickle-based checkpoints without considering code-execution risks.
- Prefer safer weight formats where available.
- Record licenses and redistribution restrictions.
- Do not upload user images to external services without explicit approval.

---
