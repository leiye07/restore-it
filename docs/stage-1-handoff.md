# Stage 1 entry checklist

Milestone 0 implementation is complete. Scientific experiments are pending real data.

- [ ] Create the local virtual environment and install the package.
- [ ] Run tests and `image-lab doctor`; retain the environment report.
- [ ] Download official DIV2K HR archives and retain source/permission notes.
- [ ] Register train and validation separately; confirm 800 and 100 unique images.
- [ ] Run `image-lab audit --require-ready` successfully.
- [ ] Review near-duplicates and reserve independent real images as test-only groups.
- [ ] Freeze manifest hashes and the experiment policy for the first baseline.

Stage 1 work begins after this boundary: implement image preprocessing, deterministic
paired degradation, basic resize/restoration baselines, reference metrics and
comparison reports. Introduce PyTorch only when implementing a model that needs it.
Do not add a generative model, face replacement or outpainting to the foundation.
The exact remaining milestone sequence should follow the original roadmap when available.

## Responsibility split

Lei chooses the fidelity policy, reviews examples and explains tradeoffs. Codex
implements the pipeline and reproducibility checks, reports failures and produces
comparison artifacts. Training results and human review decisions must remain
traceable to the frozen data and run configuration.
