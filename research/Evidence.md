# Evidence and novelty audit

The first ten papers appear in the [matrix](literature/Literature_Review_Matrix.md). This targeted review is incomplete. Links to preprints identify working versions. Recheck publication metadata, full methods and code before submission. The 24-entry BibTeX file covers the earlier review only.

## What could defeat our claim?

| Closest study | Relevant precedent | Required comparison or boundary |
|---|---|---|
| [DECK](https://arxiv.org/abs/2606.02289), §5.3 and appendix H | Consistency and token confidence jointly describe blind spots. Cross-fitting within conditions. | Freeze gates on source. Test error detection within joint acceptance on unseen domains. |
| [Shared error](https://arxiv.org/abs/2611.38906), §§4.4, 5.3 | Shared errors of two models judging claims, transfer detector vs margin | Compare against output margin within a fixed generator. |
| [Detectability Gap](https://arxiv.org/abs/2609.35860), appendix P.2 | Hard high-agreement errors and cross-corpus transfer | Separate gate signals from detection evidence. |
| [RISC](https://doi.org/10.18653/2026.emnlp-main.631), §§5–6 | Majority and verifier score, calibrated selective risk | Control for acceptance coverage. |
| [Supervised UQ ensembles](https://arxiv.org/abs/2608.24492), §4.3 | Learned heterogeneous fusion and transfer | Include learned score-only competition. |
| [HalluTracer](https://arxiv.org/abs/2608.16353), §3.4 | Depth-averaged probe logits | Compare layer aggregation with a single layer. |
| [Lyapunov probes](https://arxiv.org/abs/2603.06081), §§3, 5.2 | Multi-layer perturbation loss and transfer | Perturbation and OOD testing already have prior art. |
| [Generalizable probes](https://arxiv.org/abs/2611.39659), §3 | Balanced correctness and answer verification labels | Control sample balance and label design. |
| [ProbeDrift](https://doi.org/10.18653/2026.emnlp-main.2343), §5 | OOD robustness and hybrid back-off | Compare against output-only and hybrid detectors. |
| [Counterfactual probing](https://arxiv.org/abs/2508.01862), §3 | Claim perturbation and confidence sensitivity | Describe the intervention precisely as option permutation. |
| [Order sensitivity](https://arxiv.org/abs/2608.11947) | Cyclic permutations and votes | Reordering alone cannot establish novelty. |
| [Do hidden states know more?](https://arxiv.org/abs/2610.04512), §3 | Within-question correct vs wrong option directions and letter controls | Compare matched generated decisions with option contrast, letter bias and logits. |
| [Question-only probes](https://arxiv.org/abs/2509.10625) | Predicting difficulty before answering | Include question-only control. |

## Narrow hypothesis

Learning to rank confidence-matched, naturally selected correct and incorrect decisions under different valid orderings may remove question-level shortcuts. It might instead learn positional artifacts and fail on questions answered consistently incorrectly. The decisive test is incremental performance over a standard probe and an unmatched ranker on disjoint domains, especially stable errors.

Before a priority claim, search matched-pair probing, within-prompt reward ranking, hard-negative mining, position bias, contrastive truth directions and selective prediction. Record query, date, DOI, exact pair construction, loss, splits, use of labels, threshold fitting and closest result. Search cited and citing papers. A similar contribution should prompt a revised claim or a controlled replication. No assertion of first use is supported yet.
