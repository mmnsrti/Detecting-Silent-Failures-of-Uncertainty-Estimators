# Independent LLM uncertainty study

**Planning only · 18 December 2026 · one paper · title open**

The Pattern Recognition coursework remains active and paused. All pre-existing files stay in place. The owner prioritizes this independent research track. Do not train on course outputs or use them to motivate or validate the paper. Later, explicitly approved new features may feed a separate course analysis.

**Working question.** Can a probe trained to distinguish similarly confident correct and incorrect predictions for different orderings of the same question detect errors in a new subject, including cases that several confidence signals all accept?

Start with [evidence and novelty boundaries](Evidence.md), [method and evaluation](Protocol.md), and [agent handoff](AGENTS.md). The [ten-paper matrix](literature/Literature_Review_Matrix.md) and [working BibTeX](literature/references.bib) support the review. Recent additions are linked separately in Evidence.md.

## Decision history

- The original silent-failure topic is a candidate application. Neither repository name nor an earlier proposal fixes the paper title.
- Threshold transfer, overlap of missed errors, and calibration drift remain useful diagnostics. The old thresholds and historical study endpoints are retired for this track.
- A previous alternative predicted the value of buying extra evidence at fixed review and inference budgets. Its 400-question pilot and agent prompts are superseded. Do not combine those instructions with this plan.
- The current candidate changes how training examples are paired. Joint acceptance defines an evaluation subset. Generalization across subjects is the test. No novelty, effect or journal acceptance is established.

## Progress and gates

| Stage | State | Required evidence |
|---|---|---|
| Literature and design | Provisional | Recheck closest matched-pair and ranking work before making novelty claims |
| Agent review | Next | Inspect repository and plan, flag conflicts and missing decisions, stop |
| Data feasibility | Pending owner start | Pilot return with valid independent pair counts, confounds and cost |
| Signal validation | Pending review | Improvement beyond logits and position controls in source-only validation |
| Method comparison | Pending | Matched vs unmatched pairing, fixed examples and training budget |
| Independent evaluation | Pending | Freeze policy and tests before target labels, report all outcomes |
| Manuscript | Pending | Select venue by fit and current JCR category, document reproducibility and limitations |
| Course continuation | Deferred | Separate approved export and split manifest for course algorithms |

No research runs, model downloads or training are recorded here. Future agents should log date, commit, config hash, split hash, run ID, evidence location, decision and next step after each approved stage. Never treat proposed numbers as measurements.

## Publication standard

Aim for a strong journal submission. Verify current JCR quartile for the relevant category, review recent accepted papers, licenses, AI disclosure, anonymity and fees. Check scope for Information Fusion, Knowledge-Based Systems and Expert Systems with Applications after results. No venue or quartile is preselected. Include negative results, compute and uncertainty. Write the abstract and title last.