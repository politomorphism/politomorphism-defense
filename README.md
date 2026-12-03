# Politomorphism — Defensive Political Anthropology Layer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23884579.svg)](https://doi.org/10.5281/zenodo.23884579)

Reproducible code and working papers on detecting political manipulation as a **defensive** practice — detection, measurement, and explanation, never generation. The code only classifies and explains existing text.

> **Where the research stands:** see [`STATUS.md`](STATUS.md) for a dated progress map — what is done, what is reported on author-built data, what is only proposed, and the next step.

## Research status — 3 December 2026

The programme is a set of **pre-registered tests of whether a zero-shot detector responds to rhetorical structure or only to an explicit lexical marker**, using the false dilemma as the first device. Nothing below is a validation of the Politomorphism Engine; the full map is in [`STATUS.md`](STATUS.md).

| Study | Status | Result |
|---|---|---|
| Leakage-controlled baseline vs transformer (PropXplain, article-disjoint) | Done, corrected in v2 | Transformer ahead at matched review budget; F1 difference at default thresholds not significant |
| False dilemma vs LOGIC (Jin et al. 2022) | Done, 7 Nov 2026 | F1 0.895 [0.855–0.929]; fallacy-discrimination only |
| **CoCoLoFa structural test, gpt-4o-mini** (pre-registered 11 Nov, commit `1bf76c6`) | Done, **INCONCLUSIVE** | Hard-cell balanced accuracy 0.664 [0.599–0.719] comment-weighted, 0.556 [0.464–0.652] with equal weight per writer; detection 94% with an explicit either/or marker, 55% without |
| **CoCoLoFa structural test, three Gemini-API models** (pre-registration v10 frozen 18 Nov; run 19–23 Nov; three runs each) | Done, **all three INCONCLUSIVE** | Writer-equal hard-cell balanced accuracy: gemini-3.1-flash-lite 0.724 [0.629–0.817], gemini-3.5-flash-lite 0.681 [0.589–0.776], gemma-4-31b-it 0.621 [0.520–0.721]. The gemma verdict is **unstable** (runs 2 and 3 would read NOT SUPPORTED). The marker gap is present only for gemma (0.317 [0.133–0.487]); undetermined for the other two. One writer produced 53 of the 110 comments in the hard cell |
| Independent human labels for the marker-free cell | Deferred | Not collected |
| Target-domain calibration; integrated engine | Pending / proposed | Not demonstrated |

**What this supports and what it does not.** None of the four models tested (three Gemini-API models and gpt-4o-mini) reached the pre-registered bar for responding to structure rather than to the marker. The claim that the programme has shown such a response stays withdrawn (see the correction round below). The result is not a finding that the models respond to the marker only: the intervals are wide, the sample is 440 comments from 49 writers, and the reference labels record the fallacy each writer was assigned, not an independent reader's judgement.

**Where to find the multi-model study.** The launcher, predictions, usage logs and frozen analysis report are on the branch [`multimodel-runs`](https://github.com/politomorphism/politomorphism-defense/tree/multimodel-runs) (commits `d143a54`, `37b2267`, `90752f5`, `dee8776`); the working paper (v2) and the frozen pre-registration are in its `docs/` folder. The frozen pre-registration (v10) is also in `prereg/` on this branch, with its `FREEZE_MANIFEST.txt`.

**Next step.** A second rhetorical device with a clear lexical cue is proposed to show that the method is not specific to the false dilemma; it is not pre-registered and nothing has been run.

## How to cite

> Șerban, G. F. (2026). *A Leakage-Controlled Evaluation of Contextual and Lexical Models for Propaganda Classification.* Zenodo. https://doi.org/10.5281/zenodo.23884579

ORCID: [0009-0000-2266-3356](https://orcid.org/0009-0000-2266-3356)

## Correction (Version 2, November 2026)

Reproduction audits found two problems in the first versions, now corrected:

1. **Data leakage in the official split.** The English PropXplain partitions together contain only ~250 news articles whose paragraphs are scattered across train/validation/test, so every test article also appears in training. The original evaluation was therefore not article-independent. The corrected analysis pools all rows, removes exact-text duplicates, and **re-splits by article** (no article spans two sets). On the article-disjoint test set the baseline's performance is essentially unchanged (propagandistic-class F1 0.525 vs. 0.506), so the leakage did not collapse the result — but because the test sets differ, this is robustness to the protocol change, not proof of no overestimation.
2. **An over-stated error-analysis claim is retracted.** Version 1 claimed the lexical model "systematically misses" structural rather than overt manipulation. A blinded audit, coded by a single AI model and not human-validated, did not support this (overt cues were present in most false negatives; structural forms were not enriched; the "9/11" example contains overt loaded vocabulary). The claim is withdrawn and not replaced with a new one.

The corrected paper is `Politomorphism_Defensive_Detection_WorkingPaper_v2_corrected.*`, which **supersedes** Version 1 (kept for history). Version 2 also adds bootstrap confidence intervals, a matched-precision analysis, a comparison across lexical baselines, and explicit construct-validity and ethical-scoping caveats.

## Correction round after the CoCoLoFa test (16 November 2026)

The pre-registered CoCoLoFa test of the false-dilemma detector (working paper of 12 November 2026) was **INCONCLUSIVE**: detection 94% with an explicit either/or marker, 55% without. The claim that the programme has shown a model responding to rhetorical structure rather than to vocabulary is therefore **withdrawn** in its strong form. Working Paper III (English and Romanian) and the overview article are reissued as Version 2 with a correction note; the originals are kept for history. All other corrections, including three reporting clarifications to Working Paper II v2 and one to the abstract of Working Paper I v2, are in [`Erratum_CoCoLoFa_Correction_Round_EN_RO.pdf`](Erratum_CoCoLoFa_Correction_Round_EN_RO.pdf); the sentence-by-sentence list is `Corecturi_lucrari_dupa_CoCoLoFa.docx`. No reported score changed.

## Results (article-disjoint, corrected)

Held-out test set (862 paragraphs; 264 propagandistic). Propagandistic class, 95% article-clustered bootstrap intervals (2,000 resamples):

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Trivial (always non-propagandistic) | — | 0.000 | 0.000 |
| TF-IDF unigram + LR | 0.469 | 0.602 | 0.527 |
| TF-IDF char 3–5-gram + LR | 0.506 | 0.614 | 0.555 |
| **TF-IDF uni+bigram + LR (reported)** | **0.464** [.40–.54] | **0.606** [.54–.68] | **0.525** [.47–.58] |

Average precision 0.527; accuracy 0.665 (not the headline — a trivial always-negative classifier scores ~0.69 while detecting nothing). At a validation precision target of 0.50 the threshold applied to test gives precision 0.56 / recall 0.34, showing the baseline cannot hold high precision and useful recall at once.

A classification score is **not** a validated measure of "manipulation density," and a detector trained on corpus labels must not be treated as an arbiter of legitimate political opinion. These are limits on what the Politomorphism Engine can claim on this basis; the framework is not validated by this classifier.

### Transformer vs baseline (Working Paper II, v2)

On the same article-disjoint split, a fine-tuned DistilBERT was compared with the baseline, with per-paragraph scores saved. At default thresholds the transformer is more precise (0.578 vs 0.464) and flags fewer paragraphs (249 vs 345), with lower recall (0.545 vs 0.606); the **F1 difference at default thresholds is not significant** (bootstrap mean ΔF1 +0.033, 95% CI [−0.03, +0.09]). The ranking and equal-cost comparisons favour the transformer: the article-bootstrap mean differences are ΔAP +0.074 [+0.00, +0.14] and matched-budget Δrecall +0.068 [+0.01, +0.12], with observed matched-budget recalls 0.670 vs 0.606. At the default operating points, paired correctness also favours the transformer (McNemar 148 vs 84, p < 0.001). This **reverses** Working Paper I/II v1's "context buys precision, not recall": at equal cost, context buys recall too. Paired transitions show the two models miss *different* cases, not the same ones.

**Multi-seed robustness:** the transformer was retrained across 5 random seeds (fixed split). AP = 0.605 ± 0.005; in **5/5 seeds** it beats the baseline on average precision, on recall at matched review budget (0.683 ± 0.009 vs 0.606), and on paired correctness (McNemar p ≤ 0.0001 each). The advantage is not a single-run fluke. Default-threshold recall is the most seed-sensitive quantity (0.49–0.62), which is why the threshold-independent and matched-cost measures carry the comparison.

## Files

- `01_download_data.py` → `02_inspect_labels.py` → `03_baseline_detector.py` → `04_transformer_detector.py` — the original pipeline (official split).
- `clean_rerun/` — the correction: `inspect_leakage.py` (quantifies the leakage), `run_baseline_clean.py` (article-disjoint split + baseline + bootstrap + matched precision), `quick_baselines.py` (alternative lexical baselines), `04_transformer_clean.py` (transformer on the clean split, saving scores), `compare_clean.py` (bootstrap CIs, McNemar, matched-budget comparison). Run these from the repository root (they read `data/`, created by `01_download_data.py`).
- Working papers I and II, in PDF and Word; `*_v2_corrected.*` supersede the originals.
- Working Paper III, contrastive pairs: `Working_Paper_III_Contrastive_Pairs_v2_corrected.*` and `Lucrarea_III_Perechi_Contrastive_RO_v2_corectata.*` supersede the originals (kept for history); likewise `Academia_Overview_Article_EN_v2_corrected.*`.
- `Erratum_CoCoLoFa_Correction_Round_EN_RO.*` — the single correction round after the CoCoLoFa test; full list in `Corecturi_lucrari_dupa_CoCoLoFa.docx`.
- `agent/` — the read-only audit agent (Gemini API, runs locally); see `agent/README.md`.
- `parlament-antropologic/` — a separate tool that reads the explanatory memoranda of bills in public consultation at the Romanian Senate and produces a descriptive anthropological reading with verified quotes (Gemini API, runs locally); see its README.
- `Marker_Dependence_FalseDilemma_CoCoLoFa_EN.*` (Romanian: `Dependenta_de_Marker_Falsa_Dilema_CoCoLoFa_RO.*`) — the pre-registered structural-sensitivity test of the false-dilemma detector on CoCoLoFa (verdict INCONCLUSIVE; detection 94% with an explicit either/or marker, 55% without). Pre-registration, sample manifest, predictions and report in `benchmark/`.
- `requirements.txt` — pinned versions.
- `dfa/` — **DFA component** (added 11 November 2026, the day the European Commission presented its Digital Fairness Act proposal). `30_dfa_classifier.py` names which DFA-relevant B2C practice (confirmshaming, false urgency/scarcity, trial auto-conversion, obstructed cancellation, drip pricing, undisclosed influencer ad, virtual-currency opacity, undisclosed variable rewards, no human contact, minor-targeted monetisation) a consumer-facing text performs, with abstention and the provision group of the proposal; backends `rules` (offline lexical baseline), `openai`, `ollama`; files without gold labels run in audit mode. `dfa_seed_items.csv` (dev) and `dfa_heldout_items.csv` (held-out, run once after `rules_freeze.sha256`) are author-built. Lexical rules: 24/24 on dev (in-sample, uninformative) and 0/13 on held-out — a keyword checker does not survive paraphrase. Note: `Nota_Componenta_DFA_RO_EN.docx`. Scope: the DFA is consumer law and does not cover political speech; a label is a screening signal, not a legal finding.

## Data

English configuration of **PropXplain** (Qatar Computing Research Institute). Not re-hosted here; `01_download_data.py` reproduces it from source. PropXplain retains its own license.

The external false-dilemma evaluations also use LOGIC (Jin et al., 2022) and CoCoLoFa (Yeh, Wan and Huang, 2024). The CoCoLoFa release used here states no redistribution licence, so the repository publishes identifiers, labels and predictions, not comment texts. Its reference labels record the fallacy each writer was assigned to produce, not an independent reader's judgement.

## Author & license

**Șerban Gabriel Florin** — Independent Researcher, Hannover, Germany · ORCID [0009-0000-2266-3356](https://orcid.org/0009-0000-2266-3356) · Politomorphism Engine (Computational Political Anthropology).
Code: MIT. PropXplain: its own license.
