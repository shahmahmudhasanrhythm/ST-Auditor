# ST-Auditor

**A model that learns where *other* AI models are wrong when they predict gene expression from H&E slides.**

[![tests](https://github.com/shahmahmudhasanrhythm/ST-Auditor/actions/workflows/tests.yml/badge.svg)](https://github.com/shahmahmudhasanrhythm/ST-Auditor/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![status](https://img.shields.io/badge/status-research%20prototype-orange)

## The problem

"Virtual spatial transcriptomics" models read a cheap H&E slide and predict which genes are active at each spot. In 2026 they began to be used for patient-level claims about biomarkers and treatment response. However, a NeurIPS 2026 benchmark found that their uncertainty estimates are
[*largely redundant with the predicted mean*](https://neurips.cc/virtual/2026/169459). In practice, the models can't tell you which of their predictions to distrust.

## The idea

Instead of asking each model how sure it is, **train a separate model on many models' honest mistakes.**

```mermaid
flowchart LR
    A[H&E tiles + measured genes<br/>many organs, many patients] --> B[Cross-fit 4 predictors<br/>patient-level folds]
    B --> C[Out-of-fold mistakes<br/>one row per spot x gene x model]
    C --> D[ST-Auditor<br/>gradient-boosted trees]
    D --> E[Trust map for a NEW organ<br/>it has never seen]
    E --> F1[Flag unreliable spots]
    E --> F2[Pick the best model per spot]
    E --> F3[Decide where to really sequence]
```

The auditor never sees gene names or organ names. It only sees descriptions of the gene, the tile and the prediction:

- how predictable the gene was in cross-validation, and how spatially smooth it is
- how unusual the tile looks compared with the training data
- how much the different models disagree
- how wrong a model was on the most similar-looking training tiles
- a few image components describing what the tissue looks like

Because of that, **one auditor trained on some organs can audit a new organ with genes it has never seen.**

## Results so far

### Real data: all 10 HEST-Benchmark organs

ResNet-50 image features. Leave-one-organ-out: for each organ, the auditor is trained on the other 9 and audits the one it has never seen. 95% confidence intervals come from resampling genes. Full report: [`results/hest_resnet50/report.md`](results/hest_resnet50/report.md).

| trust score (mean over 10 organs) | within-gene AUROC ↑ | AURC gain ↑ | error of top-50% kept ↓ |
|---|---|---|---|
| **ST-Auditor** | **0.662** | **0.372** | **0.786** |
| predicted level (the NeurIPS bar) | 0.636 | 0.307 | 0.815 |
| abs. predicted z-score | 0.578 | 0.018 | 0.993 |
| neighbour residual | 0.571 | 0.163 | 0.914 |
| model disagreement | 0.562 | 0.107 | 0.938 |
| random | 0.500 | 0.000 | 1.000 |

- **Pooled over all organs,** the auditor beats predicted level by +0.026 AUROC [95% CI +0.018, +0.034] and +0.065 AURC gain [+0.050, +0.078].
- **Per organ:** it wins (CI above 0) on 6 of 10 (COAD, IDC, LUNG, LYMPH_IDC, PRAD, SKCM), ties on 3 (CCRCC, HCC, READ), and loses on PAAD.
- **Routing doesn't help yet:** using the auditor to pick a model per spot lowers absolute error in 5 of 10 organs, but never beats a plain average of the models on correlation.
- **Limitations:**
  - With ResNet-50 features, the audited predictors are weak; in 4 organs their mean per-gene correlation is near zero or negative.
  - Several organs have only 2 patients.
  - It's one seed and one image encoder.

### Synthetic organs

> ⚠️ **These are synthetic results.** They show that the pipeline works and that it finds failure modes that were planted on purpose. The real test is HEST-Benchmark (next section).

Five synthetic organs, leave-one-organ-out: the auditor is trained on 4 organs and tested on the 5th.

| trust score | within-gene AUROC ↑ | AURC gain ↑ | error of top-50% kept ↓ |
|---|---|---|---|
| **ST-Auditor** | **0.593** | **0.175** | **0.898** |
| neighbour residual (kNN local error) | 0.550 | 0.091 | 0.947 |
| model disagreement (ensemble) | 0.543 | 0.067 | 0.957 |
| predicted level (the NeurIPS bar) | 0.506 | −0.040 | 1.004 |
| random | 0.500 | 0.000 | 1.000 |

Most spot-level error is counting noise that nothing can predict. Even a cheating score that knows the true tissue regions only reaches AUROC 0.603, so **the auditor gets about 90% of what is achievable on an organ it never saw.**

**What doesn't work yet:** routing each spot to the model the auditor trusts most does *not* beat a simple average of the models. See [`results/synthetic/report.md`](results/synthetic/report.md).

<p align="center"><img src="results/synthetic/auroc.png" width="48%"> <img src="results/synthetic/risk_coverage.png" width="48%"></p>

## Run it

**On your laptop (synthetic, about 2 minutes, no downloads):**

```bash
pip install -r requirements.txt
python scripts/run_synthetic.py
pytest
```

**On real data (HEST-Benchmark, Google Colab with a GPU):** open [`notebooks/ST_Auditor_HEST_Colab.ipynb`](notebooks/ST_Auditor_HEST_Colab.ipynb).

1. Accept the HEST terms on Hugging Face.
2. Run the cells.
3. `scripts/hest_to_npz.py` turns each HEST task into image features plus expression.
4. `scripts/run_benchmark.py` runs the leave-one-organ-out test.

**Audit your own model:** save its patient-level out-of-fold predictions and pass them in.

```python
from st_auditor import load_task, build_audit_table
table = build_audit_table(load_task("data/IDC_resnet50.npz"),
                          external_preds={"my_model": my_oof_predictions})
```

## Code map

| file | what it does |
|---|---|
| `st_auditor/data.py` | the one data format (`STTask`), spatial neighbours |
| `st_auditor/synthetic.py` | synthetic organs with known failure modes |
| `st_auditor/predictors.py` | the models being audited: ridge (HEST protocol), context ridge, kNN retrieval, MLP |
| `st_auditor/crossfit.py` | cross-fitting → the audit table of honest mistakes |
| `st_auditor/auditor.py` | the auditor itself |
| `st_auditor/metrics.py` | within-gene AUROC, risk-coverage, AURC gain |
| `st_auditor/router.py` | use the auditor to pick a model per spot |
| `st_auditor/benchmark.py` | leave-one-organ-out protocol and baselines |

New to these ideas? Read [`LEARNING.md`](LEARNING.md).

## Roadmap

- [ ] HEST-Benchmark run, leave-one-organ-out (ResNet-50 features, then UNI)
- [ ] Audit published models (STFlow, DeepSpot) by passing in their predictions
- [ ] "Where to sequence": spend a real sequencing budget on the spots the auditor distrusts; compare with active-sampling methods
- [ ] Re-check a published virtual-ST biomarker using only trusted spots

## Related work

- [Uncertainty in virtual ST is largely redundant with the predicted mean (NeurIPS 2026)](https://neurips.cc/virtual/2026/169459): the gap this project targets
- [TISSUE (Nature Methods 2024)](https://www.nature.com/articles/s41592-024-02184-y): conformal uncertainty for imputed spatial genes
- [STimage (Nature Communications 2026)](https://link.springer.com/10.1038/s41467-026-68487-0): ensemble aleatoric and epistemic uncertainty
- [HEST-1k (NeurIPS 2024)](https://github.com/mahmoodlab/HEST): data and benchmark
- Active sampling: [SCR²-ST](https://arxiv.org/abs/2512.13635), [STRATA](https://arxiv.org/abs/2610.39151)

As far as I could find, no earlier work trains one model-agnostic auditor on many models' out-of-fold errors and tests it on unseen organs. If you know of one, please open an issue.

## Author

Shah Mahmud Hasan Rhythm, AI undergraduate at Westlake University. Built with help from Claude.
