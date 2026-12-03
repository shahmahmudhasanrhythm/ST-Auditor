<p align="center"><img src="docs/card.svg" alt="ST-Auditor" width="100%"></p>

<p align="center">
  <a href="https://github.com/shahmahmudhasanrhythm/ST-Auditor/actions/workflows/tests.yml"><img src="https://github.com/shahmahmudhasanrhythm/ST-Auditor/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/license-MIT-5eead4" alt="MIT license">
  <img src="https://img.shields.io/badge/status-research%20prototype-a78bfa" alt="research prototype">
</p>

**A model that learns where *other* AI models are wrong when they predict gene expression from H&E slides.**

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

> ⚠️ **Synthetic data** only shows that the pipeline works and finds failures planted on purpose.

On 5 synthetic organs (leave-one-organ-out), the current auditor reaches within-gene AUROC 0.600. A cheating score that knows the true tissue regions reaches about 0.60, so the auditor gets close to what is achievable. It beats predicted level on 5 of 5 organs. Details: [`results/synthetic/report.md`](results/synthetic/report.md).

## What's new in v0.2

Each upgrade can be switched on or off. Their default settings were fixed *before* running them on real data, and every run prints an ablation table so the effect of each one is measured, not assumed.

- **Smoothed target:** the auditor learns from the error averaged over each spot's 6 neighbours. Single-spot error is mostly counting noise.
- **Rank target:** the auditor learns each error's rank within its gene, which is exactly how it is judged.
- **Smoothed trust map:** final scores are averaged over neighbouring spots.
- **A fairer bar:** the auditor must also beat a *smoothed* predicted level, so any gain can't come from smoothing alone.
- **Trust-weighted ensemble** (`auditor_weighted`): models are averaged with weights from the auditor. On synthetic data it beats the plain average on all 5 organs (small gains).
- **Official HEST Pearson:** correlation is computed per held-out patient fold, then averaged, as the benchmark does.
- **Pathology encoders:** `--encoder uni` and `--encoder hoptimus0` (both need Hugging Face access).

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
