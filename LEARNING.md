# Learning guide: understand every line of ST-Auditor

Read the files in this order. Each step lists the idea, the file, and a small exercise. By the end you should be able to explain the project to Prof. Li without notes.

## 1. The data (`st_auditor/data.py`)

**Idea.** A spot is a small circle of tissue. For each spot we have three things:

- **X:** image features of its H&E tile. A pretrained network turns the picture into about 2,000 numbers.
- **Y:** the measured activity of ~50 genes, log-transformed.
- **Coordinates:** where the spot sits on the slide.

**Key rule:** split by *patient*, never by spot. Neighbouring spots look almost identical, so a spot-level split lets a model "cheat" by memorising a slide.

**Exercise:** run `python -c "from st_auditor import make_synthetic_task as m; t=m(); print(t.X.shape, t.Y.shape, t.patients)"`.

## 2. Synthetic organs (`st_auditor/synthetic.py`)

**Idea.** Before trusting a method on real data, test it where you *know* the answer. We plant failure modes:

- **Hidden genes:** cannot be seen in H&E.
- **Conditional genes:** visible except in tumour and immune regions.
- **Blurry necrotic tiles.**
- **Patients with a strong stain shift.**

**Exercise:** change `hidden_amp` so that stroma is also heterogeneous. Rerun `scripts/run_synthetic.py --quick`. Does the planted-failures table change the way you expect?

## 3. The models being audited (`st_auditor/predictors.py`)

**Idea.** Ridge regression on PCA features is the official HEST-Benchmark protocol. kNN copies the expression of look-alike training tiles, as retrieval methods like BLEEP do. Different models fail in different places.

**Exercise:** add a fifth predictor, e.g. `RandomForestRegressor`, to `PREDICTORS` and rerun.

## 4. Cross-fitting (`st_auditor/crossfit.py`), the most important file

**Idea.** To learn what mistakes look like, you need *honest* mistakes, made on patients the model never trained on. So we use K-fold by patient: train on K−1 folds, predict the held-out fold, and repeat.

Every descriptor of a row is computed from the *training* folds only. If you computed "gene average" using the test spots, the auditor would be learning from the answer. That's called **leakage**, and it's the most common way ML papers in biology fool themselves.

**Exercise:** find every place where `tr` (training indices) is used to compute a descriptor. Why is `g_autocorr` computed only on training spots?

## 5. The auditor (`st_auditor/auditor.py`)

**Idea.** Gradient-boosted trees predict `log(1 + error)` from the descriptors. Trees learn "if-then" failure rules, such as *if the gene is hard AND the tile looks immune, expect a big error*.

The auditor never sees gene or organ names, which is why it can transfer to new organs.

**Exercise:** set `use_image=False` and rerun. How much of the auditor's power came from what the tissue looks like?

## 6. How we judge it (`st_auditor/metrics.py`)

**Within-gene metrics.** Some genes are just harder. A score that only says "gene X is hard" is useless to a pathologist looking at gene X, so we rank spots *within each gene*.

**AUROC.** Can the score separate the worst 20% of predictions from the rest? 0.5 is a coin flip, 1.0 is perfect.

**Risk-coverage.** Keep the most-trusted c% of predictions and measure their error. A good trust score makes this curve drop.

**The ceiling.** Part of every error is random noise, so even a perfect-knowledge score can't reach AUROC 1.0. Always report what is *achievable*, not just what you got.

**Restriction of range.** Pearson r on a subset can go *down* even when every kept prediction is better, because the subset covers a narrower range of values. That's why the headline is error, not Pearson.

**Exercise:** in `tests/test_metrics.py`, explain why a constant score gives AUROC 0.5.

## 7. The protocol (`st_auditor/benchmark.py`)

**Idea.** Leave-one-organ-out: train the auditor on all organs but one, then test on the one it never saw. To be worth anything, it must beat every simple baseline, especially `predicted_level`, which the NeurIPS 2026 benchmark found existing uncertainty methods are redundant with.

## 8. Things that went wrong while building this (and what they teach)

- **Unrealistic synthetic encoders.** At first every synthetic organ had its own random "image encoder". The auditor couldn't transfer, because image features meant different things in each organ. Real data uses one encoder for every slide, so the generator now shares it. **Lesson:** a simulation is only useful if it keeps the property your method depends on.
- **A single organ isn't enough.** An auditor trained on one tiny organ was no better than random on another. With 2+ organs it transfers. **Lesson:** the scale and diversity of training data matter more than the model.
- **Routing didn't help.** Picking the most-trusted model per spot didn't beat simply averaging the models. **Lesson:** report negative results; they tell you where to look next.

## 9. v0.2: making the auditor better, honestly

- **Smoothing the target.** If most of a single spot's error is luck, then teaching the auditor to predict it teaches it to chase noise. Averaging over neighbours keeps the part that can be learned: "this *region* is hard".
- **Rank targets.** We judge the auditor on ranking *within each gene*, so we train it on that ranking. Choosing a training target that matches the evaluation is a general ML trick.
- **The fairer bar.** We smooth the auditor's map, so we also smooth the baseline's map. Otherwise a win might only show that smoothing helps, not that the auditor does. Always ask: *would the baseline get the same boost?*
- **Pre-registration and ablation.** The default settings were chosen before seeing real results. The ablation table then shows each upgrade's effect on the same data. If you instead picked whichever setting scored best on the test organs, you would be overfitting to the test set, which is the same mistake as leakage, made one level up.

**Exercise:** in `results/synthetic/report.md`, which upgrade helped most? Then check whether the same is true in the HEST report. If synthetic and real data disagree, which one should you believe?

## Words to know

cross-fitting / out-of-fold · leakage · ablation · pre-registration · patient-level split · within-group ranking · AUROC · risk-coverage / selective prediction · AURC · restriction of range · gradient boosting · domain shift / out-of-distribution
