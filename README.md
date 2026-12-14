# Personalized Classification of Behavioral Severity of ASD from Structural MRI

**Published in _Scientific Reports_ (2023): [doi.org/10.1038/s41598-023-43478-z](https://www.nature.com/articles/s41598-023-43478-z)**

Autism spectrum disorder (ASD) is usually studied as one label, ASD vs. typically developing (TD).
Clinically, though, a person can be severely affected in one behavioral domain and barely affected in
another. This project models ASD **per behavioral domain and per severity level**. It learns which
brain regions separate each severity group from TD controls, then combines those domain-specific models
into a personalized diagnosis with a map of the regions involved.

The full method, results and discussion are in the [paper](https://www.nature.com/articles/s41598-023-43478-z).
This repository holds the code that implements it.

![System overview](Journal_materials/Figures/Diagrams/main_diagram2.png)

**Tech:** Python · scikit-learn · XGBoost · LightGBM · pandas · NiBabel · FreeSurfer · PySurfer · SLURM cluster

---

## The idea

1. **Split the spectrum by behavior.** Each subject's Social Responsiveness Scale (SRS)
   T-scores are used per domain: *Awareness, Cognition, Communication, Motivation, Mannerisms*, and *Total*.
   Each domain score is binned into clinical severity bands: TD ≤ 59, mild 60–65, moderate 66–75, severe ≥ 76.
   A subject can be TD in one domain and severe in another. The model uses each domain's label rather than the overall diagnosis.
2. **One model per question.** For every domain × severity contrast (mild / moderate / severe vs. TD), a separate
   model is trained. That gives 6 domains × 3 contrasts = **18 behavioral models**, also repeated per age band.
3. **Behavioral neuro-atlases.** The brain features each model selects form a domain-specific atlas: the regions
   that distinguish, for example, *severe communication* from TD.
4. **Personalized diagnosis.** A new subject is projected onto every atlas, scored by every model, and the
   domain-level outputs are combined into a global diagnosis.

![Cohort per behavioral group](Journal_materials/Figures/TD%20vs%20behavioral%20groups.png)

## Pipeline

| Stage | What happens | Code |
|---|---|---|
| **1. Data** | ABIDE II T1-weighted MRI processed with FreeSurfer. Phenotypes (diagnosis, age, sex, SRS) from the ABIDE II composite phenotypic file. | `src/dataset.py` |
| **2. Feature extraction** | For each of 4 morphological measures (area, curvature, thickness, volume) and each Desikan–Killiany (`aparc`) region in both hemispheres, the vertex-wise distribution is summarized by its 20th/40th/60th/80th percentiles: **1,088 features per subject**. A median ± inter-percentile-range representation is also available. | `src/FeatureExtractor.py` |
| **3. Cohort division** | Subjects are labeled per SRS domain by severity band and grouped into each severity-vs-TD contrast, optionally restricted to an age band (5–8, 9–12, 13–15, 16–18, 19–21, 22–28, 28+), with optional age-matched class balancing. | `src/DataDivisor.py` |
| **4. Feature selection** | Features are min-max normalized, then selected with recursive feature elimination with cross-validation (RFECV), run separately with 5 estimators: linear SVM, logistic regression, random forest, XGBoost, LightGBM. | `src/FeatureSelection.py` |
| **5. Classification** | For each selected feature set, 8 classifiers (logistic regression, linear and kernel SVM, ridge, Gaussian naive Bayes, random forest, LightGBM, MLP) are tuned by randomized hyperparameter search with stratified 5-fold CV, optimizing balanced accuracy. | `src/Classifers.py` |
| **6. Global diagnosis** | Each behavioral model's output becomes one input to a second-level classifier (or a performance-weighted vote) that gives the final ASD/TD decision. | `src/Phase2Classification.py`, `src/main_production_pipeline.py` |
| **7. Neuro-atlas analysis** | Features selected repeatedly across experiments are tested for significance against chance selection and rendered on the cortical surface. | `src/neuro_atlas_analysis.py`, `src/FreesurferDisplayer.py`, `notebooks/15_pysurfer.ipynb` |

## Experiment design

Experiments are **config-driven**. Each experiment is a JSON file describing the data representation,
cohort, feature selectors and classifiers, for example:

```json
{
  "data_repr": "percentile",
  "normalizer": "minmax",
  "DD": {"srs_type": "comm", "severity_group": ["sever", "TD"], "age_group": null, "balance": false},
  "FS": {"est": ["lsvm", "rf", "lgbm", "lr", "xgb"], "cv": 5, "scoring": "balanced_accuracy", "step": 1},
  "ML": {"est": ["lr", "lsvm", "svm", "lgbm", "rf", "ridge", "gnb", "nn"], "cv": 5,
         "scoring": "balanced_accuracy", "hyper_search_type": "random", "n_iter": 50}
}
```

`experiments/` holds the full grid: 3 severity contrasts × 8 age groups × 6 SRS domains.
`main.py` takes a folder of configs, recreates the folder tree under the output directory, and runs the
experiments in parallel threads. Each run saves its cohort, normalizer, fitted RFECV objects, fitted
hyperparameter searches, selected features and diagnostic plots. The grid was run repeatedly on the
University of Louisville SLURM cluster.

![Experiment grid](Journal_materials/Figures/Diagrams/ABIDEII-Behavioral-Experiment-Setup.drawio.png)

## Getting started

The paper's results were produced with **Python 3.7, scikit-learn 0.24.2 and pandas 1.1.1**. Some APIs the
code relies on were removed in later versions, so use the original environment to reproduce them:

```bash
conda env create -f brain_torch.yml
```

`brain_torch.yml` was exported with platform-specific build strings. On another OS, use
`bigdata_brain_torch.yml` (the cluster environment) and pin `python=3.7 scikit-learn=0.24.2 pandas=1.1.1`.

**Data.** The `data/` folder is not tracked. You need ABIDE II FreeSurfer outputs, available from the
[ABIDE II project](http://fcon_1000.projects.nitrc.org/indi/abide/abide_II.html). Then run from `src/`:

```bash
cd src
python dataset.py              # FreeSurfer surfaces + annotations -> one JSON per subject
python FeatureExtractor.py     # per-region percentile features -> ../data/feature_extraction/percentile/raw.csv
```

Create the per-domain cohort files once by running an experiment with `"divide_data": true`
(or calling `DataDivisor(...).divide()`). Then run a folder of experiments:

```bash
python main.py -i ../experiments/sever_TD/AgebetweenNonetNone_sever_TD_percentile_minmax -o ../output
```

The extracted feature matrix (1,038 ABIDE II subjects × 1,088 features, with diagnosis, age, sex and SRS
T-scores) is included in `notebooks/raw_data_perc_for_production_testing.csv`, alongside the phenotype file
`notebooks/updated_pheno.csv`.

> **Note on older outputs.** Before this version, `pseudo_metrics.csv` swapped two columns: `sens` held PPV
> and `PPV` held sensitivity. Accuracy, F1, specificity and NPV were not affected.

## Repository structure

```
├── src/                   # pipeline code (run scripts from here)
│   ├── main.py            # entry point: runs a folder of JSON experiments
│   ├── main_experiments.py    # Experiment: cohort -> feature selection -> classifiers -> reports
│   ├── dataset.py, FeatureExtractor.py   # FreeSurfer -> features
│   ├── DataDivisor.py     # SRS severity labelling, age/sex filtering, balancing
│   ├── FeatureSelection.py, Classifers.py
│   ├── Phase2Classification.py, main_production_pipeline.py, ProductionModelCreator.py
│   ├── neuro_atlas_analysis.py, FreesurferDisplayer.py
│   └── constants.py       # paths, classifier registry, hyperparameter grids, SRS bands
├── experiments/           # JSON experiment grid (severity x age group x SRS domain)
├── experiments_adj/       # adjusted grid used for the repeated cluster runs
├── experiments_testing/   # small grid for testing the pipeline
├── notebooks/             # analysis, EDA, model export and visualization notebooks (00-15)
├── Journal_materials/     # paper figures and notes
├── archive/               # research notes, cluster launch scripts, slides, scratch files
├── brain_torch.yml, bigdata_brain_torch.yml   # conda environments
└── CITATION.cff
```

## Citation

If you use this code, please cite the paper:

> Ali, M. T., et al. (2023). *Scientific Reports*. https://doi.org/10.1038/s41598-023-43478-z
