---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-9a379cf1c32da2fe**

[Dataset website](https://earino.github.io/factory-noaa-incidentnews-shoreline-cleanup/versions/v-9a379cf1c32da2fe/) · [GitHub release](https://github.com/earino/factory-noaa-incidentnews-shoreline-cleanup/releases/tag/v-9a379cf1c32da2fe) · [Hugging Face](https://huggingface.co/datasets/earino/factory-noaa-incidentnews-shoreline-cleanup/tree/v-9a379cf1c32da2fe) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 62f9456796694ccb99318389c7ec85e6c693f0b25ab441a6e5d383dd9c13d69b
<!-- /dataset-factory:links -->

# Will a reported U.S. coastal oil spill require shoreline cleanup? Forward prediction from NOAA IncidentNews notification records

At first notification to NOAA OR&R, will this oil spill later be recorded as having shoreline cleanup applied?

Derived from National Oceanic and Atmospheric Administration (NOAA), Office of Response and Restoration, National Ocean Service. This is not its official product.

Prediction time: At the notification date open_date, before response measures are recorded.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.6577235772357723,
    "brier": 0.2023871935203331
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.21651785714285715
  },
  "calendar_identity": {
    "auc": 0.686178861788618,
    "brier": 0.19967727567217364
  }
}
```

## Limitations

- IncidentNews is a curated set of incidents where NOAA OR&R provided scientific support, not a census of all U.S. oil spills; results do not generalize to unreported or unsupported spills.
- The CSV is a current-vintage snapshot retrieved on 2026-11-30; fields such as potential release and coordinates may have been refined after notification, so this is retrospective research, not proof of historical operational availability.
- The is_measure_shore boolean may collapse 'not used' and 'unknown/not applicable'; value coding must be checked before modeling, and missing responses are excluded.
- Cause tags are excluded because their assignment timing is uncertain; only product, potential volume, location, and notification date are used.
- Potential release volume is not actual release and does not account for differences in toxicity or persistence across commodities.
- Some pre-1985 records come from third-party databases; the 1990 start avoids them but also shortens the series.
- The CSV itself was not downloaded during this research because the scraping service was blocked; row counts and positive rate are estimates from the public index, not measured values.
- NOAA's public-domain statement covers NOAA content; third-party photographs or narrative passages may carry other rights and are excluded from the tabular feature set.
- The task predicts an operational response decision, not spill impact or ecological harm, and should not be read causally.
- The CSV is a current-vintage snapshot; fields such as potential release and coordinates may have been refined after notification, so this is retrospective research, not proof of historical operational availability.
- The publisher measure_shore field, shipped as the target column is_measure_shore, may collapse not used and unknown or not applicable; construction accepts only definitive booleans and excludes other responses, so the negative class means not recorded as applied.
- The population conditions on a non-missing definitive measure_shore value, so target availability is outcome-conditioned even though target values are never used to choose features, thresholds or splits.
- Commodity coarse classes and state parsing are construction rules, not publisher fields; state falls back to unknown when the location text lacks a recognized state name or abbreviation.
- Pre-1990 records and partial-year 2026 are excluded by the frozen date window.
- No full-row availability ledger exists; historical feature availability at notification is unverified.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
