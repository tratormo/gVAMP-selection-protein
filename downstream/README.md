# Models on the selected variants

| Folder | Model | Input |
|---|---|---|
| `xgboost/` | XGBoost, hyperparameters chosen on the validation set from a grid of 32 settings | the Stage 2 genotype sets and the covariates |
| `kumo/` | NVIDIA Kumo Tabular, a pretrained tabular foundation model that predicts in context, without training | the highest-ranked variants of the Stage 2 fit and the covariates |
