import xgboost as xgb
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from bed_reader import open_bed
import pandas as pd
import argparse
from itertools import product
from sklearn.metrics import roc_auc_score
from utils import *
import json
from math import prod
from sklearn.model_selection import GridSearchCV, PredefinedSplit
import time

parser = argparse.ArgumentParser()
parser.add_argument("-bed-train", "--bed-train", help="BED file train", default=None)
parser.add_argument("-bed-val", "--bed-val", help="BED file validation", default=None)
parser.add_argument("-bed-test", "--bed-test", help="BED file test", default=None)
parser.add_argument("-cov-train", "--cov-train", help="Covariates file train", default=None)
parser.add_argument("-cov-val", "--cov-val", help="Covariates file validation", default=None)
parser.add_argument("-cov-test", "--cov-test", help="Covariates file test", default=None)
parser.add_argument("-phen-train", "--phen-train", help="PHEN file train", default=None)
parser.add_argument("-phen-val", "--phen-val", help="PHEN file validation", default=None)
parser.add_argument("-phen-test", "--phen-test", help="PHEN file test", default=None)
parser.add_argument("-hyperparams", "--hyperparams", help="Hyperparams", default=None)
parser.add_argument("-out-pred", "--out-pred", help="Output prefix for predictions", default=None)
parser.add_argument("-out", "--out", help="Output prefix", default=None)
args = parser.parse_args()

print("----- xgboost.py -----")
print("--bed-train", args.bed_train)
print("--bed-val", args.bed_val)
print("--bed-test", args.bed_test)
print("--cov-train", args.cov_train)
print("--cov-val", args.cov_val)
print("--cov-test", args.cov_test)
print("--phen-train", args.phen_train)
print("--phen-val", args.phen_val)
print("--phen-test", args.phen_test)
print("--hyperparams", args.hyperparams)
print("--out-pred", args.out_pred)
print("--out", args.out)
print("\n", flush=True)

bed_train = open_bed(args.bed_train)
bed_val = open_bed(args.bed_val)
bed_test = open_bed(args.bed_test)

# Read full matrix (samples x SNPs)
X_train = bed_train.read()
X_val = bed_val.read()
X_test = bed_test.read()

print("Shape of train data matrix:", X_train.shape)
print("Shape of validation data matrix:", X_val.shape)
print("Shape of test data matrix:", X_test.shape)

include_cov = (
    args.cov_train is not None
    and args.cov_val is not None
    and args.cov_test is not None
)

if include_cov:
    df_cov_train = pd.read_table(args.cov_train, sep="\t", dtype={"IID": "string"})
    Z_train = df_cov_train.iloc[:, 2:].values
    X_train = np.hstack((X_train, Z_train))

    df_cov_val = pd.read_table(args.cov_val, sep="\t", dtype={"IID": "string"})
    Z_val = df_cov_val.iloc[:, 2:].values
    X_val = np.hstack((X_val, Z_val))

    df_cov_test = pd.read_table(args.cov_test, sep="\t", dtype={"IID": "string"})
    Z_test = df_cov_test.iloc[:, 2:].values
    X_test = np.hstack((X_test, Z_test))

# Standardization
mean = np.nanmean(X_train, axis=0)
std = np.nanstd(X_train, axis=0)
std[std == 0] = 1

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

df_phen_train = pd.read_table(args.phen_train, header=None, names=["IID", "FID", "Y"], sep="\s+", dtype={"IID": "string", "IID": "string", "Y": "float64"})
y_train = df_phen_train["Y"].values

df_phen_val = pd.read_table(args.phen_val, header=None, names=["IID", "FID", "Y"], sep="\s+", dtype={"IID": "string", "IID": "string", "Y": "float64"})
y_val = df_phen_val["Y"].values

df_phen_test = pd.read_table(args.phen_test, header=None, names=["IID", "FID", "Y"], sep="\s+", dtype={"IID": "string", "IID": "string", "Y": "float64"})
y_test = df_phen_test["Y"].values

print("Number of train samples in PHEN file:", y_train.shape)
print("Number of test samples in PHEN file:", y_test.shape)

match_train = np.array_equal(bed_train.iid, df_phen_train["IID"].values)
match_val = np.array_equal(bed_val.iid, df_phen_val["IID"].values)
match_test = np.array_equal(bed_test.iid, df_phen_test["IID"].values)

if not match_train:
    raise ValueError("Train IIDs don't match! (FAM vs PHEN)")
elif not match_val:
    raise ValueError("Validation IIDs don't match! (FAM vs PHEN)")
elif not match_test:
    raise ValueError("Test IIDs don't match! (FAM vs PHEN)")
else:
    print("Train IID match (FAM vs PHEN):", match_train, flush=True)
    print("Validation IID match (FAM vs PHEN):", match_val, flush=True)
    print("Test IID match (FAM vs PHEN):", match_test, flush=True)

X = np.concatenate([X_train, X_val], axis=0)
y = np.concatenate([y_train, y_val], axis=0)
test_fold = np.concatenate([
    np.full(len(X_train), -1),
    np.zeros(len(X_val))
])
ps = PredefinedSplit(test_fold)

# parameter grid
f = open(args.hyperparams, "r")
param_grid = json.load(f)
n_combinations = prod(len(v) for v in param_grid.values())
print("Grid params:", param_grid, flush=True)
print("Number of combinations:", n_combinations, flush=True)

xgb_model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        n_estimators=100,
        early_stopping_rounds=10)

random_search = GridSearchCV(xgb_model, param_grid=param_grid, scoring="r2", cv=ps, n_jobs=1, verbose=10, refit=True)

print("----- Starting grid search -----", flush=True)
t_s = time.time()
random_search.fit(X, y, eval_set=[(X_val, y_val)])
t_total = time.time() - t_s
t_avg = t_total / n_combinations
best_params = random_search.best_params_
best_r2 = random_search.best_score_
final_model = random_search.best_estimator_
print("----- Grid search finnished -----")
print(f"Total elapsed time: {t_total:.4f} seconds")
print(f"Average model run time: {t_avg:.4f} seconds")
print("Best params:", best_params)
print("Best params:", best_params)
print("Best validation R2:", best_r2, flush=True)

# Predict
y_pred_train = final_model.predict(X_train)
y_pred_val = final_model.predict(X_val)
y_pred_test = final_model.predict(X_test)

if args.out_pred is not None:
    df_pred_train = df_phen_train.copy()
    df_pred_val = df_phen_val.copy()
    df_pred_test = df_phen_test.copy()

    df_pred_train["Y"] = y_pred_train
    df_pred_val["Y"] = y_pred_val
    df_pred_test["Y"] = y_pred_test

    df_pred_train.to_csv(f"{args.out_pred}_train_pred.csv", index=False, sep="\t")
    df_pred_val.to_csv(f"{args.out_pred}_val_pred.csv", index=False, sep="\t")
    df_pred_test.to_csv(f"{args.out_pred}_test_pred.csv", index=False, sep="\t")

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2_test = r2_score(y_test, y_pred_test)
corr2_test = (np.dot(y_test, y_pred_test) / (np.linalg.norm(y_test) * np.linalg.norm(y_pred_test)))**2
test_metrics = {"RMSE": f"{rmse:.8f}", "R2": f"{r2_test:.8}", "CORR2": f"{corr2_test:.8}", "T_AVG": f"{t_avg:.8}"}
print("Test metrics:", test_metrics, flush=True)
df_test_metrics = pd.DataFrame(test_metrics, index=[0])
df_test_metrics.to_csv(f"{args.out}_test_metrics.csv", index=False, sep="\t")

# Store final model
final_model.save_model(f"{args.out}_final_model.json")