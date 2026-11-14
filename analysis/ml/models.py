#!/usr/bin/env python3
# Milestone 3 models. cv.py and evaluate_test.py both fit through these
# functions, so a frozen configuration means the same model in both.
# Every model returns one score per row; higher = burst onset more likely.
# Class imbalance is handled with class weights only (no resampling).
import numpy as np
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LOGREG_GRID = [{'C': c} for c in (0.01, 0.1, 1.0)]
LGBM_GRID = [{'num_leaves': n, 'learning_rate': r} for n in (15, 63) for r in (0.05, 0.1)]
LGBM_FIXED = {'objective': 'binary', 'min_child_samples': 100, 'feature_fraction': 0.8,
              'metric': 'average_precision', 'verbose': -1, 'seed': 0, 'num_threads': 8,
              'deterministic': True, 'force_col_wise': True}
LGBM_MAX_ROUNDS, LGBM_PATIENCE = 500, 30


def pos_weight(y):
    return float((~y).sum() / max(1, y.sum()))


# Logistic regression on standardised features. The scaler is fitted on the
# rows passed in, i.e. on training(-fold) rows only.
def scaler_fit(X):
    return StandardScaler().fit(X)


def logreg_fit_scaled(Xs, y, cfg):
    return LogisticRegression(C=cfg['C'], class_weight='balanced', max_iter=300).fit(Xs, y)


def logreg_fit(X, y, cfg):
    sc = scaler_fit(X)
    return sc, logreg_fit_scaled(sc.transform(X), y, cfg)


def logreg_predict(model, X):
    sc, clf = model
    return clf.predict_proba(sc.transform(X))[:, 1]


# LightGBM. In cross-validation the number of rounds comes from early stopping
# on runs held out inside the training fold; the frozen model uses a fixed
# number of rounds and needs no validation data.
def lgbm_params(cfg, y):
    return dict(LGBM_FIXED, num_leaves=cfg['num_leaves'], learning_rate=cfg['learning_rate'],
                scale_pos_weight=pos_weight(y))


def lgbm_fit_early(dtrain, dstop, cfg, y):
    return lgb.train(lgbm_params(cfg, y), dtrain, LGBM_MAX_ROUNDS, valid_sets=[dstop],
                     callbacks=[lgb.early_stopping(LGBM_PATIENCE, verbose=False)])


def lgbm_fit(X, y, cfg):
    return lgb.train(lgbm_params(cfg, y), lgb.Dataset(X, label=y), cfg['rounds'])


def lgbm_predict(booster, X):
    return booster.predict(X, num_iteration=booster.best_iteration or None)


def fit(name, X, y, cfg, **kw):
    if name == 'logreg':
        return logreg_fit(X, y, cfg)
    if name == 'lgbm':
        return lgbm_fit(X, y, cfg)
    raise ValueError(name)


def predict(name, model, X):
    return {'logreg': logreg_predict, 'lgbm': lgbm_predict}[name](model, X)


def auc_pr(y, s):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, np.asarray(s)))
