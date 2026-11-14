#!/usr/bin/env python3
# Milestone 3, model 3: a small GRU on the raw window, CPU PyTorch.
# Input: the last WINDOW samples (t-31..t) of s1/s2 qdepth and qtime, nothing
# engineered. One network with one output per horizon (5, 10, 25). Windows never
# cross a run boundary; the first samples of a run are padded with its first
# sample. Channels are standardised with the mean and std of the training rows.
# Class imbalance: pos_weight in the loss, per horizon. No resampling.
# In cross-validation the number of epochs comes from early stopping on the
# runs held out inside the training fold (mean PR-AUC over the horizons).
import copy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

WINDOW = 32
CONFIG = {'window': WINDOW, 'hidden': 32, 'lr': 3e-3, 'batch': 2048, 'max_epochs': 8,
          'patience': 2}


class Net(nn.Module):
    def __init__(self, channels, hidden, outputs):
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)
        self.out = nn.Linear(hidden, outputs)

    def forward(self, x):
        _, h = self.gru(x)
        return self.out(h[-1])


def window_index(pos, start):
    """Sample indices t-WINDOW+1..t for rows at `pos`, clipped at the run start."""
    return np.maximum(pos[:, None] - np.arange(WINDOW - 1, -1, -1)[None, :], start[:, None])


def _x(model, win, rows):
    idx = window_index(win['pos'][rows], win['start'][rows])
    return torch.from_numpy(((win['raw'][idx] - model['mean']) / model['std']).astype(np.float32))


def predict(model, win, rows, batch=16384):
    """Scores (len(rows), outputs) for the pooled rows `rows` of `win`."""
    model['net'].eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            out.append(torch.sigmoid(model['net'](_x(model, win, rows[i:i + batch]))).numpy())
    return np.concatenate(out)


def fit(win, Y, fit_idx, cfg, stop_idx=None, log=None):
    """Train on rows fit_idx. With stop_idx: early stopping, returns the best
    epoch. Without: exactly cfg['epochs'] epochs. Returns (model, epoch, curve)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    cur = win['raw'][win['pos'][fit_idx]]
    model = {'mean': cur.mean(axis=0), 'std': cur.std(axis=0) + 1e-6,
             'net': Net(win['raw'].shape[1], cfg['hidden'], Y.shape[1])}
    net = model['net']
    yf = Y[fit_idx]
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor((~yf).sum(axis=0) / np.maximum(1, yf.sum(axis=0)), dtype=torch.float32))
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
    epochs = cfg['max_epochs'] if stop_idx is not None else cfg['epochs']
    best, best_epoch, best_state, curve = -1.0, 0, None, []
    for ep in range(1, epochs + 1):
        net.train()
        order = rng.permutation(fit_idx)
        for i in range(0, len(order), cfg['batch']):
            rows = order[i:i + cfg['batch']]
            opt.zero_grad()
            loss = loss_fn(net(_x(model, win, rows)), torch.from_numpy(Y[rows].astype(np.float32)))
            loss.backward()
            opt.step()
        if stop_idx is None:
            best_epoch = ep
            continue
        p = predict(model, win, stop_idx)
        ap = float(np.mean([average_precision_score(Y[stop_idx][:, j], p[:, j])
                            for j in range(Y.shape[1])]))
        curve.append(ap)
        if log:
            log('gru epoch %d: stop-AP %.4f' % (ep, ap))
        if ap > best:
            best, best_epoch, best_state = ap, ep, copy.deepcopy(net.state_dict())
        elif ep - best_epoch >= cfg['patience']:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    return model, best_epoch, curve
