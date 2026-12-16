"""Trains the ticket classifier with PyTorch.  python train.py  (about 10 minutes on two CPU cores)

A multilingual language model turns each word piece into numbers and stays frozen. A small convolutional
network (windows of 1 to 4 pieces, max over time) learns the desks from 1,572 real tickets.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union
from torch import nn

from engine.desk import LABELS, LONGEST, clean, tokens

EPOCHS, SEEDS, KINDS = 12, 4, len(LABELS)


class TextCNN(nn.Module):
    def __init__(self, filters=128, windows=(1, 2, 3, 4)):
        super().__init__()
        self.norm, self.out = nn.LayerNorm(384), nn.Linear(filters * len(windows), KINDS)
        self.conv = nn.ModuleList([nn.Conv1d(384, filters, k, padding=k - 1) for k in windows])
        self.drop = nn.Dropout(.5)

    def forward(self, x):
        gone = (x.abs().sum(2) == 0).unsqueeze(2)
        h = self.norm(x * 6).masked_fill(gone, 0).transpose(1, 2)
        return self.out(self.drop(torch.cat([F.gelu(c(h)).amax(2) for c in self.conv], 1)))


class Together(nn.Module):
    """The average chance of a few networks that started from different random weights."""

    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([n(x).softmax(1) for n in self.nets]).mean(0)


def fit(x, y, seed):
    torch.manual_seed(seed)
    net, x, y = TextCNN(), torch.tensor(x), torch.tensor(y)
    w = (1 / torch.bincount(y, minlength=KINDS).float()) ** .5  # rare desks count a little more
    w /= w.mean()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=EPOCHS * -(-len(x) // 32))
    for _ in range(EPOCHS):
        net.train()
        for i in torch.randperm(len(x)).split(32):
            loss = F.cross_entropy(net(x[i]), y[i], w, label_smoothing=.08)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            plan.step()
    return net.eval()


def ask(net, x):
    with torch.no_grad():
        return torch.cat([net(b) for b in torch.tensor(x).split(128)]).numpy()


def classic():
    return make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
                         LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))


def marks(p, y):
    return dict(right=round(float((p.argmax(1) == y).mean()), 3), f1=round(float(f1_score(y, p.argmax(1), average="macro", labels=np.unique(y), zero_division=0)), 3))


def main():
    a, b = pd.read_parquet("data/train.parquet"), pd.read_parquet("data/test.parquet")
    given = len(b)
    b = b[~b.text.isin(set(a.text))].reset_index(drop=True)  # 125 test tickets are word for word in the training set
    ta, tb, ya, yb = a.text.map(clean), b.text.map(clean), a.label.to_numpy(), b.label.to_numpy()
    xa, xb = tokens(a.text.tolist()), tokens(b.text.tolist())
    # Choosing: five folds of the training tickets, with equal texts kept together
    deep, plain = np.zeros((len(a), KINDS)), np.zeros((len(a), KINDS))
    for i, j in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(ta, ya, ta):
        deep[j] = ask(Together([fit(xa[i], ya[i], s) for s in range(2)]).eval(), xa[j])
        m = classic().fit(ta.iloc[i], ya[i])
        plain[np.ix_(j, m.classes_)] = m.predict_proba(ta.iloc[j])
    sure = deep.max(1)
    ok = deep.argmax(1) == ya
    line = next((float(t) for t in np.arange(.2, 1, .01) if ok[sure >= t].mean() >= .95), .9)
    nets = Together([fit(xa, ya, s) for s in range(SEEDS)]).eval()
    p, q = ask(nets, xb), classic().fit(ta, ya).predict_proba(tb)
    yes = p.max(1) >= line
    curve = [dict(line=round(float(t), 2), sent=round(float((p.max(1) >= t).mean()), 3), right=round(float((p.argmax(1) == yb)[p.max(1) >= t].mean()), 3)) for t in np.arange(.2, .96, .05) if (p.max(1) >= t).any()]
    out = dict(train=len(a), given=given, test=len(b), folds=dict(deep=marks(deep, ya), plain=marks(plain, ya)), exam=dict(deep=marks(p, yb), plain=marks(q, yb)), line=round(line, 2),
               auto=dict(sent=round(float(yes.mean()), 3), right=round(float((p.argmax(1) == yb)[yes].mean()), 3)), curve=curve, table=confusion_matrix(yb, p.argmax(1), labels=range(KINDS)).tolist())
    print(json.dumps({k: v for k, v in out.items()}, indent=None))
    json.dump(out, open("engine/report.json", "w"))
    torch.onnx.export(nets, (torch.zeros(2, LONGEST, 384),), "engine/head.onnx", input_names=["x"], output_names=["p"], dynamic_axes={"x": {0: "n"}, "p": {0: "n"}}, opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
