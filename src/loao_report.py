"""Analyse the leave-one-activity-out runs (scripts/loao.sh): paired model comparisons on the same students.

Reads results/train/preds_loao_<target>_e<E>[_emb32].csv.gz (dipser_train.py --test-experiment E: predictions
only on experiment E's rows) and, for each target, held-out activity and model, compares the model with the
baseline (lr_now, the deployed model) on exactly the same seconds:

  across-student AUROC   computed inside each GroupKFold test fold and averaged over folds (as dipser_train.py);
                         the difference to the baseline with a 95% CI from resampling students (paired)
  within-student AUROC   per recording, then the difference to the baseline per recording: mean, share of
                         recordings where the model is better, Wilcoxon signed-rank p
  --smooth W             predictions first averaged over the trailing W s of the recording (what perceive.py
                         reports), then scored the same way

  python src/loao_report.py                       # bored_now, per second
  python src/loao_report.py --smooth 20           # 20 s trailing mean, like the perceive.py reports
  python src/loao_report.py --target onset_10s    # a forecasting target
  python src/loao_report.py --emb-suffix _hse_emb32   # +emb = the HSEmotion embedding instead of OpenFace's
"""
import argparse, glob, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

MODELS = ["lr_now", "lr_win", "hgb_win", "gru", "lstm", "lr_win+emb", "gru+emb", "lstm+emb"]


def load(res, T, E, target, smooth, suffix="", emb_suffix=None):
    d = pd.read_csv(f"{res}/preds_loao_{T}_e{E}{suffix}.csv.gz")
    folds = np.zeros(len(d), int)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(d, groups=d.student)):
        folds[te] = f
    d["fold"] = folds
    try:
        e = pd.read_csv(f"{res}/preds_loao_{T}_e{E}{emb_suffix or suffix + '_emb32'}.csv.gz")
        for m in ("lr_win", "gru", "lstm"):
            d[f"{m}+emb:{target}"] = e[f"{m}:{target}"]
    except FileNotFoundError:
        pass
    models = [m for m in MODELS if f"{m}:{target}" in d]
    d = d[d[f"lr_now:{target}"].notna() & d[target].notna()].copy()
    if smooth:
        for m in models:
            d[f"{m}:{target}"] = d.groupby("student")[f"{m}:{target}"].transform(
                lambda s: s.rolling(smooth, min_periods=1).mean())
    return d, models


def fold_auc(y, p, fold):
    r = [roc_auc_score(y[fold == f], p[fold == f]) for f in np.unique(fold)
         if 0 < y[fold == f].mean() < 1]
    return np.mean(r) if r else np.nan


def ws_auc(d, col, target):
    return d.groupby("student").apply(
        lambda g: roc_auc_score(g[target], g[col]) if 0 < g[target].mean() < 1 else np.nan,
        include_groups=False).dropna()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default="results/train")
    ap.add_argument("--target", default="bored_now", help="bored_now (= the state now) or onset_<H>s")
    ap.add_argument("--smooth", type=int, default=0)
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--base", default="lr_now")
    ap.add_argument("--suffix", default="", help="run suffix of loao.sh, e.g. _no8 (its +emb runs: _no8_emb32)")
    ap.add_argument("--emb-suffix", default=None, help="suffix of the +emb runs, default <suffix>_emb32; "
                    "e.g. _hse_emb32 or _marlin_emb32 for the pretrained encoders")
    a = ap.parse_args()
    files = glob.glob(f"{a.res}/preds_loao_*_e[0-9]{a.suffix}.csv.gz")
    runs = sorted({(m.group(1), int(m.group(2))) for f in files
                   if (m := re.search(rf"preds_loao_(\w+?)_e(\d){re.escape(a.suffix)}\.csv", f))})
    rng = np.random.default_rng(0)
    rows = []
    for T, E in runs:
        d, models = load(a.res, T, E, a.target, a.smooth, a.suffix, a.emb_suffix)
        y, fold, st = d[a.target].to_numpy(), d.fold.to_numpy(), d.student.to_numpy()
        idx = {s: np.flatnonzero(st == s) for s in np.unique(st)}
        S = list(idx)
        boots = [np.concatenate([idx[s] for s in rng.choice(S, len(S))]) for _ in range(a.boot)]
        P = {m: d[f"{m}:{a.target}"].to_numpy() for m in models}
        base_b = np.array([fold_auc(y[b], P[a.base][b], fold[b]) for b in boots])
        ws_base = ws_auc(d, f"{a.base}:{a.target}", a.target)
        for m in models:
            auc = fold_auc(y, P[m], fold)
            r = dict(target=T, E=E, model=m, auc=auc, n_students=len(S))
            ws = ws_auc(d, f"{m}:{a.target}", a.target)
            r["ws"] = ws.mean()
            if m != a.base:
                diff_b = np.array([fold_auc(y[b], P[m][b], fold[b]) for b in boots]) - base_b
                r["d_auc"] = auc - fold_auc(y, P[a.base], fold)
                r["d_lo"], r["d_hi"] = np.nanpercentile(diff_b, [2.5, 97.5])
                r["p_boot"] = np.mean(diff_b <= 0)
                dd = (ws - ws_base).dropna()
                r["d_ws"], r["ws_better"] = dd.mean(), (dd > 0).mean()
                r["p_ws"] = wilcoxon(dd).pvalue if len(dd) > 5 else np.nan
                r["ws_pairs"] = dd.to_dict()
            rows.append(r)
    R = pd.DataFrame(rows)
    tag = f"{'state now' if a.target == 'bored_now' else a.target}{f', {a.smooth} s trailing mean' if a.smooth else ', per second'}"
    for T in R.target.unique():
        X = R[R.target == T]
        print(f"\n######## {T}  ({tag})  baseline {a.base}")
        print("AUROC across students, by held-out activity:")
        p = X.pivot(index="model", columns="E", values="auc").reindex([m for m in MODELS if m in X.model.values])
        p["mean"] = p.mean(axis=1)
        print(p.round(3).to_string())
        print(f"\ndifference to {a.base} [95% CI, paired over students]; * = CI above 0:")
        C = X[X.model != a.base]
        tab = C.assign(cell=[f"{r.d_auc:+.3f} [{r.d_lo:+.2f},{r.d_hi:+.2f}]{'*' if r.d_lo > 0 else ' '}"
                             for r in C.itertuples()]).pivot(index="model", columns="E", values="cell")
        print(tab.reindex([m for m in MODELS if m in tab.index]).to_string())
        print(f"\nwithin-student, pooled over all held-out recordings (each student x activity once):")
        for m in [m for m in MODELS if m in C.model.values]:
            pairs = pd.Series({(E, s): v for r in C[C.model == m].itertuples() for s, v in r.ws_pairs.items()
                               for E in [r.E]})
            n_better = (C[C.model == m].d_auc > 0).sum()
            print(f"  {m:11s} ws {X[X.model == m].ws.mean():.3f} (base {X[X.model == a.base].ws.mean():.3f}) "
                  f"diff {pairs.mean():+.3f}, better in {(pairs > 0).mean():.0%} of {len(pairs)} recordings, "
                  f"Wilcoxon p = {wilcoxon(pairs).pvalue:.2g} | across-student AUROC better in {n_better}/"
                  f"{len(C[C.model == m])} activities, CI above 0 in {(C[C.model == m].d_lo > 0).sum()}/"
                  f"{len(C[C.model == m])}")


if __name__ == "__main__":
    main()
