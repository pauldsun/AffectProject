"""DIPSER: detect and forecast self-reported boredom from our per-second face features.

Input: <data>/seconds.csv.gz (+ seconds_emb.npz) from dipser_dataset.py, one row per student-second.

Targets (one model output each):
  bored_now     detection: is the student bored at the end of this second?
  onset_<H>s    forecasting: not bored now -> bored within H s (H = 5, 10, 15, 30); only defined while not bored

Models, each a baseline for the next:
  base      constant = training positive rate. AUROC 0.5, AUPRC = positive rate: the floor
  time      logistic regression on time into the recording only (no face at all): is it just "later = more bored"?
  lr_now    logistic regression on the current second's features (no history)
  lr_win    logistic regression on window summaries of the last 30 s (see window_features)
  hgb_win   gradient-boosted trees on the same window summaries (non-linear, interactions)
  gru, lstm, tcn
            small neural sequence models on the raw last --seq seconds of features, one network per fold
            with one output per target (multitask), trained with early stopping on held-out training students

Features: the z_ columns (each student relative to their own past, causal) of the chosen --groups, plus `seen`
(share of the second's frames with a face; 0 for camera gaps). --raw uses the raw columns instead (then the model
can learn "who", which a student-disjoint split punishes). --emb K adds K PCA components of the 1280-d backbone
embedding (PCA fit on the training fold only, then causal per-student z, like the others).

--shift S trains and scores on the label reported S s LATER (each recording's label timeline moved S s earlier;
the last S s of a recording get no label). If self-reports lag what the face shows, detection peaks at some S > 0:
a data-driven estimate of the reporting delay. S < 0 is the control (labels moved later).

--margin M leaves out the bored_now seconds within M s of any reported switch (in or out of the state), in training
and scoring; windows of nearby switches merge. Self-reports were made the next day, one frame per second, so a
switch's exact second is uncertain. Scores are then on an easier subset: compare models on the same --margin.

--band W leaves out the seconds whose onset is just past the horizon: for onset_<H>s, seconds with H <
time_to_bored <= H + W get no label (neither positive nor negative), in training and in scoring. Self-reported
switch times are late or early by several seconds, so those seconds are the ones most likely mislabelled 0. The
positives (time_to_bored <= H) are unchanged; the task becomes "within H s" vs "more than H + W s away".

Evaluation: GroupKFold by student (no student in both train and test). AUROC and AUPRC are computed inside each
test fold and averaged over folds (see fold_mean), with a 95% CI from resampling students. Only seconds >= --start
are used, so the causal z-scores (20 s warm-up) and the 30 s windows have history.

Within-student scores (ws_ columns, separate table): AUROC over ONE recording's own seconds (one student in one
experiment), averaged over the recordings that have both classes for that target. It asks "when is this student bored / about to be", with every
difference between students removed; the fold scores above mix that with "which students". 95% CI from resampling
those students.

  python src/dipser_train.py                                     # all models, default feature groups
  python src/dipser_train.py --models lr_win --groups pose       # one group alone (ablation)
  python src/dipser_train.py --models lr_win,gru --emb 32 --tag emb32
  python src/dipser_train.py --band 10                            # ignore the 10 s just past each horizon
  python src/dipser_train.py --models lr_win --coef               # + the window model's largest weights
  python src/dipser_train.py --target enjoyment                   # another self-reported state (see retarget)
  python src/dipser_train.py --experiment 2 --clock               # + time into the recording as a feature
  python src/dipser_train.py --experiment 2,3                     # train on both; scored overall and per experiment
  python src/dipser_train.py --experiment 2,3 --target expert_e3  # an expert annotator's boredom instead of self
  python src/dipser_train.py --experiment 2,3 --shift 5           # the label reported 5 s later

--test-experiment E is a transfer test: models are fit on the --experiment rows only and scored on experiment E's
rows only (--data can list several dataset folders, e.g. data/dipser/dataset,data/dipser/dataset_exp8). With the
usual folds the test students are held out too (new setting AND new people; a test student's own training-experiment
rows are not used). --folds 1 fits once on every training-experiment row (new setting, same people). The per-student
z features make both possible: each student is compared with their own past in the test experiment.

  python src/dipser_train.py --data data/dipser/dataset,data/dipser/dataset_exp8 --experiment 2,3 --test-experiment 8

--clock adds the second number (time into the recording) to every model's features, so face models are compared
with the time model on equal terms: does the face add anything beyond "how far into the session"?

--experiment 2,3 pools experiments. The same student's recordings always share a fold. Scores are written for
all rows (exp "all") and for each experiment's rows (exp "2", "3"), comparable with single-experiment runs.
"""
import argparse, copy, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dipser_dataset import HORIZONS, causal_z

TARGETS = ["bored_now"] + [f"onset_{H}s" for H in HORIZONS]
EMOTIONS = ("neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt")
GROUPS = {                                    # per-second columns of dipser_dataset.py, by perception component
    "pose": ["head_pitch_mean", "head_yaw_mean", "head_roll_mean",
             "head_pitch_sd", "head_yaw_sd", "head_roll_sd", "head_speed"],
    "gaze": ["gaze_yaw_mean", "gaze_pitch_mean", "gaze_yaw_sd", "gaze_pitch_sd"],
    "emotion": [f"emo_{e}_mean" for e in EMOTIONS],
    "au": [f"au_{i}_mean" for i in range(8)],
    "geometry": ["eye_open_mean", "eye_open_sd", "eye_open_min", "mouth_open_mean", "mouth_open_sd",
                 "brow_raise_mean", "brow_raise_sd", "brow_gap_mean"],
    "position": ["face_x_mean", "face_y_mean", "face_size_mean"],
    "body": [f"{c}_mean" for c in ("shoulder_w", "shoulder_x", "shoulder_y", "shoulder_tilt", "neck",
                                    "head_lean", "hand_face", "hands_visible")]
            + [f"{c}_sd" for c in ("shoulder_x", "shoulder_y", "shoulder_tilt", "neck", "head_lean", "hand_face")],
    "hand": ["data_hand_left", "data_hand_right"],      # the DATASET's hand detector, not ours: off by default
    # HSEmotion's AffectNet scores on our face crops (extract_pretrained.py dataset --emb hsemotion): off by default
    "hse": ["hse_valence_mean", "hse_arousal_mean"] + [f"hse_{e}_mean" for e in
            ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")],
}
DEFAULT_GROUPS = "pose,gaze,emotion,au,geometry,position"
ALL_MODELS = "base,time,lr_now,lr_win,hgb_win,gru,lstm,tcn"
SEQ_MODELS = ("gru", "lstm", "tcn")


# ----------------------------------------------------------------------------------------------- features
SELF_EMOTIONS = {"enjoyment": 9, "hope": 8, "pride": 7, "relief": 6, "anger": 5, "anxiety": 4, "shame": 3,
                 "despair": 2, "boredom": 1}
EXPERTS = ("e1", "e2", "e3", "e4", "e5")
TARGET_STATES = list(SELF_EMOTIONS) + ["positive", "low_attention"] + [f"expert_{e}" for e in EXPERTS] + ["expert_majority"]


def retarget(d, state):
    """Overwrite bored_now / time_to_bored / onset_<H>s IN PLACE for another self-reported state, so the rest of
    the script runs unchanged (the column names keep saying "bored"). Built per second from the emo_self /
    att_self codes in force at each decision time, so switch times are to the second (the boredom columns from
    dipser_dataset.py use the exact report times; on boredom the two agree to within 1 s).
      <emotion>       emo_self is that emotion
      positive        enjoyment, hope, pride or relief
      low_attention   self-rated attention 1 or 2 (of 1-5, 5 = maximum)
      expert_e<i>     boredom as labelled by expert annotator i (from the video, not the student)
      expert_majority boredom by at least half of the experts who rated that second
    """
    if state == "expert_majority":
        E = d[[f"emo_{e}" for e in EXPERTS]]
        raw = E.notna().sum(1).where(lambda n: n > 0)
        on = (E == 1).sum(1) / raw >= 0.5
    elif state.startswith("expert_"):
        raw = d[f"emo_{state[7:]}"]
        on = raw == 1
    elif state == "low_attention":
        raw, on = d.att_self, d.att_self <= 2
    else:
        codes = [9, 8, 7, 6] if state == "positive" else [SELF_EMOTIONS[state]]
        raw, on = d.emo_self, d.emo_self.isin(codes)
    s = np.where(raw.isna(), np.nan, on.astype(float))
    d["bored_now"] = s
    ttb = np.full(len(d), np.nan)
    for _, ii in d.groupby("rec").indices.items():           # rows are consecutive seconds of one recording
        x = s[ii]
        nxt, out = np.nan, np.full(len(ii), np.nan)
        for k in range(len(ii) - 1, -1, -1):                 # time until the next second in the state
            if x[k] == 1:
                nxt = k
            elif x[k] == 0 and np.isfinite(nxt):
                out[k] = nxt - k
        ttb[ii] = out
    d["time_to_bored"] = ttb
    last = d.groupby("rec").sec.transform("max").to_numpy()
    for H in HORIZONS:
        y = np.full(len(d), np.nan)
        free = s == 0
        y[free & (ttb <= H)] = 1
        y[free & ~(ttb <= H) & (d.sec.to_numpy() + H <= last)] = 0
        d[f"onset_{H}s"] = y


def base_features(d, groups, raw, emb_pcs=None, warmup=20, clock=False):
    """One row per second: the chosen feature columns (+ embedding PCs), what every model starts from."""
    cols = [c for g in groups for c in GROUPS[g]]
    B = d[cols if raw else [f"z_{c}" for c in cols]].copy()
    B["seen"] = d.face_frac.fillna(0.0)                     # 0 when the camera had no frame / no face
    if clock:
        B["clock"] = d.sec.astype(float)                    # time into the recording (not z-scored: it only rises)
    if emb_pcs is not None:
        E = pd.DataFrame(emb_pcs, index=d.index, columns=[f"pc{i}" for i in range(emb_pcs.shape[1])])
        if not raw:                                          # same causal per-student z as the other columns
            E = E.groupby(d.rec, group_keys=False).apply(lambda e: causal_z(e, list(e.columns), warmup))
        B = B.join(E)
    return B


def window_features(B, rec):
    """Summaries of each feature over the student's last 30 s, using only the past (trailing windows).

    For every column x, at second k:
      now     x[k]                                   the current second
      m10     mean of x[k-9 .. k]                    recent level, less noisy than one second
      m30     mean of x[k-29 .. k]                   level over the last half minute
      trend   m10 - mean of x[k-29 .. k-10]          rising or falling: last 10 s vs the 20 s before
      sd30    sd of x[k-29 .. k]                     how much it moved (fidgeting, looking around)
    Missing seconds are skipped inside a window (min_periods); a window with too few is empty (-> 0 later).
    """
    g = B.groupby(rec)
    roll = lambda obj, n, mp: obj.rolling(n, min_periods=mp)
    m10 = roll(g, 10, 3).mean().droplevel(0).reindex(B.index)
    m30 = roll(g, 30, 10).mean().droplevel(0).reindex(B.index)
    earlier = roll(g.shift(10).groupby(rec), 20, 5).mean().droplevel(0).reindex(B.index)
    sd30 = roll(g, 30, 10).std().droplevel(0).reindex(B.index)
    parts = {"now": B, "m10": m10, "m30": m30, "trend": m10 - earlier, "sd30": sd30}
    return pd.concat([p.add_suffix(f"__{name}") for name, p in parts.items()], axis=1)


def scaler(X, train_rows):
    """Standardise with training-fold statistics, clip outliers, missing -> 0 (= the training mean)."""
    mu, sd = X.loc[train_rows].mean(), X.loc[train_rows].std()
    sd = sd.where(sd > 1e-9, 1.0)
    return ((X - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy(np.float32)


# ----------------------------------------------------------------------------------------- sequence models
class CausalConv(nn.Module):
    """1-D convolution over time that only looks back: pad on the left, never the right."""
    def __init__(self, c_in, c_out, k, dil):
        super().__init__()
        self.pad, self.conv = (k - 1) * dil, nn.Conv1d(c_in, c_out, k, dilation=dil)

    def forward(self, x):                                    # x: (batch, channels, time)
        return self.conv(F.pad(x, (self.pad, 0)))


class SeqNet(nn.Module):
    """(batch, time, features) -> one logit per target, read from the LAST time step (the decision second)."""
    def __init__(self, kind, n_in, n_out, hidden=32, drop=0.3):
        super().__init__()
        self.kind = kind
        if kind == "tcn":
            # kernel 3, dilations 1, 2, 4, 8: each output sees 1 + 2 * (1+2+4+8) = 31 s of history
            layers, c = [], n_in
            for dil in (1, 2, 4, 8):
                layers += [CausalConv(c, hidden, 3, dil), nn.ReLU(), nn.Dropout(drop)]
                c = hidden
            self.body = nn.Sequential(*layers)
        else:
            self.body = (nn.GRU if kind == "gru" else nn.LSTM)(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hidden, n_out))

    def forward(self, x):
        if self.kind == "tcn":
            h = self.body(x.transpose(1, 2))[:, :, -1]
        else:
            h = self.body(x)[0][:, -1]                       # hidden state after reading the whole window
        return self.head(h)


def seq_index(rec, L):
    """Row i -> the row numbers of its last L seconds (same recording), oldest first; -1 = before the start."""
    pos = rec.groupby(rec).cumcount().to_numpy()             # second number within the recording
    back = np.arange(L - 1, -1, -1)                          # L-1, ..., 1, 0 seconds back
    idx = np.arange(len(rec))[:, None] - back[None, :]
    return np.where(pos[:, None] - back[None, :] >= 0, idx, -1)


def masked_loss(logits, y):
    """Binary cross-entropy per target over the rows where that target is defined, averaged over targets."""
    m = ~torch.isnan(y)
    per = [F.binary_cross_entropy_with_logits(logits[m[:, j], j], y[m[:, j], j])
           for j in range(y.shape[1]) if m[:, j].any()]
    return torch.stack(per).mean()


def train_seq(kind, A, idx, Y, tr, va, seed, epochs=40, patience=6, batch=256):
    """Fit one SeqNet on rows `tr`, keep the epoch with the lowest loss on rows `va` (held-out students)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A = torch.from_numpy(np.vstack([A, np.zeros((1, A.shape[1]), np.float32)]))   # last row = padding (-1)
    Y = torch.from_numpy(Y.astype(np.float32))
    net = SeqNet(kind, A.shape[1], Y.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    get = lambda rows: A[idx[rows]]                          # (rows, L, features)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // batch)):
            opt.zero_grad()
            masked_loss(net(get(b)), Y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = masked_loss(net(get(va)), Y[va]).item()
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, ep + 1


def predict_seq(net, A, idx, rows):
    A = torch.from_numpy(np.vstack([A, np.zeros((1, A.shape[1]), np.float32)]))
    with torch.no_grad():
        return torch.sigmoid(net(A[idx[rows]])).numpy()


# ------------------------------------------------------------------------------------------------ metrics
def fold_mean(y, p, fold, ii=None):
    """AUROC and AUPRC inside each test fold, averaged over folds.

    Not pooled over folds: each fold's model has its own offset (e.g. a fold whose training students were less
    bored predicts lower everywhere), and pooling would rank those offsets instead of the seconds. Pooled, even
    the constant baseline scores ~0.37 instead of 0.5.
    """
    ii = np.arange(len(y)) if ii is None else ii
    r = []
    for f in np.unique(fold[ii]):
        j = ii[fold[ii] == f]
        if 0 < y[j].sum() < len(j):
            r.append((roc_auc_score(y[j], p[j]), average_precision_score(y[j], p[j])))
    return np.mean(r, axis=0) if r else np.full(2, np.nan)   # no fold with both classes (e.g. a resample)


def scores(y, p, student, fold, n_boot, seed=0):
    """Fold-averaged AUROC and AUPRC, 95% CIs from resampling whole students (their seconds are not independent)."""
    auc, ap = fold_mean(y, p, fold)
    rows_of = [np.flatnonzero(student == s) for s in np.unique(student)]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(n_boot):                                 # same resampled students for every model
        ii = np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
        boot.append(fold_mean(y, p, fold, ii))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return dict(auroc=auc, auroc_lo=lo[0], auroc_hi=hi[0], auprc=ap, auprc_lo=lo[1], auprc_hi=hi[1])


def within_student(y, p, student, n_boot, seed=0):
    """AUROC inside each unit's own seconds (pass the recording), averaged over units with both classes; CI over
    units."""
    per = []
    for s in np.unique(student):
        j = student == s
        if 0 < y[j].sum() < j.sum():
            per.append(roc_auc_score(y[j], p[j]) if np.ptp(p[j]) > 0 else 0.5)   # constant -> chance
    per = np.array(per)
    if not len(per):
        return dict(ws_auroc=np.nan, ws_lo=np.nan, ws_hi=np.nan, ws_students=0)
    rng = np.random.default_rng(seed)
    boot = per[rng.integers(0, len(per), (n_boot, len(per)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(ws_auroc=per.mean(), ws_lo=lo, ws_hi=hi, ws_students=len(per))


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dipser/dataset", help="dataset folder, or a comma list to concatenate")
    ap.add_argument("--out", default="results/train")
    ap.add_argument("--tag", default="", help="name for this run's output files (default: from the options)")
    ap.add_argument("--experiment", default="3", help="experiment number, or a comma list to pool, e.g. 2,3")
    ap.add_argument("--test-experiment", type=int, default=0,
                    help="transfer: fit on --experiment rows only, score on this experiment's rows only (see above)")
    ap.add_argument("--clock", action="store_true", help="add time into the recording to every model's features")
    ap.add_argument("--models", default=ALL_MODELS)
    ap.add_argument("--groups", default=DEFAULT_GROUPS, help=f"comma list of {', '.join(GROUPS)}")
    ap.add_argument("--raw", action="store_true", help="raw feature columns instead of per-student z")
    ap.add_argument("--emb", type=int, default=0, help="add this many PCA components of the embedding")
    ap.add_argument("--start", type=int, default=30, help="first second of a recording that is used")
    ap.add_argument("--target", default="boredom", choices=TARGET_STATES,
                    help="self-reported state to detect / forecast (see retarget)")
    ap.add_argument("--shift", type=int, default=0, help="use the label reported this many s later (see above)")
    ap.add_argument("--margin", type=int, default=0, help="unlabelled seconds either side of each switch (see above)")
    ap.add_argument("--band", type=int, default=0, help="unlabelled seconds just past each horizon")
    ap.add_argument("--seq", type=int, default=30, help="seconds of history the sequence models read")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=500, help="student resamples for the CIs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--coef", action="store_true", help="print the largest lr_win weights (fit on all data)")
    a = ap.parse_args()
    models, groups = a.models.split(","), a.groups.split(",")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    # ---- load one experiment, keep recordings in time order
    parts = [Path(p) for p in a.data.split(",")]
    d = pd.concat([pd.read_csv(p / "seconds.csv.gz") for p in parts], ignore_index=True)
    emb = np.concatenate([np.load(p / "seconds_emb.npz")["emb"] for p in parts]) if a.emb else None
    exps = [int(e) for e in a.experiment.split(",")]
    test_e = a.test_experiment
    assert test_e not in exps, "--test-experiment must not be one of the training experiments"
    keep = d.experiment.isin(exps + ([test_e] if test_e else [])).to_numpy()
    d = d[keep].reset_index(drop=True)
    emb = emb[keep].astype(np.float32) if emb is not None else None
    d["rec"] = d.student + "_e" + d.experiment.astype(str)
    assert (d.groupby("rec").sec.diff().dropna() == 1).all(), "rows must be consecutive seconds per recording"
    if a.shift:                                  # label timelines S s earlier: row k gets the codes in force at k + S
        codes = [c for c in (f"{f}_{r}" for f in ("emo", "att") for r in ("self",) + EXPERTS) if c in d]
        d[codes] = d.groupby("rec")[codes].shift(-a.shift)
    if a.target != "boredom" or a.shift:
        retarget(d, a.target)
    if a.margin:                                 # unlabel bored_now near every reported switch
        b = d.bored_now.to_numpy()
        prev = d.groupby("rec").bored_now.shift(1).to_numpy()
        sw = np.flatnonzero(np.isfinite(b) & np.isfinite(prev) & (b != prev))
        near = np.zeros(len(d), bool)
        recs_ = d.rec.to_numpy()
        for k in sw:                                 # the switch happened between rows k-1 and k
            lo_, hi_ = max(0, k - a.margin), min(len(d), k + a.margin)
            near[lo_:hi_] |= recs_[lo_:hi_] == recs_[k]
        d.loc[near, "bored_now"] = np.nan
    if a.band:                                   # unlabel the ambiguous seconds just past each horizon
        for H in HORIZONS:
            amb = (d.time_to_bored > H) & (d.time_to_bored <= H + a.band)
            d.loc[amb, f"onset_{H}s"] = np.nan
    student, recs, exp_of = d.student.to_numpy(), d.rec.to_numpy(), d.experiment.to_numpy()
    used = (d.sec >= a.start).to_numpy()
    print(f"experiment {a.experiment}{f' -> test on {test_e}' if test_e else ''}: {d.student.nunique()} students, {d.rec.nunique()} recordings, {len(d)} seconds "
          f"({used.sum()} from second {a.start} on) | groups {','.join(groups)}"
          f"{' (raw)' if a.raw else ''}{f' + {a.emb} embedding PCs' if a.emb else ''}"
          f"{f' | band {a.band} s' if a.band else ''}{' | + clock' if a.clock else ''}"
          f"{f' | target {a.target}' if a.target != 'boredom' else ''}{f' | labels {a.shift:+d} s' if a.shift else ''}"
          f"{f' | margin {a.margin} s' if a.margin else ''}")
    for t in TARGETS:
        y = d.loc[used, t].dropna()
        print(f"  {t:10s} {len(y):6d} samples, {y.mean():5.1%} positive")

    if test_e and a.folds == 1:                  # transfer, same people: all training-experiment rows -> all test rows
        folds = [(np.flatnonzero(exp_of != test_e), np.flatnonzero(exp_of == test_e))]
    else:
        folds = list(GroupKFold(n_splits=a.folds).split(d, groups=student))
        if test_e:                               # transfer, new people too: test students' training rows are unused
            folds = [(tr[exp_of[tr] != test_e], te[exp_of[te] == test_e]) for tr, te in folds]
    pred = {m: pd.DataFrame(np.nan, index=d.index, columns=TARGETS) for m in models}
    idx = seq_index(d.rec, a.seq)
    t0 = time.time()
    for f, (tr_all, te_all) in enumerate(folds):
        tr_rows = np.intersect1d(tr_all, np.flatnonzero(used))
        te_rows = np.intersect1d(te_all, np.flatnonzero(used))

        # ---- features for this fold (embedding PCA is fit on the training students only)
        pcs = None
        if emb is not None:
            ok = np.isfinite(emb).all(1)
            pca = PCA(a.emb, random_state=a.seed).fit(emb[np.intersect1d(tr_all, np.flatnonzero(ok))])
            pcs = np.full((len(d), a.emb), np.nan, np.float32)
            pcs[ok] = pca.transform(emb[ok])
        B = base_features(d, groups, a.raw, pcs, clock=a.clock)
        Xnow = scaler(B, tr_rows)
        need_win = any(m in models for m in ("lr_win", "hgb_win"))
        Xwin = scaler(window_features(B, d.rec), tr_rows) if need_win else None
        Xtime = scaler(d[["sec"]].astype(float), tr_rows)

        # ---- per-target models: fit on the training rows where that target is defined
        for t in TARGETS:
            known = d[t].notna().to_numpy()
            tr, te = tr_rows[known[tr_rows]], te_rows[known[te_rows]]
            y = d[t].to_numpy()[tr]
            for m in models:
                if m == "base":
                    pred[m].loc[te, t] = y.mean()
                elif m in ("time", "lr_now", "lr_win"):
                    X = {"time": Xtime, "lr_now": Xnow, "lr_win": Xwin}[m]
                    lr = LogisticRegression(C=0.05, max_iter=3000).fit(X[tr], y)
                    pred[m].loc[te, t] = lr.predict_proba(X[te])[:, 1]
                elif m == "hgb_win":
                    hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                         min_samples_leaf=100, l2_regularization=1.0,
                                                         random_state=a.seed).fit(Xwin[tr], y)
                    pred[m].loc[te, t] = hgb.predict_proba(Xwin[te])[:, 1]

        # ---- sequence models: one multitask network per fold; 20% of training students held out to stop
        seq = [m for m in models if m in SEQ_MODELS]
        if seq:
            rng = np.random.default_rng(a.seed + f)
            tr_st = np.unique(student[tr_rows])
            va_st = rng.choice(tr_st, max(1, len(tr_st) // 5), replace=False)
            va = tr_rows[np.isin(student[tr_rows], va_st)]
            fit = tr_rows[~np.isin(student[tr_rows], va_st)]
            Y = d[TARGETS].to_numpy()
            for m in seq:
                net, ep = train_seq(m, Xnow, idx, Y, fit, va, a.seed + f)
                pred[m].loc[te_rows, TARGETS] = predict_seq(net, Xnow, idx, te_rows)
                print(f"    fold {f + 1} {m}: stopped after {ep} epochs")
        print(f"  fold {f + 1}/{a.folds} done ({time.time() - t0:.0f} s)")

    # ---- score the out-of-fold predictions (inside each fold, averaged over folds)
    fold_of = np.zeros(len(d), int)
    for f, (_, te_all) in enumerate(folds):
        fold_of[te_all] = f
    subsets = [("all", np.ones(len(d), bool))] if not test_e else [(str(test_e), exp_of == test_e)]
    if len(exps) > 1 and not test_e:
        subsets += [(str(e), exp_of == e) for e in exps]
    rows = []
    for name, sub in subsets:
        for m in models:
            for t in TARGETS:
                ok = sub & used & d[t].notna().to_numpy()
                y, p = d[t].to_numpy()[ok].astype(int), pred[m][t].to_numpy()[ok]
                rows.append(dict(exp=name, model=m, target=t, n=len(y), pos_rate=y.mean(),
                                 **scores(y, p, student[ok], fold_of[ok], a.boot),
                                 **within_student(y, p, recs[ok], a.boot)))
    S = pd.DataFrame(rows)
    tag = a.tag or (f"e{a.experiment.replace(',', '+')}{f'_to{test_e}' if test_e else ''}{'_samepeople' if test_e and a.folds == 1 else ''}_{'+'.join(groups) if a.groups != DEFAULT_GROUPS else 'default'}"
                    f"{'_raw' if a.raw else ''}{f'_emb{a.emb}' if a.emb else ''}{f'_band{a.band}' if a.band else ''}{'_clock' if a.clock else ''}"
                    f"{f'_shift{a.shift}' if a.shift else ''}{f'_margin{a.margin}' if a.margin else ''}"
                    f"{f'_{a.target}' if a.target != 'boredom' else ''}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / f"scores_{tag}.csv", index=False)
    pd.concat([d[["student", "sec"] + TARGETS]] + [pred[m].add_prefix(f"{m}:") for m in models], axis=1) \
        .to_csv(out / f"preds_{tag}.csv.gz", index=False, float_format="%.4g")

    for name, _ in subsets:
        s = S[S.exp == name]
        if len(subsets) > 1:
            print(f"\n======== scored on experiment {name}")
        for metric in ("auroc", "auprc"):
            print(f"\n{metric.upper()} (95% CI over students), out-of-fold:")
            print(f"  {'model':8s}" + "".join(f"{t:>21s}" for t in TARGETS))
            for m in models:
                r = s[s.model == m].set_index("target")
                print(f"  {m:8s}" + "".join(f"{r.at[t, metric]:7.3f} [{r.at[t, metric + '_lo']:.2f}, "
                                             f"{r.at[t, metric + '_hi']:.2f}]" for t in TARGETS))
        print("\nWITHIN-STUDENT AUROC (each recording's own seconds, averaged over recordings with both classes):")
        print(f"  {'model':8s}" + "".join(f"{t:>21s}" for t in TARGETS))
        print(f"  {'recs':8s}" + "".join(f"{int(s[s.target == t].ws_students.iloc[0]):>21d}" for t in TARGETS))
        for m in models:
            r = s[s.model == m].set_index("target")
            print(f"  {m:8s}" + "".join(f"{r.at[t, 'ws_auroc']:7.3f} [{r.at[t, 'ws_lo']:.2f}, "
                                         f"{r.at[t, 'ws_hi']:.2f}]" for t in TARGETS))
    print(f"\n-> {out}/scores_{tag}.csv, preds_{tag}.csv.gz")

    if a.coef:                                       # what the window model leans on (all data, onset 10 s)
        B = base_features(d, groups, a.raw, clock=a.clock)
        W = window_features(B, d.rec)
        rows_ = np.flatnonzero(used & d.onset_10s.notna().to_numpy())
        X = scaler(W, rows_)
        lr = LogisticRegression(C=0.05, max_iter=3000).fit(X[rows_], d.onset_10s.to_numpy()[rows_])
        c = pd.Series(lr.coef_[0], index=W.columns)
        print("\nlr_win, onset_10s, largest weights (per SD of the feature; + = more likely to become bored):")
        for k, v in c.reindex(c.abs().sort_values(ascending=False).index)[:15].items():
            print(f"  {k:32s} {v:+.3f}")


if __name__ == "__main__":
    main()
