"""Perception module: face affect + generic hand primitives -> one report per window, for an LLM to act on.

Layer 1, the same in every activity (what the cameras see):
  affect   boredom and enjoyment probabilities from the desk/close camera's face (our OpenFace 3.0 + head pose
           features, each relative to the student's own past: causal z-scores, so no calibration per person).
           Model: logistic regression on the current second (lr_now in dipser_train.py), the model that carried
           over to an unseen activity (boredom AUC 0.61 on exp8 when trained on exp2+3); the report averages it
           over the window, which is what makes it usable.
  hands    from our desk-camera body pose (extract_pose.py), per second, then summarised over the window:
             in_view        share of seconds with at least one wrist visible
             at_face        share of seconds with a wrist within 1 shoulder width of the nose
             at_face_still  longest run (s) of a still hand at the face (chin / cheek / mouth rest)
             active         share of the seconds with a visible wrist in which the wrists move faster than the
                            threshold fitted on the hand labels (working vs idle)
             speed          median wrist speed, shoulder widths per second
           Deliberately neutral words: "still", not "idle"; what it means depends on the activity.

Layer 2, depends on the activity (given by the robot's plan, --setting, not perceived): CUES says which hand
primitive counts as evidence in which setting, with the DIPSER result behind it. Everything else goes in
"context": the LLM sees it but should not act on it alone. A new activity starts with no hand evidence;
`evaluate` tests the cues there and prints the numbers to add to CUES.

  python src/perceive.py train --experiments 2,3,8                 # -> data/models/perceive.joblib
  python src/perceive.py run --rec DIPSEER/group_01/experiment_03/subject_04 --setting lecture
  python src/perceive.py evaluate --include experiment_04          # a new activity: scores + hand-cue tests

Inputs per recording (the usual pipeline): extract_features.py, extract_pose.py, dipser_align.py ->
data/dipser/aligned/<rec>/frames.csv.gz and data/dipser/features/<rec>/pose.npz. Self-reports (extras.tar.gz)
are only needed by `evaluate`.
"""
import argparse, json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dipser
from dipser_dataset import per_second, causal_z, label_events, targets

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# the face feature groups of dipser_train.py's default model (kept here so this file does not import torch)
EMOTIONS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "anger", "contempt"]
FACE_COLS = (["head_pitch_mean", "head_yaw_mean", "head_roll_mean", "head_pitch_sd", "head_yaw_sd", "head_roll_sd",
              "head_speed"]
             + ["gaze_yaw_mean", "gaze_pitch_mean", "gaze_yaw_sd", "gaze_pitch_sd"]
             + [f"emo_{e}_mean" for e in EMOTIONS] + [f"au_{i}_mean" for i in range(8)]
             + ["eye_open_mean", "eye_open_sd", "eye_open_min", "mouth_open_mean", "mouth_open_sd",
                "brow_raise_mean", "brow_raise_sd", "brow_gap_mean"]
             + ["face_x_mean", "face_y_mean", "face_size_mean"])
AFFECTS = {"boredom": 1, "enjoyment": 9}             # self-report emotion codes
WARMUP, START = 20, 30                                # z-scores need 20 s of the student's past; train from 30 s
NOSE, SH_L, SH_R, WR_L, WR_R = 0, 11, 12, 15, 16
AT_FACE, STILL_SD, VISIBLE = 1.0, 0.1, 0.5
MIN_HAND_S = 3                                        # seconds with a visible wrist before "active" is reported

# what each hand primitive means, per setting: only cue/setting pairs DIPSER supports
CUES = {
    "lecture": {
        "at_face_still": ("disengagement", "still hand at face >= 3 s: +10 pts self-reported boredom, 74% of "
                                           "students, p = .002; also less enjoyment (DIPSER exp3)"),
    },
    "discussion": {
        "hands_still": ("less enjoyment (tentative)", "still hands: less enjoyment for 66% of students, p = .03 "
                                                      "(DIPSER exp2; 1 of 36 tests, treat as a hint)"),
    },
    "hands_on": {
        "active": ("working vs not working", "hands active vs still: AUC 0.73 against hand labels (DIPSER exp8, "
                                             "desk + room camera; desk alone ~0.63)"),
        "at_face": ("handling materials, NOT disengagement", "hand near face: no link to boredom, fewer "
                                                             "low-attention moments (DIPSER exp8)"),
    },
}
AFFECT_NOTE = {"boredom": "face model, AUC ~0.61 for new students in an unseen activity (0.57-0.64 in-setting)",
               "enjoyment": "face model, AUC ~0.69 in-setting, ~0.56 (0.61 within-student) in an unseen activity"}


# ------------------------------------------------------------------------------------------- per second
def load_rec(rec, root):
    fr = pd.read_csv(root / "aligned" / rec / "frames.csv.gz")
    if not len(fr):
        raise ValueError("no aligned frames")
    return fr


def face_seconds(fr):
    """Per-second face features, z-scored against the student's own past (exactly as dipser_dataset.py)."""
    sec = per_second(fr)
    zcols = [c for c in sec if c not in ("n_frames", "face_frac", "body_frac")]
    sec = sec.join(causal_z(sec, zcols, WARMUP))
    X = sec[[f"z_{c}" for c in FACE_COLS]].copy()
    X["seen"] = sec.face_frac.fillna(0.0)
    return sec, X


def hand_seconds(fr, rec, root):
    """Per-second hand primitives from our desk pose. Empty (NaN) where there is no pose."""
    n_sec = int(fr.t.iloc[-1]) + 1
    out = pd.DataFrame(index=pd.RangeIndex(n_sec, name="sec"))
    cols = ["in_view", "at_face", "still_at_face", "hands_still", "speed"]
    if "hand_face" not in fr:
        return out.assign(**{c: np.nan for c in cols})
    k = fr.t.astype(int)
    body = fr.body_detected == 1
    out["in_view"] = (fr.hands_visible > 0).where(body).groupby(k).mean()
    # the definitions behind the DIPSER results: per-second mean / sd of the nose-to-nearer-wrist distance over
    # the frames with a pose (no visible wrist counts as the cap, 3 shoulder widths)
    hf = fr.hand_face.where(body)
    m, sd = hf.groupby(k).mean().reindex(out.index), hf.groupby(k).std().reindex(out.index).fillna(0)
    out["at_face"] = (m < AT_FACE).astype(float).where(m.notna())
    out["still_at_face"] = ((m < AT_FACE) & (sd < STILL_SD)).astype(float).where(m.notna())
    out["hands_still"] = (sd < 0.05).astype(float).where(m.notna())
    # wrist speed (shoulder widths / s) between consecutive frames, from the keypoints
    pz = root / "features" / rec / "pose.npz"
    out["speed"] = np.nan
    if pz.exists():
        z = np.load(pz)
        kp = pd.DataFrame({"frame_idx": z["frame_idx"]}).join(
            pd.DataFrame(z["keypoints"].astype(np.float32).reshape(len(z["frame_idx"]), -1)))
        m = fr[["frame_idx", "t"]].merge(kp, on="frame_idx", how="left")
        P = m.drop(columns=["frame_idx", "t"]).to_numpy().reshape(len(m), 33, 4)
        sw = np.linalg.norm(P[:, SH_L, :2] - P[:, SH_R, :2], axis=1)
        mid = (P[:, SH_L, :2] + P[:, SH_R, :2]) / 2
        dt = np.diff(m.t.to_numpy())
        sp = []
        for w in (WR_L, WR_R):
            pos = (P[:, w, :2] - mid) / sw[:, None]
            v = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.where(dt > 0, dt, np.nan)
            ok = (P[1:, w, 3] > VISIBLE) & (P[:-1, w, 3] > VISIBLE) & (dt > 0) & (dt <= 0.6)
            sp.append(np.where(ok, v, np.nan))
        s = np.fmax(sp[0], sp[1])                            # the more active hand
        out["speed"] = pd.Series(s, index=m.index[1:]).groupby(k.iloc[1:].to_numpy()).median()
    return out


# ------------------------------------------------------------------------------------------- the model
def train_rows(data, experiments):
    d = pd.read_csv(data / "seconds.csv.gz")
    d = d[d.experiment.isin(experiments) & (d.sec >= START) & d.emo_self.notna()].reset_index(drop=True)
    X = d[[f"z_{c}" for c in FACE_COLS]].copy()
    X["seen"] = d.face_frac.fillna(0.0)
    return d, X


def scale(X, mu, sd):
    return ((X - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy(np.float32)


def hand_threshold(path):
    """Wrist speed that best separates the labelled working / idle moments (Youden), from the desk pilot."""
    if not path.exists():
        return 1.2, "default (no desk_primitives.csv)"
    from sklearn.metrics import roc_curve
    p = pd.read_csv(path)
    p = p[p.hands.isin(["working", "idle"]) & p.act_speed.notna()]
    fpr, tpr, thr = roc_curve(p.hands == "working", p.act_speed)
    j = int(np.argmax(tpr - fpr))
    return float(thr[j]), f"Youden on {len(p)} labelled moments (tpr {tpr[j]:.2f}, fpr {fpr[j]:.2f})"


def cmd_train(a):
    from sklearn.linear_model import LogisticRegression
    import joblib
    exps = [int(e) for e in a.experiments.split(",")]
    d, X = train_rows(Path(a.data), exps)
    mu, sd = X.mean(), X.std()
    sd = sd.where(sd > 1e-9, 1.0)
    Xs = scale(X, mu, sd)
    models = {}
    for name, code in AFFECTS.items():
        y = (d.emo_self == code).astype(int)
        models[name] = LogisticRegression(C=0.05, max_iter=3000).fit(Xs, y)
        print(f"{name:10s} trained on {len(y)} seconds, {d.student.nunique()} students, experiments {exps}, "
              f"{y.mean():.1%} positive")
    thr, how = hand_threshold(Path(a.hand_labels))
    print(f"hands active above {thr:.2f} shoulder widths/s ({how})")
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(cols=list(X.columns), mu=mu, sd=sd, models=models, experiments=exps, hand_thr=thr,
                     base_rate={n: float((d.emo_self == c).mean()) for n, c in AFFECTS.items()}), a.model)
    print(f"-> {a.model}")


def perceive(rec, root, M):
    """One recording -> per-second table: affect probabilities + hand primitives (+ self-report if present)."""
    fr = load_rec(rec, root)
    sec, X = face_seconds(fr)
    Xs = scale(X[M["cols"]], M["mu"], M["sd"])
    out = pd.DataFrame(index=sec.index)
    out["face_seen"] = sec.face_frac
    out["warming_up"] = sec[f"z_{FACE_COLS[0]}"].isna()
    for name, lr in M["models"].items():
        out[f"p_{name}"] = lr.predict_proba(Xs)[:, 1]
    out = out.join(hand_seconds(fr, rec, root))
    out["active"] = (out.speed > M["hand_thr"]).astype(float).where(out.speed.notna())
    extras = root / "videos" / rec / "extras.tar.gz"
    if extras.exists():                                    # self-report, for evaluate only
        tg = targets(label_events(extras), fr.clock.iloc[0], len(out))
        if "emo_self" in tg:
            for name, code in AFFECTS.items():
                out[f"self_{name}"] = np.where(tg.emo_self.isna(), np.nan, (tg.emo_self == code).astype(float))
    return out


def longest_run(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v == 1 else 0
        best = max(best, cur)
    return best


def window_report(S, t_end, window, setting, student):
    """The message for the LLM at time t_end (s into the session), from the last `window` seconds only."""
    w = S.loc[max(0, t_end - window):t_end - 1]
    affect = {n: round(float(w[f"p_{n}"].mean()), 3) for n in AFFECTS}
    past = S.loc[:t_end - 1]
    for n in AFFECTS:                                       # vs this student's own running level so far
        mu, sd = past[f"p_{n}"].mean(), past[f"p_{n}"].std()
        affect[f"{n}_vs_own"] = round(float((affect[n] - mu) / sd), 2) if sd and sd > 1e-6 else 0.0
    hands = dict(in_view=w.in_view.mean(), at_face=w.at_face.mean(),
                 at_face_still_s=longest_run(w.still_at_face.fillna(0).to_numpy()),
                 # movement only from enough seconds with a visible wrist; otherwise unknown, not "still"
                 active=w.active.mean() if w.active.notna().sum() >= MIN_HAND_S else np.nan,
                 speed=w.speed.median() if w.speed.notna().sum() >= MIN_HAND_S else np.nan,
                 # as validated on exp2: hand-to-face distance not changing, which includes hands out of view
                 hands_still=w.hands_still.mean())
    hands = {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in hands.items()}
    evidence, context = [], []
    for n in AFFECTS:
        evidence.append(dict(cue=n, value=affect[n], vs_own=affect[f"{n}_vs_own"], basis=AFFECT_NOTE[n]))
    rules = CUES.get(setting, {})
    hand_vals = {"at_face_still": hands["at_face_still_s"], "hands_still": hands["hands_still"],
                 "active": hands["active"], "at_face": hands["at_face"]}
    for cue, val in hand_vals.items():
        if cue in rules and val is not None:
            evidence.append(dict(cue=cue, value=val, means=rules[cue][0], basis=rules[cue][1]))
        else:
            context.append(dict(cue=cue, value=val, means="not validated in this setting" if setting in CUES
                                else "unknown setting: no hand cue is validated"))
    return dict(student=student, t_end=int(t_end), window_s=window, setting=setting,
                warming_up=bool(w.warming_up.all()),
                quality=dict(face_seen=round(float(w.face_seen.mean()), 2),
                             hands_in_view=hands["in_view"]),
                affect=affect, hands=hands, evidence=evidence, context=context)


def cmd_run(a):
    import joblib
    M = joblib.load(a.model)
    root = Path(a.data)
    S = perceive(Path(a.rec), root, M)
    g, e, s = map(int, dipser.REC_RE.search(a.rec).groups())
    if e in M["experiments"]:
        print(f"note: experiment {e} was in the model's training data (in-sample)", file=sys.stderr)
    reps = [window_report(S, t, a.window, a.setting, f"g{g}s{s}")
            for t in range(a.window, len(S) + 1, a.step)]
    out = Path(a.out) if a.out else None
    text = "\n".join(json.dumps(r) for r in reps)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
        print(f"{len(reps)} reports -> {out}")
    else:
        print(json.dumps(reps[len(reps) // 2], indent=1))
        print(f"... ({len(reps)} reports; --out FILE writes them all as JSON lines)")


# ------------------------------------------------------------------------------------------- evaluate
def cmd_evaluate(a):
    import joblib
    from sklearn.metrics import roc_auc_score
    from scipy.stats import wilcoxon
    M = joblib.load(a.model)
    root = Path(a.data)
    recs = sorted(p.parent.relative_to(root / "aligned") for p in (root / "aligned").glob("**/frames.csv.gz")
                  if a.include in p.as_posix() and "subject_" in p.as_posix())
    exps = {int(dipser.REC_RE.search(r.as_posix()).group(2)) for r in recs}
    print(f"{len(recs)} recordings | model trained on experiments {M['experiments']}"
          f"{' | IN-SAMPLE: ' + str(sorted(exps & set(M['experiments']))) if exps & set(M['experiments']) else ''}")
    parts = []
    for r in recs:
        try:
            S = perceive(r, root, M)
        except Exception as ex:
            print(f"  {r}: FAILED {type(ex).__name__}: {ex}")
            continue
        g, e, s = map(int, dipser.REC_RE.search(r.as_posix()).groups())
        S = S.assign(student=f"g{g}s{s}", experiment=e).reset_index()
        for n in AFFECTS:                                     # window-smoothed probability (trailing, causal)
            S[f"w_{n}"] = S[f"p_{n}"].rolling(a.window, min_periods=1).mean()
        parts.append(S)
    D = pd.concat(parts, ignore_index=True)
    D = D[D.sec >= START]
    D.to_csv(Path(a.save), index=False) if a.save else None

    def boot(y, p, st, n=300, seed=0):
        rng, S_ = np.random.default_rng(seed), np.unique(st)
        ix = {s_: np.flatnonzero(st == s_) for s_ in S_}
        v = []
        for _ in range(n):
            r = np.concatenate([ix[s_] for s_ in rng.choice(S_, len(S_))])
            if 0 < y[r].mean() < 1:
                v.append(roc_auc_score(y[r], p[r]))
        return np.percentile(v, [2.5, 97.5])

    print("\nAFFECT vs self-report (AUROC [95% CI over students]; within-student = mean over recordings with both)")
    for n in AFFECTS:
        if f"self_{n}" not in D:
            continue
        x = D[D[f"self_{n}"].notna()]
        y, st = x[f"self_{n}"].to_numpy().astype(int), x.student.to_numpy()
        print(f"  {n:10s} {y.mean():5.1%} of {len(y)} s reported")
        for col, lab in ((f"p_{n}", "per second"), (f"w_{n}", f"{a.window} s window")):
            p = x[col].to_numpy()
            lo, hi = boot(y, p, st)
            ws = [roc_auc_score(g_[f"self_{n}"], g_[col]) for _, g_ in x.groupby("student")
                  if 0 < g_[f"self_{n}"].mean() < 1]
            print(f"    {lab:12s} AUROC {roc_auc_score(y, p):.3f} [{lo:.2f}, {hi:.2f}] | within-student "
                  f"{np.mean(ws):.3f} ({np.mean(np.array(ws) > .5):.0%} of {len(ws)} recordings > 0.5)")

    print("\nHAND CUES in this activity (within-student: affect rate with the cue minus without; + = more)")
    D["at_face_any"] = D.at_face
    D["face_rest_3s"] = (D.groupby("student").still_at_face.transform(
        lambda s_: s_.fillna(0).rolling(5, min_periods=1).sum()) >= 3).astype(float).where(D.at_face.notna())
    for n in AFFECTS:
        if f"self_{n}" not in D:
            continue
        for cue in ("at_face_any", "face_rest_3s", "hands_still", "active"):
            x = D[D[cue].notna() & D[f"self_{n}"].notna()]
            G = x.groupby("student").filter(lambda s_: s_[cue].sum() >= 5 and (1 - s_[cue]).sum() >= 5
                                            and 0 < s_[f"self_{n}"].mean() < 1)
            if G.student.nunique() < 6:
                print(f"  {n:10s} {cue:13s} too few students with both")
                continue
            diff = G.groupby("student").apply(lambda s_: s_.loc[s_[cue] == 1, f"self_{n}"].mean()
                                              - s_.loc[s_[cue] == 0, f"self_{n}"].mean())
            print(f"  {n:10s} {cue:13s} {x[cue].mean():5.1%} of s | median {diff.median():+.2f}, "
                  f"{np.mean(diff > 0):.0%} of {len(diff)} students +, p = {wilcoxon(diff).pvalue:.3f}")
    print("\n(Add a hand cue to CUES for this activity only if it holds here; ~1 in 20 tests is p < .05 by chance.)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="fit the boredom / enjoyment face models")
    t.add_argument("--data", default="data/dipser/dataset_all", help="dipser_dataset.py output")
    t.add_argument("--experiments", default="2,3,8")
    t.add_argument("--hand-labels", default="data/dipser/activity/pilot/desk_primitives.csv")
    t.add_argument("--model", default="data/models/perceive.joblib")
    r = sub.add_parser("run", help="reports for one recording")
    r.add_argument("--rec", required=True, help="e.g. DIPSEER/group_01/experiment_03/subject_04")
    r.add_argument("--setting", default="unknown", choices=sorted(CUES) + ["unknown"])
    r.add_argument("--window", type=int, default=20, help="seconds summarised per report")
    r.add_argument("--step", type=int, default=10, help="seconds between reports")
    r.add_argument("--out", default="", help="write every report as JSON lines")
    e = sub.add_parser("evaluate", help="score a set of recordings against their self-reports")
    e.add_argument("--include", required=True, help="e.g. experiment_04")
    e.add_argument("--window", type=int, default=20)
    e.add_argument("--save", default="", help="also write the per-second table (csv)")
    for p in (r, e):
        p.add_argument("--data", default="data/dipser", help="folder with aligned/, features/, videos/")
        p.add_argument("--model", default="data/models/perceive.joblib")
    a = ap.parse_args()
    {"train": cmd_train, "run": cmd_run, "evaluate": cmd_evaluate}[a.command](a)


if __name__ == "__main__":
    main()
