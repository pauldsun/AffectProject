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
  python src/perceive.py video me.mov --setting lecture             # any video -> reports + annotated.mp4
  python src/perceive.py live --setting lecture [--device cuda]     # webcam, report on screen every second
  python src/perceive.py video s1.mp4 --setting lecture --selfreport s1.selfreport.csv   # vs your own reports
                                                                    # (record_session.py records both)

video / live run our own extractors frame by frame (FrameProcessor: OpenFace 3.0 face + MediaPipe pose, frames
shrunk to 640 wide like the DIPSER desk cameras). The face landmark model is CPU-only on a Mac, so live runs at
~4.4 fps there (DIPSER desk cameras: ~5-9 fps); --device cuda puts all face models on the GPU. Affect needs
WARMUP s of the person's own baseline before it means anything, and its level is calibrated to DIPSER's
classrooms: read the change against your own baseline (vs_own), not the raw probability.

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


def dipser_keypoints(fr, rec, root):
    """features/<rec>/pose.npz (extract_pose.py) -> (len(fr), 33, 4) keypoints in fr's row order, or None."""
    pz = root / "features" / rec / "pose.npz"
    if not pz.exists():
        return None
    z = np.load(pz)
    kp = pd.DataFrame({"frame_idx": z["frame_idx"]}).join(
        pd.DataFrame(z["keypoints"].astype(np.float32).reshape(len(z["frame_idx"]), -1)))
    m = fr[["frame_idx"]].merge(kp, on="frame_idx", how="left")
    return m.drop(columns=["frame_idx"]).to_numpy(np.float32).reshape(len(m), 33, 4)


def hand_seconds(fr, P):
    """Per-second hand primitives from our desk pose (P: keypoints per frame row, or None). NaN without pose."""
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
    out["speed"] = np.nan
    if P is not None and len(P) > 1:
        sw = np.linalg.norm(P[:, SH_L, :2] - P[:, SH_R, :2], axis=1)
        mid = (P[:, SH_L, :2] + P[:, SH_R, :2]) / 2
        dt = np.diff(fr.t.to_numpy())
        sp = []
        for w in (WR_L, WR_R):
            pos = (P[:, w, :2] - mid) / sw[:, None]
            v = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.where(dt > 0, dt, np.nan)
            ok = (P[1:, w, 3] > VISIBLE) & (P[:-1, w, 3] > VISIBLE) & (dt > 0) & (dt <= 0.6)
            sp.append(np.where(ok, v, np.nan))
        s = np.fmax(sp[0], sp[1])                            # the more active hand
        out["speed"] = pd.Series(s).groupby(k.iloc[1:].to_numpy()).median()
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
    """One DIPSER recording -> per-second table: affect + hand primitives (+ self-report if present)."""
    fr = load_rec(rec, root)
    out = score(fr, dipser_keypoints(fr, rec, root), M)
    extras = root / "videos" / rec / "extras.tar.gz"
    if extras.exists():                                    # self-report, for evaluate only
        tg = targets(label_events(extras), fr.clock.iloc[0], len(out))
        if "emo_self" in tg:
            for name, code in AFFECTS.items():
                out[f"self_{name}"] = np.where(tg.emo_self.isna(), np.nan, (tg.emo_self == code).astype(float))
    return out


def score(fr, P, M):
    """Frame rows (face + body columns, t in s from the start) + keypoints -> per-second affect and hands."""
    sec, X = face_seconds(fr)
    Xs = scale(X[M["cols"]], M["mu"], M["sd"])
    out = pd.DataFrame(index=sec.index)
    out["face_seen"] = sec.face_frac
    out["warming_up"] = sec[f"z_{FACE_COLS[0]}"].isna()
    for name, lr in M["models"].items():
        out[f"p_{name}"] = lr.predict_proba(Xs)[:, 1]
    out = out.join(hand_seconds(fr, P))
    out["active"] = (out.speed > M["hand_thr"]).astype(float).where(out.speed.notna())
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


# ------------------------------------------------------------------------------- your own self-report
SELF_WORDS = {"bored": "boredom", "enjoying": "enjoyment"}  # record_session.py state -> the affect it labels
SELF_KEYS = {ord("b"): "bored", ord("e"): "enjoying", ord("n"): "neutral"}


def state_at(log, t, source=("press", "probe", "retro")):
    """The last reported state at or before t (s), or None."""
    L = log[log.source.isin(source) & (log.t <= t)]
    return L.state.iloc[-1] if len(L) else None


PROBE_GAP, PROBE_WIN, PROBE_MASK = 4, 10, 10    # probe scoring: the 10 s ending 4 s before the prompt (Bosch &
                                               # D'Mello 2021); per-second scores drop the 10 s after a prompt


def probe_table(log):
    """Each probe answer (source=probe) with the prompt it answered (source=prompt; older logs: the answer time)."""
    P = log[log.source == "probe"][["t", "state"]].rename(columns={"t": "t_answer"}).sort_values("t_answer")
    prompts = np.sort(log.t[log.source == "prompt"].to_numpy())
    i = np.searchsorted(prompts, P.t_answer.to_numpy(), side="right") - 1
    P["t_prompt"] = np.where(i >= 0, prompts[np.maximum(i, 0)] if len(prompts) else 0, P.t_answer)
    return P.reset_index(drop=True)


def attach_selfreport(S, log):
    """Self-report change points (record_session.py: t, state, source) -> per-second columns: the state in force
    at the END of each second (the decision time, as for DIPSER), self_<affect> 1/0, the phase marker in force,
    self_press (a key was pressed in that second: the hand went to the keyboard, so hand cues there are not
    behaviour) and after_probe (within PROBE_MASK s after a probe prompt: the beep itself may re-engage you)."""
    S = S.copy()
    t_dec = S.index.to_numpy() + 1.0
    for col, src in (("self_state", ("press", "probe", "retro")), ("phase", ("phase",))):
        L = log[log.source.isin(src)].sort_values("t", kind="stable")
        i = np.searchsorted(L.t.to_numpy(), t_dec, side="right") - 1
        S[col] = pd.Series(L.state.to_numpy()[np.maximum(i, 0)] if len(L) else None, index=S.index).where(i >= 0)
    for word, name in SELF_WORDS.items():
        S[f"self_{name}"] = (S.self_state == word).astype(float).where(S.self_state.notna())
    keys = log.t[log.source.isin(("press", "probe", "phase", "retro"))]
    S["self_press"] = S.index.isin(np.floor(keys).astype(int)).astype(float)
    after = np.zeros(len(S), bool)
    for tp in log.t[log.source == "prompt"]:           # seconds k whose decision time k+1 is in (tp, tp + MASK]
        after |= (t_dec > tp) & (t_dec <= tp + PROBE_MASK)
    S["after_probe"] = after.astype(float)
    return S


def selfreport_summary(S, window, log=None):
    """How the model's per-second and window-averaged estimates line up with your own reports."""
    from sklearn.metrics import roc_auc_score
    S = S.copy()
    for n in AFFECTS:                                       # trailing mean, as the report uses
        S[f"w_{n}"] = S[f"p_{n}"].rolling(window, min_periods=1).mean()
    keep = ~S.warming_up & S.self_state.notna()
    masked = int((keep & (S.after_probe > 0)).sum()) if "after_probe" in S else 0
    X = S[keep & ~(S.after_probe > 0)] if "after_probe" in S else S[keep]
    print(f"\nyour self-report vs the model, per second ({len(X)} s after warm-up with a report"
          + (f"; {masked} s just after a probe left out" if masked else "") + "):")
    for n in AFFECTS:
        y = X[f"self_{n}"]
        if min(y.sum(), (1 - y).sum()) >= 30:                # fewer seconds on one side: an AUROC means little
            print(f"  {n:9s} reported {y.mean():4.0%} of s | AUROC per second {roc_auc_score(y, X[f'p_{n}']):.2f}, "
                  f"{window} s mean {roc_auc_score(y, X[f'w_{n}']):.2f}   (DIPSER, new activity, within-student: "
                  f"{'0.61' if n == 'boredom' else '0.71'})")
        else:
            print(f"  {n:9s} reported {y.mean():4.0%} of s: needs >= 30 s both reported and not reported to score")
    cols = [f"w_{n}" for n in AFFECTS] + ["at_face", "in_view"]
    for by in ("self_state", "phase"):
        if X[by].notna().any():
            print(f"\nmean by {by} ({window} s averages; hands = share of seconds):")
            print(X.groupby(by, sort=False)[cols].mean().assign(seconds=X.groupby(by, sort=False).size())
                  .round(2).to_string())
    P = probe_table(log) if log is not None else []
    if len(P):
        t_dec = S.index.to_numpy() + 1.0
        rows = []
        for r in P.itertuples():                         # model output over [prompt - GAP - WIN, prompt - GAP)
            m = (t_dec > r.t_prompt - PROBE_GAP - PROBE_WIN) & (t_dec <= r.t_prompt - PROBE_GAP) & ~S.warming_up
            rows.append(dict(t_prompt=r.t_prompt, answered_after=r.t_answer - r.t_prompt, you=r.state,
                             **{n: S.loc[m, f"p_{n}"].mean() if m.any() else np.nan for n in AFFECTS}))
        R = pd.DataFrame(rows)
        print(f"\nprobes: the model's mean over the {PROBE_WIN} s ending {PROBE_GAP} s before each prompt "
              f"(nan = warm-up):")
        print(R.round(2).to_string(index=False))
        for n in AFFECTS:
            y = (R.you == {v: k for k, v in SELF_WORDS.items()}[n]).astype(int)[R[n].notna()]
            if y.nunique() == 2:
                print(f"  {n:9s} {int(y.sum())}/{len(y)} probes yes | AUROC {roc_auc_score(y, R[n].dropna()):.2f}"
                      + ("  (few probes: read the table, not this number)" if min(y.sum(), len(y) - y.sum()) < 5
                         else ""))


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


# ------------------------------------------------------------------------------------- any video / webcam
class FrameProcessor:
    """Our two extractors on one BGR frame: OpenFace 3.0 face features (features.py) + MediaPipe pose of the
    same person (extract_pose.py / body.py). The same code paths as the DIPSER pipeline, one frame at a time."""

    def __init__(self, device, pose_model="data/models/pose_landmarker_full.task", max_poses=2, max_width=640):
        import urllib.request
        from features import FeatureExtractor
        from extract_pose import landmarker, MODEL_URL
        if not Path(pose_model).exists():                     # same model file extract_pose.py uses
            Path(pose_model).parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {MODEL_URL}")
            urllib.request.urlretrieve(MODEL_URL, pose_model)
        self.face = FeatureExtractor(device)
        self.pose = landmarker(Path(pose_model), max_poses)
        self.n, self.last_ms, self.max_width = 0, -1, max_width
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(1)                     # pose runs while the face models run

    def step(self, frame, t):
        """-> (row dict for the frame table, keypoints (33, 4) or NaN, face box or None)."""
        import cv2, mediapipe as mp
        from body import body_features, empty_body, pick_person
        scale = 1.0
        if self.max_width and frame.shape[1] > self.max_width:  # DIPSER desk cameras are 640 wide; features
            scale = self.max_width / frame.shape[1]           # are relative to the image, so this only saves time
            frame = cv2.resize(frame, (self.max_width, int(round(frame.shape[0] * scale))))
        h, w = frame.shape[:2]
        ms = max(int(t * 1000), self.last_ms + 1)             # MediaPipe VIDEO mode needs rising timestamps
        self.last_ms = ms
        job = self.pool.submit(self.pose.detect_for_video,
                               mp.Image(image_format=mp.ImageFormat.SRGB,
                                        data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ms)
        r = self.face.process(frame)
        res = job.result()
        poses = [np.array([[p.x, p.y, p.z, p.visibility] for p in pl], np.float32) for pl in res.pose_landmarks]
        f = r.features
        face = ((f["face_x"] * w, f["face_y"] * h, f["face_size"] * w) if f["face_detected"] == 1 else None)
        j = pick_person(poses, w, h, face)
        body = body_features(poses[j], w, h, len(poses)) if j is not None else empty_body(len(poses))
        kp = poses[j] if j is not None else np.full((33, 4), np.nan, np.float32)
        row = {"frame_idx": self.n, "t": t, "clock": t, **f, **body}
        self.n += 1
        self.last_face = dict(lm=None if r.landmarks is None else r.landmarks / scale, f=f)
        return row, kp, (None if r.box is None else r.box / scale)   # box in the caller's frame pixels


class Session:
    """The growing frame table of one person + the latest report, recomputed once per second."""

    def __init__(self, M, setting, window):
        self.M, self.setting, self.window = M, setting, window
        self.rows, self.kps, self.S, self.report = [], [], None, None

    def add(self, row, kp):
        self.rows.append(row)
        self.kps.append(kp)

    def update(self, t_end):
        fr = pd.DataFrame(self.rows)
        if len(fr) < 2 or t_end < 1:
            return None
        self.S = score(fr, np.stack(self.kps), self.M)
        self.report = window_report(self.S, min(t_end, len(self.S)), self.window, self.setting, "you")
        return self.report

    def save(self, out):
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(out / "frames.csv", index=False, float_format="%.5g")
        if self.S is not None:
            self.S.to_csv(out / "seconds.csv", float_format="%.4g")
            n = len(self.S)
            reps = [window_report(self.S, t, self.window, self.setting, "you") for t in range(1, n + 1)]
            (out / "reports.jsonl").write_text("\n".join(json.dumps(r) for r in reps) + "\n")
        print(f"-> {out}/frames.csv, seconds.csv, reports.jsonl")


def draw_gaze(frame, face, s):
    """Eye gaze (magenta, from each pupil) and head direction (cyan, from the nose tip), plus the angles.
    The model's two gaze outputs are stored as gaze_yaw, gaze_pitch (features.py), but a live test (head still,
    eyes left / right / up / down) showed the SECOND one is the horizontal angle and the first the vertical one,
    so they are swapped here: horizontal h = gaze_pitch column, vertical v = gaze_yaw column. Arrow: OpenFace's
    gazeto3d convention (demo2.py), x = -cos(v) sin(h), y = -sin(v). Signs still to be checked live.
    Head: +yaw = face turned toward image left, +pitch = face tilted down (features.head_pose)."""
    import cv2
    lm, f = face["lm"], face["f"]
    if lm is None or f.get("face_detected") != 1:
        return ["gaze: no face"]
    iod = np.linalg.norm(lm[96] - lm[97])                    # WFLW 98-point: 96 / 97 = pupils, 54 = nose tip
    L = 2.0 * iod
    gh, gv = f["gaze_pitch"], f["gaze_yaw"]                   # radians; swapped, see above
    d = np.array([-np.cos(gv) * np.sin(gh), -np.sin(gv)]) * L
    for i in (96, 97):
        a = tuple(lm[i].astype(int))
        cv2.arrowedLine(frame, a, tuple((lm[i] + d).astype(int)), (255, 0, 255), int(2 * s), tipLength=0.25)
    hy, hp = np.radians(f["head_yaw"]), np.radians(f["head_pitch"])
    hd = np.array([-np.sin(hy) * np.cos(hp), np.sin(hp)]) * L
    cv2.arrowedLine(frame, tuple(lm[54].astype(int)), tuple((lm[54] + hd).astype(int)), (255, 255, 0),
                    int(2 * s), tipLength=0.25)
    for i in (96, 97):
        cv2.circle(frame, tuple(lm[i].astype(int)), int(3 * s), (255, 0, 255), -1)
    return [f"eye gaze  horiz {np.degrees(gh):+5.1f}  vert {np.degrees(gv):+5.1f} deg (magenta)",
            f"head      yaw {f['head_yaw']:+5.1f}  pitch {f['head_pitch']:+5.1f} deg (cyan)",
            f"eyes open {f['eye_open']:.2f} | face score {f['det_score']:.2f}"]


def draw(frame, kp, box, rep, t, fps=None, face=None, you=None):
    """Overlay: face box, shoulders / wrists / nose, the wrist-to-nose line, and the latest report
    (+ gaze and head arrows when `face` is given, + your own last self-report when `you` is given)."""
    import cv2
    h, w = frame.shape[:2]
    s = max(1.0, w / 960)
    gaze_lines = draw_gaze(frame, face, s) if face is not None else []
    if box is not None:
        cv2.rectangle(frame, tuple(map(int, box[:2])), tuple(map(int, box[2:])), (255, 200, 0), int(2 * s))
    if np.isfinite(kp[NOSE, 0]):
        P = lambda i: (int(kp[i, 0] * w), int(kp[i, 1] * h))
        sw = np.hypot((kp[SH_L, 0] - kp[SH_R, 0]) * w, (kp[SH_L, 1] - kp[SH_R, 1]) * h)
        cv2.line(frame, P(SH_L), P(SH_R), (200, 200, 200), int(2 * s))
        for i in (WR_L, WR_R):
            if kp[i, 3] < VISIBLE:
                continue
            d = np.hypot((kp[i, 0] - kp[NOSE, 0]) * w, (kp[i, 1] - kp[NOSE, 1]) * h) / max(sw, 1)
            col = (0, 0, 255) if d < AT_FACE else (0, 255, 0)
            cv2.circle(frame, P(i), int(9 * s), col, -1)
            if d < AT_FACE:
                cv2.line(frame, P(i), P(NOSE), col, int(2 * s))
        cv2.circle(frame, P(NOSE), int(5 * s), (255, 255, 255), -1)
    lines = [f"t {t:5.1f} s" + (f"   {fps:4.1f} fps" if fps else "")]
    if rep is None or rep["warming_up"]:
        lines.append(f"warming up: affect needs {WARMUP} s of your own baseline")
    if rep is not None:
        a, hd = rep["affect"], rep["hands"]
        lines += [f"boredom   {a['boredom']:.2f}  ({a['boredom_vs_own']:+.1f} sd vs your own)",
                  f"enjoyment {a['enjoyment']:.2f}  ({a['enjoyment_vs_own']:+.1f} sd vs your own)"]
        fmt = lambda v, pct=True: "n/a" if v is None else (f"{v:.0%}" if pct else f"{v:.1f}")
        lines += [f"hands in view {fmt(hd['in_view'])} | at face {fmt(hd['at_face'])} "
                  f"(still {hd['at_face_still_s']:.0f} s)",
                  f"hands active {fmt(hd['active'])} | speed {fmt(hd['speed'], False)} | "
                  f"face seen {fmt(rep['quality']['face_seen'])}"]
        ev = [e["cue"] for e in rep["evidence"] if e["cue"] not in AFFECTS]
        lines.append(f"setting {rep['setting']}: hand evidence {', '.join(ev) if ev else 'none'}"
                     f"  (last {rep['window_s']} s)")
    if you is not None:
        lines.append(f"you reported: {you or '-'}")
    lines += ([""] + gaze_lines) if gaze_lines else []
    fs, lh = 0.55 * s, int(26 * s)                        # text in a side bar, so the image stays uncovered
    panel = np.zeros((max(h, lh * (len(lines) + 1)), int(520 * s), 3), np.uint8)
    for i, txt in enumerate(lines):
        cv2.putText(panel, txt, (int(10 * s), lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255),
                    max(1, int(s)), cv2.LINE_AA)
    img = np.zeros((panel.shape[0], w + panel.shape[1], 3), np.uint8)
    img[:h, :w], img[:, w:] = frame, panel
    return img


def cmd_video(a):
    """Any video file -> per-second table, reports and an annotated copy (two passes: measure, then draw)."""
    import cv2, joblib, subprocess
    from extract_features import sampled_frames
    M = joblib.load(a.model)
    video = Path(a.video)
    out = Path(a.out or f"results/perceive/{video.stem}")
    proc, sess = FrameProcessor(a.device), Session(M, a.setting, a.window)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    boxes, faces, orig_w = [], [], cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    for i, (_, t, frame) in enumerate(sampled_frames(cap, a.fps)):
        row, kp, box = proc.step(frame, t)
        sess.add(row, kp)
        boxes.append(box)
        faces.append(proc.last_face)
        if i % 50 == 0:
            print(f"\r  measured {t:6.1f} s", end="", flush=True)
    cap.release()
    print()
    sess.update(int(sess.rows[-1]["t"]) + 1)
    log = pd.read_csv(a.selfreport) if a.selfreport else None
    if log is not None:
        sess.S = attach_selfreport(sess.S, log)
    sess.save(out)
    n_sec = len(sess.S)
    reps = {t: window_report(sess.S, t, a.window, a.setting, "you") for t in range(1, n_sec + 1)}
    # pass 2: draw the report in force at each frame (the one from the last full second: causal)
    cap = cv2.VideoCapture(str(video))
    ff, writer = None, None
    for i, (_, t, frame) in enumerate(sampled_frames(cap, a.fps)):
        if i >= len(sess.kps):
            break
        if a.width and frame.shape[1] > a.width:
            frame = cv2.resize(frame, (a.width, int(frame.shape[0] * a.width / frame.shape[1])))
            k = a.width / orig_w
            box = None if boxes[i] is None else boxes[i] * k
            face = dict(faces[i], lm=None if faces[i]["lm"] is None else faces[i]["lm"] * k)
        else:
            box, face = boxes[i], faces[i]
        img = draw(frame, sess.kps[i], box, reps.get(int(t)), t, face=face if a.gaze else None,
                   you=None if log is None else (state_at(log, t) or ""))
        if writer is None:
            hh, ww = img.shape[:2]
            ff = out / "annotated.mp4"
            writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                       "-s", f"{ww}x{hh}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                                       "-pix_fmt", "yuv420p", "-crf", "23", str(ff)], stdin=subprocess.PIPE)
        writer.stdin.write(np.ascontiguousarray(img).tobytes())
    cap.release()
    if writer:
        writer.stdin.close()
        writer.wait()
        print(f"-> {ff}")
    S = sess.S[~sess.S.warming_up]
    if len(S):
        print(f"\nafter warm-up ({len(S)} s): boredom {S.p_boredom.mean():.2f} (range {S.p_boredom.min():.2f}-"
              f"{S.p_boredom.max():.2f}), enjoyment {S.p_enjoyment.mean():.2f} ({S.p_enjoyment.min():.2f}-"
              f"{S.p_enjoyment.max():.2f}) | hand at face {S.at_face.mean():.0%} of s, hands in view "
              f"{S.in_view.mean():.0%}, active {S.active.mean():.0%} of the s with wrists")
    if log is not None:
        selfreport_summary(sess.S, a.window, log)


def cmd_live(a):
    """Webcam (or a video file played in real time): the report updates every second on screen."""
    import cv2, joblib, time
    M = joblib.load(a.model)
    src = int(a.camera) if str(a.camera).isdigit() else a.camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {a.camera} (macOS: allow camera access for your terminal / VS Code)")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    is_file = not isinstance(src, int)
    native = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print("loading models...")
    proc, sess = FrameProcessor(a.device), Session(M, a.setting, a.window)
    t0, last_sec, k, times = time.time(), 0, 0, []
    log = []                                                  # self-report keys: (t, state, source)
    print(f"running: {'q / Esc in the window to stop' if not a.no_window else 'Ctrl-C to stop'}"
          + ("" if a.no_window else " | self-report: b bored, e enjoying, n neither, 1-9 phase "
                                    "(the model's estimate is on screen, so record_session.py is less biased)"))
    try:
        while True:
            now = time.time() - t0
            if a.seconds and now > a.seconds:
                break
            if is_file:                                       # play the file at its own speed: skip what we missed
                while k / native < now:
                    if not cap.grab():
                        raise StopIteration
                    k += 1
                ok, frame = cap.retrieve()
            else:
                ok, frame = cap.read()
            if not ok:
                break
            t = time.time() - t0
            row, kp, box = proc.step(frame, t)
            sess.add(row, kp)
            times.append(time.time())
            if int(t) > last_sec:                             # once a second: new per-second scores + report
                last_sec = int(t)
                rep = sess.update(last_sec)
                if a.no_window and rep is not None and last_sec % 5 == 0:
                    af, hd = rep["affect"], rep["hands"]
                    print(f"  {last_sec:4d} s  boredom {af['boredom']:.2f}  enjoyment {af['enjoyment']:.2f}  "
                          f"at face {hd['at_face']}  active {hd['active']}  "
                          f"{'(warming up)' if rep['warming_up'] else ''}", flush=True)
            fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 10 else None
            times = times[-30:]
            if not a.no_window:
                you = next((s for _, s, src in reversed(log) if src == "press"), "") if log else None
                cv2.imshow("perceive", draw(frame, kp, box, sess.report, t, fps,
                                            proc.last_face if a.gaze else None, you))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in SELF_KEYS:
                    log.append((round(t, 2), SELF_KEYS[key], "press"))
                elif ord("1") <= key <= ord("9"):
                    log.append((round(t, 2), f"phase{chr(key)}", "phase"))
    except (KeyboardInterrupt, StopIteration):
        pass
    cap.release()
    cv2.destroyAllWindows()
    n = len(sess.rows)
    el = sess.rows[-1]["t"] if n else 0
    print(f"{n} frames in {el:.0f} s = {n / max(el, 1e-9):.1f} fps processed (DIPSER desk cameras: ~5-9 fps)")
    if n > 1:
        sess.update(int(el) + 1)
        out = Path(a.out or time.strftime("results/perceive/live_%Y%m%d_%H%M%S"))
        L = pd.DataFrame(log, columns=["t", "state", "source"])
        if len(L):
            sess.S = attach_selfreport(sess.S, L)
        sess.save(out)
        if len(L):
            L.to_csv(out / "selfreport.csv", index=False)
            selfreport_summary(sess.S, a.window, L)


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
    v = sub.add_parser("video", help="any video file (e.g. of yourself) -> reports + annotated video")
    v.add_argument("video")
    v.add_argument("--fps", type=float, default=8, help="frames analysed per second (DIPSER desk: ~5-9)")
    v.add_argument("--width", type=int, default=960, help="width of the annotated video")
    v.add_argument("--out", default="", help="folder (default results/perceive/<video name>)")
    v.add_argument("--selfreport", default="", help="record_session.py log (.selfreport.csv or .retro.csv): "
                                                    "adds your reports to seconds.csv / the video and scores the model")
    l = sub.add_parser("live", help="webcam in real time")
    l.add_argument("--camera", default="0", help="camera index, or a video file to play in real time")
    l.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until q / Esc)")
    l.add_argument("--no-window", action="store_true", help="print every 5 s instead of showing video")
    l.add_argument("--out", default="", help="folder (default results/perceive/live_<date>_<time>, never overwritten)")
    for p in (v, l):
        p.add_argument("--setting", default="unknown", choices=sorted(CUES) + ["unknown"])
        p.add_argument("--window", type=int, default=20)
        p.add_argument("--device", default="mps", choices=["cpu", "cuda", "mps"])
        p.add_argument("--gaze", action="store_true", help="draw eye-gaze and head-direction arrows + angles")
    for p in (r, e, v, l):
        p.add_argument("--model", default="data/models/perceive.joblib")
    a = ap.parse_args()
    {"train": cmd_train, "run": cmd_run, "evaluate": cmd_evaluate, "video": cmd_video,
     "live": cmd_live}[a.command](a)


if __name__ == "__main__":
    main()
