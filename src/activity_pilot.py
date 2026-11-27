"""Pilot: is room-camera activity (gaze / hands) perceivable, and does it add anything? Before labelling more.

Uses only the moments already labelled (activity/labels.csv, pass 1) and their seat boxes.

  features  For each labelled moment, the same ~2 s clip the labeller saw, cropped to the student's box:
              motion    mean absolute frame difference, whole crop / upper half (head) / lower half (hands, desk)
              pose      MediaPipe body pose on every crop frame: nose and ears relative to the shoulders (head turn
                        and tilt), wrists relative to the shoulders, wrist speed, hand-to-face distance, all in
                        shoulder widths; clip mean and sd
              dino      frozen DINOv2-small embedding (CLS, 384-d) of the middle crop
  evaluate  Train on one group, test on the other (both ways): students the model never saw.
              gaze:  task / peer / other (instructor, away, phone)      hands: working / idle
            Balanced accuracy (chance = 1 / classes) and macro F1, for each feature set.
  useful    Self-reported attention (1-5) and boredom / enjoyment at each moment, by activity state (raw and
            relative to the student's own mean), the experts' attention, and how often the DESK camera found
            the face in that moment (does the room camera see what the face camera misses?).

  python src/activity_pilot.py features   # ~10 min, cached in data/dipser/activity/pilot/
  python src/activity_pilot.py evaluate
  python src/activity_pilot.py useful
  python src/activity_pilot.py heads      # our OpenFace pipeline on 3x upscaled room-camera crops (~25 min)
  python src/activity_pilot.py compare    # gaze / hands from room pose, room head, desk face (held-out students)
  python src/activity_pilot.py primitives # hand primitives, no labels: where, how they move, what they hold, talking
  python src/activity_pilot.py primcheck  # do they make physical sense, and explain the hand labels?
"""
import argparse, json, sys, tarfile, warnings
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dipser

VID = Path("data/dipser/videos/DIPSEER")
ACT = Path("data/dipser/activity")
OUT = ACT / "pilot"
CLIP = 2.0
POSE_MODEL = "data/models/pose_landmarker_full.task"
OTHER = {"instructor", "away", "phone"}
L = {"nose": 0, "ear_l": 7, "ear_r": 8, "sh_l": 11, "sh_r": 12, "wr_l": 15, "wr_r": 16}


def rec_dir(g, e):
    return VID / f"group_{g:02d}" / f"experiment_{e:02d}"


def labelled():
    d = pd.read_csv(ACT / "labels.csv")
    d = d[d["pass"] == 1].reset_index(drop=True)
    boxes = []
    for r in d.itertuples():
        seats = json.loads((ACT / "seats" / f"g{r.group}_e{r.experiment}.json").read_text())
        boxes.append(seats[r.camera]["boxes"][str(r.subject)])
    d["box"] = boxes
    return d


def crop(f, box):
    x, y, w, h = box
    H, W = f.shape[:2]
    mx, my = int(0.12 * w), int(0.12 * h)
    return f[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]


def clips(d, half=CLIP / 2, times=None):
    """{row index: [crop frames]} within +-half s of each moment, reading each camera video once.
    If `times` is a dict, it is filled with {row index: [clock time of each frame]}."""
    out = {}
    for (g, e, cam), rows in d.groupby(["group", "experiment", "camera"]):
        fr = pd.read_csv(rec_dir(g, e) / cam / "images.frames.csv")
        tmap = dict(zip(fr.video_frame.astype(int), fr.time_s))
        need = {}
        for i, r in rows.iterrows():
            idx = fr.video_frame[(fr.time_s - r.t).abs() <= half].astype(int).tolist()
            for k in idx:
                need.setdefault(k, []).append(i)
            out[i] = {}
        cap = cv2.VideoCapture(str(rec_dir(g, e) / cam / "images.mp4"))
        k, last = 0, max(need) if need else -1
        while k <= last:
            if k in need:
                ok, f = cap.read()
                if not ok:
                    break
                for i in need[k]:
                    out[i][k] = crop(f, d.box[i])
            elif not cap.grab():
                break
            k += 1
        if times is not None:                              # times of the frames actually read
            for i in rows.index:
                times[i] = [tmap[k] for k in sorted(out[i])]
        print(f"  g{g} e{e} {cam}: {len(rows)} moments")
    return {i: [v[k] for k in sorted(v)] for i, v in out.items()}


def motion(frames):
    g = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (96, 96)).astype(np.float32) for f in frames]
    if len(g) < 2:
        return dict(mot_all=np.nan, mot_top=np.nan, mot_bot=np.nan, mot_max=np.nan)
    dif = [np.abs(a - b) for a, b in zip(g[1:], g[:-1])]
    return dict(mot_all=np.mean([x.mean() for x in dif]), mot_top=np.mean([x[:48].mean() for x in dif]),
                mot_bot=np.mean([x[48:].mean() for x in dif]), mot_max=np.max([x.mean() for x in dif]))


def pose_feats(frames, landmarker):
    import mediapipe as mp
    per = []
    for f in frames:
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        best, score = None, -1
        for p in res.pose_landmarks:                       # the main person: wide shoulders, near the centre
            sw = abs(p[L["sh_l"]].x - p[L["sh_r"]].x)
            cx = (p[L["sh_l"]].x + p[L["sh_r"]].x) / 2
            sc = sw * np.exp(-abs(cx - 0.5) * 3)
            if sc > score:
                best, score = p, sc
        if best is None:
            per.append(None)
            continue
        P = {k: np.array([best[i].x, best[i].y]) for k, i in L.items()}
        V = {k: best[i].visibility for k, i in L.items()}
        mid = (P["sh_l"] + P["sh_r"]) / 2
        sw = max(np.linalg.norm(P["sh_l"] - P["sh_r"]), 1e-3)
        n = lambda k: (P[k] - mid) / sw
        ear = (P["ear_l"] + P["ear_r"]) / 2
        per.append(dict(
            nose_x=n("nose")[0], nose_y=n("nose")[1],
            head_turn=(P["nose"][0] - ear[0]) / sw,          # nose ahead of the ears sideways: head turned
            head_tilt=(P["nose"][1] - ear[1]) / sw,          # nose below the ears: looking down
            ear_vis_diff=V["ear_l"] - V["ear_r"],
            wr_l_x=n("wr_l")[0], wr_l_y=n("wr_l")[1], wr_r_x=n("wr_r")[0], wr_r_y=n("wr_r")[1],
            wr_vis=(V["wr_l"] + V["wr_r"]) / 2,
            hand_face=min(np.linalg.norm(P["wr_l"] - P["nose"]), np.linalg.norm(P["wr_r"] - P["nose"])) / sw,
            sw=sw, _wl=P["wr_l"] / sw, _wr=P["wr_r"] / sw))
    ok = [p for p in per if p]
    out = dict(pose_frac=len(ok) / max(1, len(per)))
    if not ok:
        return out
    keys = [k for k in ok[0] if not k.startswith("_")]
    for k in keys:
        v = np.array([p[k] for p in ok])
        out[f"{k}_mean"] = v.mean()
        if k not in ("sw", "ear_vis_diff"):
            out[f"{k}_sd"] = v.std() if len(v) > 1 else 0.0
    sp = [np.linalg.norm(b["_wl"] - a["_wl"]) + np.linalg.norm(b["_wr"] - a["_wr"]) for a, b in zip(ok[1:], ok[:-1])]
    out["wrist_speed"] = np.mean(sp) if sp else np.nan
    return out


def cmd_features(a):
    import os
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")   # public weights: don't send a saved (maybe stale) login
    import mediapipe as mp, torch, timm
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                              img_size=224).eval().to(dev)
    d = labelled()
    print(f"{len(d)} labelled moments; reading clips")
    C = clips(d)
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=3)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    rows, embs = [], []
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm, torch.no_grad():
        for n, i in enumerate(d.index):
            fr = C[i]
            feats = dict(n_frames=len(fr))
            if fr:
                feats.update(motion(fr))
                feats.update(pose_feats(fr, lm))
                mid = cv2.cvtColor(cv2.resize(fr[len(fr) // 2], (224, 224)), cv2.COLOR_BGR2RGB) / 255.0
                x = torch.tensor(((mid - mean) / std).transpose(2, 0, 1)[None], dtype=torch.float32, device=dev)
                embs.append(model(x)[0].cpu().numpy())
            else:
                embs.append(np.full(384, np.nan, np.float32))
            rows.append(feats)
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(d)}")
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.concat([d.drop(columns="box"), pd.DataFrame(rows)], axis=1)
    f.to_csv(OUT / "features.csv", index=False)
    np.save(OUT / "dino.npy", np.stack(embs).astype(np.float32))
    print(f"-> {OUT}/features.csv, dino.npy  ({f.pose_frac.gt(0).mean():.0%} of moments with a body pose)")


def targets(f):
    gaze = f.gaze.where(f.gaze.isin(["task", "peer"]), np.where(f.gaze.isin(OTHER), "other", None))
    hands = f.hands.where(f.hands.isin(["working", "idle"]), None)
    return {"gaze (task/peer/other)": gaze, "hands (working/idle)": hands}


def cmd_evaluate(a):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore")
    f = pd.read_csv(OUT / "features.csv")
    E = np.load(OUT / "dino.npy")
    mot = [c for c in f if c.startswith("mot_")]
    pose = [c for c in f if c.endswith(("_mean", "_sd")) or c in ("wrist_speed", "pose_frac")]
    lr = lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.5, max_iter=3000,
                                                                                     class_weight="balanced"))
    hgb = lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                 class_weight="balanced")
    sets = {"motion": (mot, None, lr), "pose": (pose, None, hgb), "motion+pose": (mot + pose, None, hgb),
            "dino": ([], 32, lr), "all": (mot + pose, 32, lr)}
    for name, y in targets(f).items():
        ok = y.notna() & ~np.isnan(E).any(1)
        print(f"\n== {name}: {ok.sum()} moments | " + ", ".join(f"g{g}: " + ", ".join(
            f"{k} {v}" for k, v in y[ok & (f.group == g)].value_counts().items()) for g in sorted(f.group.unique())))
        k = y[ok].nunique()
        print(f"   chance balanced accuracy {1 / k:.2f}")
        for set_name, (cols, pcs, mk) in sets.items():
            ba, f1 = [], []
            for g in sorted(f.group.unique()):
                tr, te = ok & (f.group != g), ok & (f.group == g)
                X = f[cols].to_numpy(float) if cols else np.zeros((len(f), 0))
                if pcs:
                    p = PCA(pcs, random_state=0).fit(E[tr])     # fitted on the training group only
                    X = np.hstack([X, p.transform(np.nan_to_num(E))])
                m = mk().fit(X[tr], y[tr])
                pr = m.predict(X[te])
                ba.append(balanced_accuracy_score(y[te], pr)); f1.append(f1_score(y[te], pr, average="macro"))
            print(f"   {set_name:12s} balanced acc {np.mean(ba):.2f} ({' / '.join(f'{v:.2f}' for v in ba)})"
                  f"   macro F1 {np.mean(f1):.2f}")


def self_reports(f):
    """att/emo of every rater at each labelled moment, from the desk recordings' label files."""
    out = []
    for (g, e, s), rows in f.groupby(["group", "experiment", "subject"]):
        tar = rec_dir(g, e) / f"subject_{s:02d}" / "extras.tar.gz"
        ev, n = [], 0
        with tarfile.open(tar) as tf:
            for m in tf:
                p = Path(m.name)
                if m.isfile() and "labels" in p.parts and p.suffix == ".json":
                    ev += dipser.label_rows(json.load(tf.extractfile(m)), dipser.rater_name(p.stem)); n += 1
                elif n and m.isfile():
                    break
        v = dipser.values_at(pd.DataFrame(ev), rows.t.values) if ev else {}
        out.append(pd.DataFrame(v, index=rows.index))
    return pd.concat(out).reindex(f.index)


def desk_face(f):
    """Share of the student's desk-camera frames within the clip where our face pass found the face."""
    v = pd.Series(np.nan, index=f.index)
    for (g, e, s), rows in f.groupby(["group", "experiment", "subject"]):
        d = rec_dir(g, e) / f"subject_{s:02d}"
        feat = Path("data/dipser/features/DIPSEER") / f"group_{g:02d}" / f"experiment_{e:02d}" / f"subject_{s:02d}" / "images.csv"
        if not feat.exists():
            continue
        fr = pd.read_csv(d / "images.frames.csv")
        face = pd.read_csv(feat, usecols=["frame_idx", "face_detected"]).set_index("frame_idx").face_detected
        t = fr.time_s.to_numpy(); fd = face.reindex(fr.video_frame).to_numpy()
        for i, r in rows.iterrows():
            w = np.abs(t - r.t) <= CLIP / 2
            v[i] = np.nanmean(fd[w]) if w.any() else np.nan
    return v


def cmd_useful(a):
    f = pd.read_csv(OUT / "features.csv") if (OUT / "features.csv").exists() else labelled().drop(columns="box")
    lab = self_reports(f)
    f["att_self"] = lab.get("att_self")
    f["bored"] = (lab.get("emo_self") == dipser.BOREDOM).astype(float).where(lab.get("emo_self").notna())
    f["enjoy"] = (lab.get("emo_self") == 9).astype(float).where(lab.get("emo_self").notna())
    ex = [c for c in lab if c.startswith("att_e")]
    f["att_experts"] = lab[ex].mean(1) if ex else np.nan
    f["desk_face"] = desk_face(f)
    f["att_self_rel"] = f.att_self - f.groupby(["group", "subject"]).att_self.transform("mean")
    f["att_exp_rel"] = f.att_experts - f.groupby(["group", "subject"]).att_experts.transform("mean")
    f["state"] = f.gaze + " + " + f.hands
    cols = ["att_self", "att_self_rel", "bored", "enjoy", "att_experts", "att_exp_rel", "desk_face"]
    agg = lambda by: f.groupby(by)[cols].mean().round(2).assign(n=f.groupby(by).size())
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    print(f"{len(f)} moments, {f.groupby(['group', 'subject']).ngroups} students; self-report at "
          f"{f.att_self.notna().mean():.0%} of them; bored {f.bored.mean():.1%}, enjoying {f.enjoy.mean():.1%}")
    print("\n_rel = relative to the student's own mean (who vs when); desk_face = share of desk-camera frames with a face")
    print("\nby gaze:\n", agg("gaze"))
    print("\nby hands:\n", agg("hands"))
    common = f.state.value_counts()
    print("\nby gaze + hands (n >= 10):\n", agg("state").loc[common[common >= 10].index])
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_csv(OUT / "useful.csv", index=False)


# ---------- heads: our OpenFace pipeline on upscaled room-camera crops, vs the desk camera ----------
HEAD = ["head_pitch", "head_yaw", "head_roll", "gaze_yaw", "gaze_pitch", "pnp_err", "face_x", "face_y", "face_size"]


def with_boxes(f):
    """Seat box of each row (from the seat files only; labels.csv is not read, so labelling can go on)."""
    f = f.copy()
    seats = {}
    for g, e in f[["group", "experiment"]].drop_duplicates().itertuples(index=False):
        seats[(g, e)] = json.loads((ACT / "seats" / f"g{g}_e{e}.json").read_text())
    f["box"] = [seats[(r.group, r.experiment)][r.camera]["boxes"][str(r.subject)] for r in f.itertuples()]
    # nearest other student on the same camera: which side of the image (-1 left, +1 right), and how far
    side, dist = [], []
    for r in f.itertuples():
        bx = seats[(r.group, r.experiment)][r.camera]["boxes"]
        cx = r.box[0] + r.box[2] / 2
        others = [b[0] + b[2] / 2 - cx for s, b in bx.items() if s != str(r.subject)]
        if others:
            o = min(others, key=abs)
            side.append(np.sign(o)); dist.append(abs(o) / r.box[2])
        else:
            side.append(0.0); dist.append(np.nan)
    f["nb_side"], f["nb_dist"] = side, dist
    return f


def cmd_heads(a):
    from features import FeatureExtractor
    f = with_boxes(pd.read_csv(OUT / "features.csv"))
    print(f"{len(f)} moments; reading clips")
    C = clips(f)
    ex = FeatureExtractor(device=a.device)
    rows = []
    for n, i in enumerate(f.index):
        fr = C[i]
        pick = [fr[j] for j in sorted({0, len(fr) // 2, len(fr) - 1})] if fr else []
        got = []
        for im in pick:
            up = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            r = ex.process(up).features
            if r["face_detected"] == 1:
                got.append({k: r[k] for k in HEAD})
        o = {"rh_found": len(got) / max(1, len(pick))}
        if got:
            g = pd.DataFrame(got)
            o.update({f"rh_{k}": g[k].mean() for k in HEAD})
            o.update({f"rh_{k}_sd": g[k].std() if len(g) > 1 else 0.0 for k in ("head_pitch", "head_yaw")})
        rows.append(o)
        if (n + 1) % 100 == 0:
            print(f"  {n + 1}/{len(f)}", flush=True)
    h = pd.DataFrame(rows, index=f.index)
    h["nb_side"], h["nb_dist"] = f.nb_side, f.nb_dist
    h.to_csv(OUT / "heads.csv", index=False)
    print(f"-> {OUT}/heads.csv  (face found in {h.rh_found.mean():.0%} of frames)")


def desk_head(f):
    """Our desk-camera face features over each labelled clip (the face camera's view of the same moment)."""
    cols = ["head_pitch", "head_yaw", "head_roll", "gaze_yaw", "gaze_pitch", "eye_open", "mouth_open", "face_x",
            "face_y", "face_size"]
    rows = {}
    for (g, e, s), r in f.groupby(["group", "experiment", "subject"]):
        rel = Path(f"group_{g:02d}/experiment_{e:02d}/subject_{s:02d}")
        feat = Path("data/dipser/features/DIPSEER") / rel / "images.csv"
        if not feat.exists():
            continue
        fr = pd.read_csv(VID / rel / "images.frames.csv")
        D = pd.read_csv(feat, usecols=["frame_idx", "face_detected"] + cols).set_index("frame_idx").reindex(fr.video_frame.values)
        D["t"] = fr.time_s.values
        for i, x in r.iterrows():
            w = D[(D.t - x.t).abs() <= CLIP / 2]
            fc = w[w.face_detected == 1]
            o = {"dk_found": w.face_detected.mean() if len(w) else np.nan}
            o.update({f"dk_{c}": fc[c].mean() if len(fc) else np.nan for c in cols})
            rows[i] = o
    return pd.DataFrame.from_dict(rows, orient="index").reindex(f.index)


def cmd_compare(a):
    """Gaze task-vs-peer and hands working-vs-idle from: room pose/motion, room head (OpenFace), desk face."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore")
    f = pd.read_csv(OUT / "features.csv")
    h = pd.read_csv(OUT / "heads.csv")
    dk = desk_head(f)
    stud = f.group.astype(str) + "_" + f.subject.astype(str)
    rel = lambda X: (X - X.groupby(stud).transform("median")).add_suffix("_rel")   # removes each camera's angle
    rh = [c for c in h if c.startswith("rh_") and c != "rh_found"]
    H = pd.concat([h, rel(h[rh])], axis=1)
    for c in ("rh_head_yaw", "rh_gaze_pitch"):     # turned toward the nearest neighbour (gaze_pitch = the HORIZONTAL gaze, see features.py)
        H[c + "_to_nb"] = H[c + "_rel"] * H.nb_side
        H[c + "_abs"] = H[c + "_rel"].abs()
    DK = pd.concat([dk, rel(dk.drop(columns="dk_found"))], axis=1)
    mot = [c for c in f if c.startswith("mot_")]
    pose = [c for c in f if c.endswith(("_mean", "_sd")) or c in ("wrist_speed", "pose_frac")]
    sets = {"room pose + motion": f[mot + pose], "room head (OpenFace)": H,
            "room head + pose + motion": pd.concat([H, f[mot + pose]], axis=1),
            "desk face": DK, "desk face + room head": pd.concat([DK, H], axis=1),
            "everything": pd.concat([DK, H, f[mot + pose]], axis=1)}
    print(f"room-camera face found in {h.rh_found.mean():.0%} of frames | desk camera {dk.dk_found.mean():.0%}")
    print("AUC on held-out students (6 folds) | on the held-out group (both ways); 0.5 = chance")

    def run(y, X, split):
        ok = y.notna().values
        yy, XX = y[ok].values, X[ok].to_numpy(float)
        folds = ([(np.where(f.group[ok] != g)[0], np.where(f.group[ok] == g)[0]) for g in sorted(f.group.unique())]
                 if split == "group" else list(GroupKFold(6).split(XX, yy, stud[ok])))
        pos, P = sorted(set(yy))[1], np.zeros(len(yy))
        for tr, te in folds:
            m = make_pipeline(SimpleImputer(), StandardScaler(),
                              LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced")).fit(XX[tr], yy[tr])
            P[te] = m.predict_proba(XX[te])[:, list(m.classes_).index(pos)]
        return roc_auc_score(yy == pos, P), balanced_accuracy_score(yy == pos, P > 0.5)

    for name, y in {"gaze task vs peer": f.gaze.where(f.gaze.isin(["task", "peer"])),
                    "hands working vs idle": f.hands.where(f.hands.isin(["working", "idle"]))}.items():
        print(f"\n{name}")
        for sn, X in sets.items():
            s_auc, s_ba = run(y, X, "student")
            g_auc, _ = run(y, X, "group")
            print(f"  {sn:28s} students AUC {s_auc:.2f} (bal acc {s_ba:.2f}) | group AUC {g_auc:.2f}")
    g = f.gaze.where(f.gaze.isin(["task", "peer"]))
    print("\nroom-camera head, relative to own median (deg): task vs peer")
    for c in ("rh_head_pitch_rel", "rh_head_yaw_abs", "rh_head_yaw_to_nb"):
        print(f"  {c:22s} task {H.loc[g == 'task', c].mean():6.1f}   peer {H.loc[g == 'peer', c].mean():6.1f}")


# ---------- hand primitives: physical measurements, no labels ----------
PRIM_HALF = 2.0                                            # +-2 s of video around each moment (~20 frames)
OBJECTS = ("cell phone", "remote", "laptop", "keyboard", "mouse", "book", "scissors", "bottle", "cup")
LM = {"nose": 0, "sh_l": 11, "sh_r": 12, "wr_l": 15, "wr_r": 16}


def wrist_tracks(frames, landmarker):
    """Per frame: wrists and nose in shoulder widths from the shoulder midpoint, wrist visibility, and the
    wrists in crop pixels (for objects). None where no body pose."""
    import mediapipe as mp
    out = []
    for f in frames:
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        best, score = None, -1
        for p in res.pose_landmarks:
            sw = abs(p[LM["sh_l"]].x - p[LM["sh_r"]].x)
            sc = sw * np.exp(-abs((p[LM["sh_l"]].x + p[LM["sh_r"]].x) / 2 - 0.5) * 3)
            if sc > score:
                best, score = p, sc
        if best is None:
            out.append(None)
            continue
        h, w = f.shape[:2]
        P = {k: np.array([best[i].x * w, best[i].y * h]) for k, i in LM.items()}
        mid, sw = (P["sh_l"] + P["sh_r"]) / 2, max(np.linalg.norm(P["sh_l"] - P["sh_r"]), 1.0)
        out.append(dict(sw_px=sw, nose=(P["nose"] - mid) / sw,
                        wr={s: (P[f"wr_{s}"] - mid) / sw for s in "lr"},
                        wr_px={s: P[f"wr_{s}"] for s in "lr"},
                        vis={s: best[LM[f"wr_{s}"]].visibility for s in "lr"}))
    return out


def hand_primitives(tr, ts):
    """Where the hands are, how they move: one value per moment, from the wrist tracks over the window."""
    o = {"pose_found": np.mean([x is not None for x in tr]) if tr else 0.0}
    per = {}
    for s in "lr":
        pts = [(t, x["wr"][s], x["nose"]) for x, t in zip(tr, ts) if x is not None and x["vis"][s] > 0.5]
        o[f"vis_{s}"] = len(pts) / max(1, len(tr))
        if len(pts) < 3:
            continue
        T = np.array([p[0] for p in pts]); X = np.array([p[1] for p in pts]); N = np.array([p[2] for p in pts])
        dt, dx = np.diff(T), np.diff(X, axis=0)
        ok = (dt > 0) & (dt <= 0.6)                           # only across nearby frames
        v = np.linalg.norm(dx, axis=1)[ok] / dt[ok] if ok.any() else np.array([np.nan])
        big = dx[ok][np.linalg.norm(dx[ok], axis=1) > 0.03] if ok.any() else np.zeros((0, 2))   # ignore jitter
        rev = np.sum(np.sign(big[1:]) * np.sign(big[:-1]) < 0) if len(big) > 1 else 0          # direction changes
        per[s] = dict(speed=np.nanmedian(v), range=float(np.sqrt(X.var(0).sum())),
                      reversals=rev / max(T[-1] - T[0], 1e-3), still=np.mean(v < 0.1),
                      height=np.median(X[:, 1]), face=np.median(np.linalg.norm(X - N, axis=1)))
    if per:
        act = max(per.values(), key=lambda p: p["speed"])     # the more active hand
        o.update({f"act_{k}": v for k, v in act.items()})
        o["face_min"] = min(p["face"] for p in per.values())
        o["height_mean"] = np.mean([p["height"] for p in per.values()])
        o["both_moving"] = float(len(per) == 2 and all(p["speed"] > 0.15 for p in per.values()))
    return o


def object_primitives(frames, tr, det, names, dev):
    """What the hands hold: COCO objects in the crop and how close each is to a visible wrist (shoulder widths)."""
    import torch
    o = {f"near_{n.replace(' ', '_')}": 0.0 for n in OBJECTS}
    o.update({f"seen_{n.replace(' ', '_')}": 0.0 for n in OBJECTS})
    pick = sorted({0, len(frames) // 2, len(frames) - 1}) if frames else []
    for j in pick:
        f = frames[j]
        s = 640 / max(f.shape[:2])
        im = cv2.cvtColor(cv2.resize(f, None, fx=s, fy=s), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            r = det([torch.tensor(im / 255.0, dtype=torch.float32).permute(2, 0, 1).to(dev)])[0]
        x = tr[j]
        for b, lab, sc in zip(r["boxes"].cpu().numpy() / s, r["labels"].cpu().numpy(), r["scores"].cpu().numpy()):
            n = names[lab]
            if n not in OBJECTS or sc < 0.3:
                continue
            k = n.replace(" ", "_")
            o[f"seen_{k}"] = max(o[f"seen_{k}"], float(sc))
            if x is None:
                continue
            for side in "lr":
                if x["vis"][side] < 0.5:
                    continue
                px, py = x["wr_px"][side]
                d = np.hypot(max(b[0] - px, 0, px - b[2]), max(b[1] - py, 0, py - b[3])) / x["sw_px"]
                if d < 0.5:                                    # wrist on or right next to the object
                    o[f"near_{k}"] = max(o[f"near_{k}"], float(sc))
    o["near_phone_like"] = max(o["near_cell_phone"], o["near_remote"])
    o["seen_phone_like"] = max(o["seen_cell_phone"], o["seen_remote"])
    o["near_any"] = max(o[f"near_{n.replace(' ', '_')}"] for n in OBJECTS)
    return o


def desk_talking(f):
    """Mouth movement (sd of mouth opening) on the desk camera over the same +-2 s: talking."""
    v = pd.Series(np.nan, index=f.index)
    for (g, e, s), rows in f.groupby(["group", "experiment", "subject"]):
        rel = Path(f"group_{g:02d}/experiment_{e:02d}/subject_{s:02d}")
        feat = Path("data/dipser/features/DIPSEER") / rel / "images.csv"
        if not feat.exists():
            continue
        fr = pd.read_csv(VID / rel / "images.frames.csv")
        D = pd.read_csv(feat, usecols=["frame_idx", "face_detected", "mouth_open"]).set_index("frame_idx").reindex(fr.video_frame.values)
        t, m = fr.time_s.to_numpy(), D.mouth_open.where(D.face_detected == 1).to_numpy()
        for i, r in rows.iterrows():
            w = np.abs(t - r.t) <= PRIM_HALF
            v[i] = np.nanstd(m[w]) if np.sum(~np.isnan(m[w])) > 2 else np.nan
    return v


def cmd_primitives(a):
    import mediapipe as mp, torch, torchvision
    f = with_boxes(pd.read_csv(OUT / "features.csv"))
    wts = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    det = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=wts, box_score_thresh=0.3).eval()
    names = wts.meta["categories"]
    print(f"{len(f)} moments; reading +-{PRIM_HALF:.0f} s clips")
    T = {}
    C = clips(f, half=PRIM_HALF, times=T)
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_poses=3)
    rows = []
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as lm:
        for n, i in enumerate(f.index):
            tr = wrist_tracks(C[i], lm)
            o = hand_primitives(tr, T[i])
            o.update(object_primitives(C[i], tr, det, names, "cpu"))
            rows.append(o)
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(f)}", flush=True)
    P = pd.DataFrame(rows, index=f.index)
    P["talking"] = desk_talking(f)
    P.to_csv(OUT / "primitives.csv", index=False)
    print(f"-> {OUT}/primitives.csv")


def cmd_primcheck(a):
    """Do the primitives make physical sense against the hand labels, and how well do they explain them?"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    f = pd.read_csv(OUT / "features.csv")
    P = pd.read_csv(OUT / "primitives.csv")
    stud = f.group.astype(str) + "_" + f.subject.astype(str)
    show = ["pose_found", "vis_l", "vis_r", "act_speed", "act_range", "act_reversals", "act_still", "face_min",
            "height_mean", "near_phone_like", "seen_phone_like", "near_any", "near_laptop", "talking"]
    print("1) medians by hand label (shoulder widths, per second where speed):")
    print(P[show].groupby(f.hands).median().round(2).assign(n=f.hands.value_counts()), "\n")

    ph = (f.hands == "phone") | (f.gaze == "phone")
    print(f"2) phone, no training: does the detector's 'phone at the wrist' score separate the {int(ph.sum())} "
          f"phone moments?  AUC near_phone_like {roc_auc_score(ph, P.near_phone_like):.2f}, "
          f"seen anywhere in the crop {roc_auc_score(ph, P.seen_phone_like):.2f}")
    print(f"   fires (score > 0.5) on {np.mean(P.near_phone_like[ph] > 0.5):.0%} of phone moments and "
          f"{np.mean(P.near_phone_like[~ph] > 0.5):.0%} of the rest\n")

    mot = [c for c in f if c.startswith("mot_")]
    pose = [c for c in f if c.endswith(("_mean", "_sd")) or c in ("wrist_speed", "pose_frac")]
    prim = list(P.columns)
    sets = {"earlier: room pose + motion": f[mot + pose], "primitives": P,
            "primitives + earlier": pd.concat([P, f[mot + pose]], axis=1)}

    def run(y, X, split, model):
        ok = y.notna().values
        yy, XX = y[ok].values, X[ok].to_numpy(float)
        folds = ([(np.where(f.group[ok] != g)[0], np.where(f.group[ok] == g)[0]) for g in sorted(f.group.unique())]
                 if split == "group" else list(GroupKFold(6).split(XX, yy, stud[ok])))
        cls = sorted(set(yy))
        Pp, pred = np.zeros((len(yy), len(cls))), np.empty(len(yy), dtype=object)
        for tr, te in folds:
            m = (make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
                 if model == "lr" else HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                      class_weight="balanced"))
            m.fit(XX[tr], yy[tr])
            Pp[te] = m.predict_proba(XX[te])[:, [list(m.classes_).index(c) for c in cls]]
            pred[te] = m.predict(XX[te])
        auc = roc_auc_score(yy == cls[1], Pp[:, 1]) if len(cls) == 2 else np.nan
        return auc, balanced_accuracy_score(yy, pred)

    print("3) primitives -> your hand labels (new students | new group)")
    for name, y, k in (("working vs idle", f.hands.where(f.hands.isin(["working", "idle"])), 2),
                       ("working / idle / phone / fidgeting", f.hands.where(f.hands.isin(["working", "idle", "phone", "fidgeting"])), 4)):
        print(f"   {name} (chance balanced acc {1 / k:.2f})")
        for sn, X in sets.items():
            for model in ("lr", "hgb"):
                (sa, sb), (ga, gb) = run(y, X, "student", model), run(y, X, "group", model)
                auc = f"AUC {sa:.2f} | {ga:.2f}   " if k == 2 else ""
                print(f"     {sn:28s} {model:3s}  {auc}balanced acc {sb:.2f} | {gb:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["features", "evaluate", "useful", "heads", "compare", "primitives",
                                        "primcheck"])
    ap.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    a = ap.parse_args()
    {"features": cmd_features, "evaluate": cmd_evaluate, "useful": cmd_useful, "heads": cmd_heads,
     "compare": cmd_compare, "primitives": cmd_primitives, "primcheck": cmd_primcheck}[a.command](a)


if __name__ == "__main__":
    main()
