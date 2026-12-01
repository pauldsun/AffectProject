"""Draw our hand + posture perception (and the affect it is reported with) onto a DIPSER recording.

The body-side twin of overlay_features.py: no detector is run, everything comes from saved files.
  features/<rec>/pose.npz       33 MediaPipe landmarks per frame for OUR student (extract_pose.py)
  aligned/<rec>/frames.csv.gz   per-frame face + posture columns, self-reports (dipser_align.py)
  features/<rec>/images.npz     98 face landmarks per frame (only with --face)
  data/models/perceive.joblib   the face affect model and the "active" hand-speed threshold (perceive.py train)

Per frame, on the image: the upper-body skeleton, the shoulder line and the neck line (shoulder midpoint -> nose);
each visible wrist is a dot, RED with a line to the nose when within 1 shoulder width of it (the "at face"
primitive), GREEN otherwise. Side panel: the per-frame posture numbers (body.py), the per-second hand primitives
and the 20 s report exactly as perceive.py would send it to the LLM (which hand cues count as evidence in this
setting), and the self-report. Strip underneath, over the whole recording: self-reported boredom / enjoyment,
the model's boredom / enjoyment, the hand-to-face distance (dashed line = the 1 shoulder-width threshold) with
still-at-face seconds shaded, and the seconds with active hands. Frames are repeated to follow the true clock.

  python src/overlay_body.py DIPSEER/group_03/experiment_03/subject_15 --find           # list moments worth showing
  python src/overlay_body.py DIPSEER/group_03/experiment_03/subject_15 --start 60 --seconds 30
  python src/overlay_body.py DIPSEER/group_03/experiment_03/subject_15 --png 120 --face # one still for a report
Output: <data>/overlays/<rec>_body.mp4 (or .png). The setting is taken from the experiment (--setting overrides).
"""
import argparse, subprocess, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dipser
from perceive import (AFFECTS, AT_FACE, NOSE, SH_L, SH_R, VISIBLE, WR_L, WR_R, CUES, dipser_keypoints, draw_gaze,
                      load_rec, score, window_report)

OUT_FPS = 10
STRIP_H = 170
EXP_SETTING = {2: "discussion", 3: "lecture", 5: "lecture", 8: "hands_on"}   # exp4: no validated hand cue yet
UPPER = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (15, 17), (15, 19), (15, 21), (17, 19),
         (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24)]
FACE_PTS = range(0, 11)
SELF_NAMES = {1: "BORED", 2: "despair", 3: "shame", 4: "anxiety", 5: "anger", 6: "relief", 7: "pride", 8: "hope",
              9: "ENJOYING"}                         # DIPSER self-report codes (dipser_train.SELF_EMOTIONS)
WHITE, GREY, RED, GREEN, CYAN, YELLOW = (255, 255, 255), (150, 150, 150), (60, 60, 255), (80, 220, 80), \
    (255, 220, 0), (0, 220, 255)


def put(img, s, org, color=WHITE, scale=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_body(frame, kp):
    """Skeleton + shoulder / neck lines + wrists coloured by the at-face rule. kp (33, 4), NaN = no pose."""
    h, w = frame.shape[:2]
    if not np.isfinite(kp[NOSE, 0]):
        put(frame, "no body pose", (8, h - 10), RED)
        return
    P = lambda i: (int(kp[i, 0] * w), int(kp[i, 1] * h))
    vis = lambda i: kp[i, 3] >= VISIBLE
    for a, b in UPPER:
        if vis(a) and vis(b):
            cv2.line(frame, P(a), P(b), GREY, 2, cv2.LINE_AA)
    for i in FACE_PTS:
        if vis(i):
            cv2.circle(frame, P(i), 2, GREY, -1)
    sw = np.hypot((kp[SH_L, 0] - kp[SH_R, 0]) * w, (kp[SH_L, 1] - kp[SH_R, 1]) * h)
    mid = ((P(SH_L)[0] + P(SH_R)[0]) // 2, (P(SH_L)[1] + P(SH_R)[1]) // 2)
    cv2.line(frame, P(SH_L), P(SH_R), YELLOW, 3, cv2.LINE_AA)
    cv2.line(frame, mid, P(NOSE), YELLOW, 1, cv2.LINE_AA)
    for i in (WR_L, WR_R):
        if not vis(i):
            continue
        d = np.hypot((kp[i, 0] - kp[NOSE, 0]) * w, (kp[i, 1] - kp[NOSE, 1]) * h) / max(sw, 1)
        col = RED if d < AT_FACE else GREEN
        if d < AT_FACE:
            cv2.line(frame, P(i), P(NOSE), col, 2, cv2.LINE_AA)
        cv2.circle(frame, P(i), 8, col, -1)
        cv2.circle(frame, P(i), 8, (0, 0, 0), 1)
    cv2.circle(frame, P(NOSE), 4, WHITE, -1)


def panel_lines(f, S, rep, sec, setting):
    """(text, colour) lines for the side panel at one frame."""
    L = [(f"t {f.t:6.1f} s   setting: {setting}", WHITE), ("", WHITE), ("POSTURE (this frame, body.py)", CYAN)]
    if f.body_detected == 1:
        L += [(f"shoulder width {f.shoulder_w:.3f} of image (lean in +)", WHITE),
              (f"shoulder tilt {f.shoulder_tilt:+5.1f} deg | head lean {f.head_lean:+.2f} sw", WHITE),
              (f"neck {f.neck:.2f} sw (small = sunk / slumped)", WHITE),
              (f"hand-to-face {f.hand_face:.2f} sw | wrists visible {f.hands_visible:.0f}",
               RED if f.hand_face < AT_FACE else WHITE)]
    else:
        L += [("no body pose on our student", RED)]
    L += [("", WHITE), ("HANDS (this second)", CYAN)]
    if sec in S.index:
        r = S.loc[sec]
        yn = lambda v: "n/a" if pd.isna(v) else ("yes" if v == 1 else "no")
        L += [(f"at face {yn(r.at_face)} | still at face {yn(r.still_at_face)} | still {yn(r.hands_still)}",
               RED if r.still_at_face == 1 else WHITE),
              (f"wrist speed {'n/a' if pd.isna(r.speed) else f'{r.speed:.2f}'} sw/s -> active {yn(r.active)}",
               GREEN if r.active == 1 else WHITE)]
    L += [("", WHITE), ("REPORT TO THE LLM (last 20 s)", CYAN)]
    if rep is None or rep["warming_up"]:
        L += [("warming up (affect needs 20 s of baseline)", GREY)]
    if rep is not None:
        a, hd = rep["affect"], rep["hands"]
        pct = lambda v: "n/a" if v is None else f"{v:.0%}"
        L += [(f"boredom   {a['boredom']:.2f} ({a['boredom_vs_own']:+.1f} sd vs own)", WHITE),
              (f"enjoyment {a['enjoyment']:.2f} ({a['enjoyment_vs_own']:+.1f} sd vs own)", WHITE),
              (f"at face {pct(hd['at_face'])} | longest still at face {hd['at_face_still_s']:.0f} s", WHITE),
              (f"active {pct(hd['active'])} | hands in view {pct(hd['in_view'])}", WHITE)]
        ev = [e for e in rep["evidence"] if e["cue"] not in AFFECTS]
        L += [(f"evidence: {e['cue']} = {e['value']} -> {e['means']}", YELLOW) for e in ev] or \
             [("no hand cue is evidence in this setting", GREY)]
    L += [("", WHITE), ("SELF-REPORT (ground truth)", CYAN)]
    if pd.notna(f.emo_self):
        lab = SELF_NAMES.get(int(f.emo_self), f"code {int(f.emo_self)}")
        L += [(lab, RED if lab == "BORED" else GREEN if lab == "ENJOYING" else WHITE)]
    else:
        L += [("none", GREY)]
    return L


def make_strip(S, fr, width, x0):
    """Timeline over the whole recording; returns (image, t -> x)."""
    img = np.zeros((STRIP_H, width, 3), np.uint8)
    T = max(fr.t.iloc[-1], 1)
    X = lambda t: (x0 + np.asarray(t) / T * (width - x0 - 10)).astype(int)
    rows = [("self-report", 8, 24), ("model", 34, 70), ("hand-face", 76, 136), ("active", 142, 154)]
    for name, y0, y1 in rows:
        put(img, name, (6, (y0 + y1) // 2 + 5), GREY, 0.42)
    sec = fr.t.astype(int)
    es = fr.groupby(sec).emo_self.first()
    for t, v in es.items():                                   # self-report band
        if pd.notna(v) and int(v) in (1, 9):
            cv2.rectangle(img, (int(X(t)), 8), (int(X(t + 1)), 24), RED if int(v) == 1 else GREEN, -1)
    # model probabilities (20 s mean), each stretched to its own range so the changes are visible
    for col, c, y_lab in (("p_boredom", RED, 44), ("p_enjoyment", GREEN, 64)):
        p = S[col].where(~S.warming_up).rolling(20, min_periods=1).mean()
        if p.notna().sum() < 2:
            continue
        lo, hi = p.min(), max(p.max(), p.min() + 1e-3)
        pts = [(int(X(t)), int(70 - (v - lo) / (hi - lo) * 36)) for t, v in p.items() if pd.notna(v)]
        cv2.polylines(img, [np.array(pts)], False, c, 1, cv2.LINE_AA)
        put(img, f"{col[2:]} {lo:.2f}-{hi:.2f}", (width - 175, y_lab), c, 0.38)
    hf = fr.hand_face.where(fr.body_detected == 1).groupby(sec).mean()  # hand-to-face distance, capped at 3
    for t, v in S.still_at_face.items():
        if v == 1:
            cv2.rectangle(img, (int(X(t)), 76), (int(X(t + 1)), 136), (40, 40, 120), -1)
    y = lambda v: int(136 - min(v, 3) / 3 * 60)
    for xx in range(x0, width - 10, 8):
        cv2.line(img, (xx, y(AT_FACE)), (xx + 4, y(AT_FACE)), RED, 1)
    pts = [(int(X(t)), y(v)) for t, v in hf.items() if pd.notna(v)]
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts)], False, CYAN, 1, cv2.LINE_AA)
    for t, v in S.active.items():
        if v == 1:
            cv2.rectangle(img, (int(X(t)), 142), (int(X(t + 1)), 154), GREEN, -1)
    return img, X


def find_moments(S, top=3):
    """Print the longest still-hand-at-face runs and the most active stretches (to pick --png / --start)."""
    def runs(x):
        out, start = [], None
        for t, v in x.items():
            if v == 1 and start is None:
                start = t
            if v != 1 and start is not None:
                out.append((t - start, start, t))
                start = None
        if start is not None:
            out.append((x.index[-1] + 1 - start, start, x.index[-1] + 1))
        return sorted(out, reverse=True)[:top]
    print("still hand at face (longest runs):", ", ".join(f"{a}-{b} s ({n} s)" for n, a, b in runs(S.still_at_face))
          or "none")
    act = S.active.fillna(0).rolling(10, min_periods=1).mean()
    best = act.sort_values(ascending=False)
    picks = []
    for t in best.index:
        if all(abs(t - p) > 20 for p in picks):
            picks.append(t)
        if len(picks) == top:
            break
    print("hands active (10 s stretches ending at):", ", ".join(f"{t} s ({act[t]:.0%})" for t in picks))
    sm = S.p_boredom.where(~S.warming_up)
    print(f"model boredom highest at {sm.idxmax()} s, lowest at {sm.idxmin()} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rec", help="recording path under videos/, e.g. DIPSEER/group_03/experiment_03/subject_15")
    ap.add_argument("--data", default="data/dipser")
    ap.add_argument("--model", default="data/models/perceive.joblib")
    ap.add_argument("--setting", default="", help=f"one of {', '.join(CUES)} (default: from the experiment)")
    ap.add_argument("--out", help="output file (default: <data>/overlays/<rec>_body.mp4 / .png)")
    ap.add_argument("--start", type=float, default=0, help="start time in s")
    ap.add_argument("--seconds", type=float, default=0, help="length in s; 0 = to the end")
    ap.add_argument("--png", type=float, help="save only the frame at this time (s) as a PNG")
    ap.add_argument("--face", action="store_true", help="also draw the face landmarks and gaze / head arrows")
    ap.add_argument("--find", action="store_true", help="only list moments worth showing, then stop")
    a = ap.parse_args()
    import joblib

    root, rec = Path(a.data), Path(a.rec)
    exp = int(dipser.REC_RE.search(rec.as_posix()).group(2))
    setting = a.setting or EXP_SETTING.get(exp, "unknown")
    M = joblib.load(a.model)
    fr = load_rec(rec, root)
    P = dipser_keypoints(fr, rec, root)
    if P is None:
        sys.exit(f"no pose.npz for {rec}: run extract_pose.py first")
    S = score(fr, P, M)
    if a.find:
        find_moments(S)
        return
    lms = {}
    if a.face:
        z = np.load(root / "features" / rec / "images.npz")
        lms = dict(zip(z["frame_idx"].tolist(), z["landmarks"]))
    if exp in M["experiments"]:
        print(f"note: experiment {exp} is in the affect model's training data (in-sample)")

    cap = cv2.VideoCapture(str(root / "videos" / rec / "images.mp4"))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    PANEL_W = 540
    H = max(h, 470)
    strip, X = make_strip(S, fr, w + PANEL_W, 90)
    reps = {}
    out = Path(a.out) if a.out else root / "overlays" / f"{rec}_body.{'png' if a.png is not None else 'mp4'}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.png is not None:
        a.start = a.png
    t_end = a.start + a.seconds if a.seconds > 0 else np.inf
    by_idx = fr.reset_index(drop=True)
    row_of = dict(zip(fr.frame_idx.tolist(), range(len(fr))))
    writer, written, i = None, 0, -1
    while True:
        ok, frame = cap.read()
        i += 1
        if not ok:
            break
        if i not in row_of:
            continue
        k = row_of[i]
        f = by_idx.iloc[k]
        if f.t < a.start:
            continue
        if f.t > t_end:
            break
        if a.face:
            lm = lms.get(i)
            if f.face_detected == 1 and lm is not None and np.isfinite(lm).all():
                for x, y in lm.astype(int):
                    cv2.circle(frame, (x, y), 1, (255, 255, 0), -1)
                draw_gaze(frame, dict(lm=lm, f=f.to_dict()), 1.0)
        draw_body(frame, P[k])
        sec = int(f.t)
        if sec not in reps:
            reps[sec] = window_report(S, sec, 20, setting, "") if sec >= 1 else None
        panel = np.zeros((H, PANEL_W, 3), np.uint8)
        for j, (txt, col) in enumerate(panel_lines(f, S, reps[sec], sec, setting)):
            put(panel, txt, (10, 22 + 21 * j), col, 0.45)
        top = np.zeros((H, w, 3), np.uint8)
        top[:h] = frame
        s = strip.copy()
        x = int(X(f.t))
        cv2.line(s, (x, 0), (x, STRIP_H - 6), WHITE, 1)
        canvas = np.vstack([np.hstack([top, panel]), s])
        if a.png is not None:
            cv2.imwrite(str(out), canvas)
            print(f"wrote {out} (t = {f.t:.1f} s, setting {setting})")
            return
        if writer is None:
            hh, ww = canvas.shape[:2]
            writer = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                       "-s", f"{ww}x{hh}", "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264",
                                       "-pix_fmt", "yuv420p", "-crf", "23", str(out)], stdin=subprocess.PIPE)
        nxt = fr.t.iloc[k + 1] if k + 1 < len(fr) else f.t + 0.1
        for _ in range(max(1, round((nxt - f.t) * OUT_FPS))):    # repeat to follow the true clock
            writer.stdin.write(np.ascontiguousarray(canvas).tobytes())
            written += 1
    cap.release()
    if writer is None:
        sys.exit("no frames in the requested time range")
    writer.stdin.close()
    writer.wait()
    print(f"wrote {out} ({written / OUT_FPS:.0f} s of video, setting {setting})")


if __name__ == "__main__":
    main()
