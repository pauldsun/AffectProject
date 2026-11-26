"""Hand labels for the room-camera ("context") attention and hands detector.

A label is one student at one moment (every --every s), keyed by student and wall-clock time, not by camera: the
same label then holds for every camera that sees that student (cross-view experiments).

  python src/activity_label.py whoswho --group 2 --experiment 8               # each student's desk-camera face + number
  python src/activity_label.py seats   --group 2 --experiment 8 --camera 5    # draw a box per student, type their number
                                                     [--at 0.9]  # show another moment if someone is blocked mid-session
  python src/activity_label.py seats   --group 2 --experiment 8 --camera 3 --use 16   # label subject 16 from camera 3
  python src/activity_label.py label   --group 2 --experiment 8               # gaze + hands, each student every 10 s
  python src/activity_label.py label   --group 2 --experiment 8 --relabel 0.1 # blind second pass on 10% of them
  python src/activity_label.py label   --group 2 --experiment 8 --redo 1      # their box was on the wrong person
  python src/activity_label.py label   --group 2 --experiment 8 --review peer # relabel only the gaze=peer moments
  python src/activity_label.py summary                                         # class counts + self-agreement (kappa)

Gaze (what the student's attention is on):
  1 instructor  whoever or whatever is teaching: teacher, board, slides (in HRI: the robot or tutor)
  2 task        task materials, anyone's: own, shared or a teammate's robot, cards, laptop, paper (head down to them)
  3 peer        a classmate themselves: face or upper body - talking, listening, reacting (head toward a person)
                Whose work it is does not matter for gaze; hands says whether they are doing it (task + working)
                or watching others do it (task + idle)
  4 phone       their phone
  5 away        anything else: window, ceiling, behind them, eyes closed, head down on their arms
  0 can't tell  face/head hidden or out of frame
Hands:
  q working     handling task materials (touching the robot or cards, typing, writing)
  w idle        resting, still, not handling anything (whether that is fine depends on gaze and setting)
  f fidgeting   small repeated movements with no task purpose: tapping, twirling hair or a pen, fiddling with a
                sleeve, cap or bottle, rubbing hands, absent-mindedly turning task materials over
  e phone       holding or using a phone
  r can't tell  hands not visible
  t             toggles "teacher within reach" for this moment
In the label window: ENTER save and next | BACKSPACE back one | s skip this student | ESC save and quit.
The clip loops; a label describes the whole ~2 s clip, not a single frame.

Files (under --out, default data/dipser/activity):
  seats/g<G>_e<E>.json   {camera: {"size": [w, h], "boxes": {subject: [x, y, w, h]}}}
  seats/g<G>_e<E>_<camera>.jpg  the boxes drawn on the frame, to check them
  whoswho/g<G>_e<E>.jpg  desk-camera faces with subject numbers
  labels.csv             group, experiment, subject, camera, t (clock s), gaze, hands, teacher_near, pass, labelled_at
"""
import argparse, json, math, random, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

GAZE = {"1": "instructor", "2": "task", "3": "peer", "4": "phone", "5": "away", "0": "cant_tell"}
HANDS = {"q": "working", "w": "idle", "f": "fidgeting", "e": "phone", "r": "cant_tell"}
COLS = ["group", "experiment", "subject", "camera", "t", "gaze", "hands", "teacher_near", "pass", "labelled_at"]
WIN = "activity labels"
ENTER, ESC, BACKSPACE = (13, 10), 27, (8, 127)


# ---------- paths and video ----------
def session(a):
    return Path(a.data) / "videos" / "DIPSEER" / f"group_{a.group:02d}" / f"experiment_{a.experiment:02d}"


def tag(a):
    return f"g{a.group}_e{a.experiment}"


def cam_name(c):
    return f"context_cam_{int(c):02d}"


def frame_at(mp4, at=0.5):
    """The frame at this share of the video (0 = start, 0.5 = middle, 1 = end)."""
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(n - 1, int(at * n)))
    ok, f = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"cannot read {mp4}")
    return f


def load_seats(a):
    p = Path(a.out) / "seats" / f"{tag(a)}.json"
    return p, (json.loads(p.read_text()) if p.exists() else {})


def draw_boxes(img, boxes, hi=None):
    for s, (x, y, w, h) in boxes.items():
        col = (0, 0, 255) if s == hi else (0, 220, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
        cv2.rectangle(img, (x, y), (x + 34, y + 22), (0, 0, 0), -1)
        cv2.putText(img, s, (x + 3, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return img


def show_file(p):
    print(p)
    if sys.platform == "darwin":
        subprocess.run(["open", str(p)])


# ---------- whoswho ----------
def cmd_whoswho(a):
    """Desk-camera faces with subject numbers, to tell who is who in the room cameras."""
    subs = sorted(session(a).glob("subject_*/images.mp4"))
    if not subs:
        sys.exit(f"no desk-camera videos in {session(a)}")
    W, H, ncol = 320, 240, 5
    sheet = np.zeros((math.ceil(len(subs) / ncol) * H, ncol * W, 3), np.uint8)
    for k, mp4 in enumerate(subs):
        im = cv2.resize(frame_at(mp4), (W, H))
        s = str(int(mp4.parent.name.split("_")[1]))
        cv2.rectangle(im, (0, 0), (150, 30), (0, 0, 0), -1)
        cv2.putText(im, f"subject {s}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        r, c = divmod(k, ncol)
        sheet[r * H:(r + 1) * H, c * W:(c + 1) * W] = im
    p = Path(a.out) / "whoswho" / f"{tag(a)}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), sheet)
    show_file(p)


# ---------- seats ----------
class SeatEditor:
    """Everything in one window: drag a box, type the subject number, ENTER. Each box is saved right away."""
    HELP = "drag a box | type subject number + ENTER | BACKSPACE fix | u undo last box | ESC done"

    def __init__(self, frame, boxes, everyone, other_boxed, save):
        self.frame, self.boxes, self.everyone, self.other, self.save = frame, boxes, everyone, other_boxed, save
        self.s = 1280 / frame.shape[1]                     # shown at 1280 px wide; boxes are stored in video pixels
        self.start = self.cur = self.pending = None
        self.typed, self.undo, self.msg = "", [], ""

    def on_mouse(self, ev, x, y, *_):
        x, y = int(x / self.s), int(y / self.s)
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.start, self.cur, self.pending, self.typed = (x, y), (x, y), None, ""
        elif ev == cv2.EVENT_MOUSEMOVE and self.start:
            self.cur = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and self.start:
            (x0, y0), self.start = self.start, None
            w, h = abs(x - x0), abs(y - y0)
            if w >= 8 and h >= 8:
                self.pending = [min(x, x0), min(y, y0), w, h]
                self.msg = "now type the subject number for the RED box, then ENTER"

    def on_key(self, key):
        """False = quit."""
        if key == ESC:
            return False
        if key in BACKSPACE:
            if self.typed:
                self.typed = self.typed[:-1]
            elif self.pending:
                self.pending, self.msg = None, "box dropped"
        elif 48 <= key <= 57 and self.pending:
            self.typed += chr(key)
        elif key in ENTER and self.pending and self.typed:
            s = str(int(self.typed))
            self.undo.append((s, self.boxes.get(s)))
            self.boxes[s] = self.pending
            self.save()
            self.pending, self.typed, self.msg = None, "", f"saved subject {s}"
        elif key in ENTER and self.pending:
            self.msg = "type a subject number first"
        elif chr(key).lower() == "u" and self.undo:
            s, old = self.undo.pop()
            if old is None:
                self.boxes.pop(s, None)
            else:
                self.boxes[s] = old
            self.save()
            self.msg = f"undid subject {s}"
        return True

    def render(self):
        img = draw_boxes(self.frame.copy(), self.boxes)
        if self.start and self.cur:
            cv2.rectangle(img, self.start, self.cur, (0, 255, 255), 2)
        if self.pending:
            x, y, w, h = self.pending
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.putText(img, self.typed or "?", (x + 4, y + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        img = cv2.resize(img, None, fx=self.s, fy=self.s)
        missing = sorted(self.everyone - self.other - set(self.boxes), key=int)
        bar = np.full((70, img.shape[1], 3), 25, np.uint8)
        cv2.putText(bar, self.HELP, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        cv2.putText(bar, f"{len(self.boxes)} boxes here | no box on any camera yet: {missing or 'none'}   {self.msg}",
                    (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return np.vstack([img, bar])


def cmd_seats(a):
    """Draw one box per student on a room camera and type their subject number."""
    if a.camera is None:
        sys.exit("--camera is required, e.g. --camera 5")
    cam = cam_name(a.camera)
    if a.use is not None:                                  # label this student from this camera, whatever box is bigger
        p, seats = load_seats(a)
        if str(a.use) not in seats.get(cam, {}).get("boxes", {}):
            sys.exit(f"subject {a.use} has no box on {cam}: draw one first")
        seats.setdefault("_use", {})[str(a.use)] = cam
        p.write_text(json.dumps(seats, indent=1))
        print(f"subject {a.use} will be labelled from {cam}")
        return
    frame = frame_at(session(a) / cam / "images.mp4", a.at)
    p, seats = load_seats(a)
    entry = seats.setdefault(cam, {"size": [frame.shape[1], frame.shape[0]], "boxes": {}})
    if a.clear:
        entry["boxes"] = {}
    check = p.with_name(f"{tag(a)}_{cam}.jpg")

    def save():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(seats, indent=1))
        cv2.imwrite(str(check), draw_boxes(frame.copy(), entry["boxes"]))

    everyone = {str(int(d.name.split("_")[1])) for d in session(a).glob("subject_*")}
    other = {s for c, e in seats.items() if c != cam and not c.startswith("_") for s in e["boxes"]}
    ed = SeatEditor(frame, entry["boxes"], everyone, other, save)
    win = f"seats {tag(a)} {cam}"
    print(f"Box each student whose face or head direction you can see: head, both hands and their desk, generously.\n"
          f"{SeatEditor.HELP}\n(click the window first so it gets your keys)")
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, ed.on_mouse)
    while True:
        cv2.imshow(win, ed.render())
        key = cv2.waitKey(30)
        if key >= 0 and not ed.on_key(key & 0xFF):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # closed with the red button
            break
    cv2.destroyAllWindows(); cv2.waitKey(1)
    save()
    boxed = other | set(entry["boxes"])
    print(f"{cam}: {len(entry['boxes'])} boxes saved. Session: {len(boxed & everyone)}/{len(everyone)} students have a"
          f" box; missing: {sorted(everyone - boxed, key=int) or 'none'}")
    show_file(check)


# ---------- label ----------
class Clips:
    """Short clips around a clock time, cropped to a student's box, plus the full frame for context."""
    def __init__(self, sess, clip):
        self.sess, self.clip, self.caps, self.frames = sess, clip, {}, {}

    def times(self, cam):
        if cam not in self.frames:
            self.frames[cam] = pd.read_csv(self.sess / cam / "images.frames.csv")
        return self.frames[cam]

    def get(self, cam, box, t):
        fr = self.times(cam)
        sel = fr[(fr.time_s >= t - self.clip / 2) & (fr.time_s <= t + self.clip / 2)]
        if sel.empty:
            sel = fr.iloc[[(fr.time_s - t).abs().argmin()]]
        i0, i1 = int(sel.video_frame.iloc[0]), int(sel.video_frame.iloc[-1])
        cap = self.caps.setdefault(cam, cv2.VideoCapture(str(self.sess / cam / "images.mp4")))
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        imgs = []
        for _ in range(i1 - i0 + 1):
            ok, f = cap.read()
            if not ok:
                break
            imgs.append(f)
        if not imgs:
            raise IOError(f"no frames for {cam} at t={t}")
        x, y, w, h = box
        H, W = imgs[0].shape[:2]
        mx, my = int(0.12 * w), int(0.12 * h)
        x0, y0, x1, y1 = max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)
        s = min(560 / (x1 - x0), 480 / (y1 - y0))
        crops = [cv2.resize(f[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) for f in imgs]
        ctx = imgs[len(imgs) // 2].copy()
        cv2.rectangle(ctx, (x, y), (x + w, y + h), (0, 0, 255), 4)
        ctx = cv2.resize(ctx, (480, int(480 * H / W)))
        return crops, ctx


def compose(crop, ctx, head, gaze, hands, teacher):
    ch = max(crop.shape[0], ctx.shape[0])
    canvas = np.full((ch + 130, crop.shape[1] + ctx.shape[1] + 30, 3), 25, np.uint8)
    canvas[:crop.shape[0], :crop.shape[1]] = crop
    canvas[:ctx.shape[0], crop.shape[1] + 30:] = ctx
    y = ch + 22
    put = lambda txt, x, y, col=(220, 220, 220): cv2.putText(canvas, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    put(head, 8, y, (0, 255, 255))
    for row, (title, opts, cur) in enumerate((("gaze ", GAZE, gaze), ("hands", HANDS, hands))):
        x = 8
        put(title, x, y + 28 * (row + 1)); x += 60
        for k, v in opts.items():
            txt = f"{k} {v.replace('_', ' ')}"
            put(txt, x, y + 28 * (row + 1), (0, 255, 0) if v == cur else (160, 160, 160))
            x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] + 22
    put(f"t teacher within reach: {'YES' if teacher else 'no'}    ENTER save   BACKSPACE back   s skip student   ESC quit",
        8, y + 84, (0, 200, 255) if teacher else (160, 160, 160))
    return canvas


def plan(a, seats, labels):
    """(subject, camera, box, t) to label: each student from their largest box, a moment every --every s."""
    best = {}
    for cam, e in seats.items():
        if cam.startswith("_") or (a.camera is not None and cam != cam_name(a.camera)):
            continue
        for s, b in e["boxes"].items():
            if s not in best or b[2] * b[3] > best[s][1][2] * best[s][1][3]:
                best[s] = (cam, b)
    for s, cam in seats.get("_use", {}).items():             # chosen by hand: seats --use S --camera C
        if s in best and a.camera is None and s in seats.get(cam, {}).get("boxes", {}):
            best[s] = (cam, seats[cam]["boxes"][s])
    clips = Clips(session(a), a.clip)
    items = []
    for s, (cam, b) in sorted(best.items(), key=lambda kv: int(kv[0])):
        fr = clips.times(cam)
        ts = fr.time_s.to_numpy()
        for t in np.arange(ts[0] + a.every / 2, ts[-1] - a.clip / 2, a.every):
            if np.any(np.abs(ts - t) <= a.clip / 2):           # skip moments inside a camera gap
                items.append((int(s), cam, b, round(float(t), 3)))
    mine = labels[(labels.group == a.group) & (labels.experiment == a.experiment)]
    key = lambda df, p: set(zip(df[df["pass"] == p].subject.astype(int), df[df["pass"] == p].t.round(3)))
    done1, done2 = key(mine, 1), key(mine, 2)
    if not a.relabel:
        return [it for it in items if (it[0], it[3]) not in done1], 1, clips
    pool = [it for it in items if (it[0], it[3]) in done1 and (it[0], it[3]) not in done2]
    random.Random(a.seed).shuffle(pool)
    return pool[:max(0, math.ceil(a.relabel * len(done1)) - len(done2))], 2, clips


def cmd_label(a):
    _, seats = load_seats(a)
    if not seats:
        sys.exit(f"no seat boxes for {tag(a)} yet: run `seats` first")
    lab_path = Path(a.out) / "labels.csv"
    labels = pd.read_csv(lab_path) if lab_path.exists() else pd.DataFrame(columns=COLS)
    review = None
    if a.review:                                           # show only these moments again, e.g. after a rule change
        sel = ((labels.group == a.group) & (labels.experiment == a.experiment) & (labels["pass"] == 1)
               & (labels.gaze == a.review))
        review = set(zip(labels[sel].subject.astype(int), labels[sel].t.round(3)))
        labels = labels[~sel].reset_index(drop=True)
        labels.to_csv(lab_path, index=False)
        print(f"{len(review)} moments labelled gaze={a.review} put back in the queue")
    if a.redo is not None:                                 # e.g. their box was on the wrong person
        drop = (labels.group == a.group) & (labels.experiment == a.experiment) & (labels.subject == a.redo)
        labels = labels[~drop].reset_index(drop=True)
        labels.to_csv(lab_path, index=False)
        print(f"removed {int(drop.sum())} labels of subject {a.redo} in {tag(a)} (both passes)")
    items, pas, clips = plan(a, seats, labels)
    if review is not None:
        items = [it for it in items if (it[0], it[3]) in review]
    print(f"{len(items)} moments to label (pass {pas}){' - blind repeat, order shuffled' if pas == 2 else ''}")
    save = lambda: labels.to_csv(lab_path, index=False)
    lab_path.parent.mkdir(parents=True, exist_ok=True)
    i, saved = 0, []                                       # saved: (item index, label row index) for BACKSPACE
    fps = 5.0
    while 0 <= i < len(items):
        s, cam, box, t = items[i]
        crops, ctx = clips.get(cam, box, t)
        gaze = hands = None
        teacher, k, step = False, 0, None
        head = (f"{tag(a)}  subject {s}  ({cam})   moment {i + 1}/{len(items)}   pass {pas}"
                f"{'  (blind)' if pas == 2 else ''}")
        while step is None:
            cv2.imshow(WIN, compose(crops[k % len(crops)], ctx, head, gaze, hands, teacher))
            k += 1
            key = cv2.waitKey(int(1000 / fps))
            if key < 0:
                continue
            key &= 0xFF
            ch = chr(key).lower() if 32 <= key < 127 else ""
            if ch in GAZE:
                gaze = GAZE[ch]
            elif ch in HANDS:
                hands = HANDS[ch]
            elif ch == "t":
                teacher = not teacher
            elif key in ENTER and gaze and hands:
                labels.loc[len(labels)] = [a.group, a.experiment, s, cam, t, gaze, hands, int(teacher), pas,
                                           time.strftime("%Y-%m-%d %H:%M:%S")]
                saved.append((i, labels.index[-1])); save()
                step = i + 1
            elif key in BACKSPACE and saved:
                j, row = saved.pop()
                labels = labels.drop(row).reset_index(drop=True); save()
                step = j
            elif ch == "s" and pas == 1:
                step = next((j for j in range(i, len(items)) if items[j][0] != s), len(items))
            elif key == ESC:
                step = -1
        i = step
    cv2.destroyAllWindows(); cv2.waitKey(1)
    n = ((labels.group == a.group) & (labels.experiment == a.experiment) & (labels["pass"] == pas)).sum()
    print(f"saved to {lab_path}: {n} pass-{pas} labels for {tag(a)}")


# ---------- summary ----------
def kappa(x, y):
    cats = sorted(set(x) | set(y))
    m = pd.crosstab(pd.Categorical(x, cats), pd.Categorical(y, cats), dropna=False).to_numpy(float)
    n = m.sum()
    po, pe = np.trace(m) / n, (m.sum(0) * m.sum(1)).sum() / n ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def cmd_summary(a):
    p = Path(a.out) / "labels.csv"
    if not p.exists():
        sys.exit("no labels yet")
    d = pd.read_csv(p)
    one = d[d["pass"] == 1]
    print(f"{len(one)} labels, {one.groupby(['group', 'experiment', 'subject']).ngroups} students\n")
    for col in ("gaze", "hands"):
        print(pd.crosstab(one[col], one.experiment, margins=True), "\n")
    print("gaze x hands:\n", pd.crosstab(one.gaze, one.hands), "\n")
    print(f"teacher within reach: {one.teacher_near.mean():.0%} of moments")
    k = ["group", "experiment", "subject", "t"]
    both = one.assign(t=one.t.round(3)).merge(d[d["pass"] == 2].assign(t=lambda x: x.t.round(3)), on=k,
                                                 suffixes=("_1", "_2"))
    if len(both):
        print(f"\nself-agreement on {len(both)} repeated moments: gaze kappa {kappa(both.gaze_1, both.gaze_2):.2f}"
              f" (raw {np.mean(both.gaze_1 == both.gaze_2):.0%}), hands kappa {kappa(both.hands_1, both.hands_2):.2f}"
              f" (raw {np.mean(both.hands_1 == both.hands_2):.0%})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["whoswho", "seats", "label", "summary"])
    ap.add_argument("--group", type=int)
    ap.add_argument("--experiment", type=int)
    ap.add_argument("--camera", type=int, help="seats: which room camera; label: only use this camera's boxes")
    ap.add_argument("--data", default="data/dipser")
    ap.add_argument("--out", default="data/dipser/activity")
    ap.add_argument("--every", type=float, default=10, help="label: seconds between moments")
    ap.add_argument("--clip", type=float, default=2, help="label: seconds of video shown per moment")
    ap.add_argument("--relabel", type=float, help="label: blind second pass on this share of done labels, e.g. 0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--review", help="label: relabel only the moments whose gaze is this value, e.g. peer")
    ap.add_argument("--redo", type=int, help="label: delete this subject's labels in the session first, then label")
    ap.add_argument("--use", type=int, help="seats: label this subject from --camera (when the biggest box is not the best view)")
    ap.add_argument("--at", type=float, default=0.5,
                    help="seats: which moment to show, as a share of the session (0.9 = near the end)")
    ap.add_argument("--clear", action="store_true", help="seats: remove this camera's boxes first")
    a = ap.parse_args()
    if a.command != "summary" and (a.group is None or a.experiment is None):
        sys.exit("--group and --experiment are required")
    {"whoswho": cmd_whoswho, "seats": cmd_seats, "label": cmd_label, "summary": cmd_summary}[a.command](a)


if __name__ == "__main__":
    main()
