"""Record a demo session: raw webcam video + your own self-report, with NO model output on screen (seeing the
model's boredom estimate would bias what you report). Analyse afterwards with perceive.py video --selfreport.

Keys (the preview window needs focus; a video playing in a browser behind it keeps playing):
  b bored   e enjoying   n neither        SELF-CAUGHT: press when you notice your state CHANGE (change points),
                                          and once at the start
  1-9       phase marker (e.g. 1 engaging video, 2 boring video); preview window only (in YouTube 1-9 seeks)
  q / Esc   stop
--probe 90-120  PROBE-CAUGHT experience sampling (Bosch & D'Mello 2021): every 90-120 s (uniform jitter, so you
            cannot anticipate it), whatever you pressed, a sound + on-screen prompt asks how you feel RIGHT NOW (one
            key: b / e / n). Skipped and redrawn if you pressed b/e/n in the last --probe-skip s (it would only
            repeat that). The prompt time is logged (state=probe, source=prompt) so perceive.py can score the model
            on the 10 s ending 4 s before it and mask the 10 s after it (the beep can re-engage you).
--global-keys   b / e / n work whichever window has focus (e.g. while you click around YouTube); they still reach
            the browser too, where they do nothing. Needs pynput and, on macOS, System Settings > Privacy &
            Security > Input Monitoring (and Accessibility) for the app running this (VS Code or Terminal).

Writes <out>.mp4 (constant --fps; frames are repeated or dropped so video time = wall-clock time, and the
self-report times line up with the video) and <out>.selfreport.csv: t (s from the first frame), state, source
(press / probe / phase / prompt). The log is rewritten after every key, so a crash loses nothing.

--review VIDEO  replay a recording afterwards and mark change points again -> <video>.retro.csv (space pause,
                j back 10 s). Keep it separate from the in-the-moment log: watching your own face pulls you toward
                labelling what you SEE rather than what you FELT (the DIPSER expert-vs-self finding).

  python src/record_session.py --out data/demo/practice --probe 10-20          # 1 min practice
  python src/record_session.py --out data/demo/session1 --probe 90-120 --global-keys
  python src/perceive.py video data/demo/session1.mp4 --setting lecture \\
      --selfreport data/demo/session1.selfreport.csv
  python src/record_session.py --review data/demo/session1.mp4 --speed 2
"""
import argparse, queue, random, shutil, subprocess, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

STATES = {ord("b"): "bored", ord("e"): "enjoying", ord("n"): "neutral"}
KEYS_HELP = "b bored  e enjoying  n neither | 1-9 phase | q stop"
SOUND = "/System/Library/Sounds/Tink.aiff"


def beep():
    if Path(SOUND).exists() and shutil.which("afplay"):
        subprocess.Popen(["afplay", SOUND])
    else:
        print("\a", end="", flush=True)


def text(img, s, org, scale=0.55, color=(255, 255, 255)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def preview(frame, lines, prompt=None, width=520):
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (width, int(h * width / w)))
    for i, s in enumerate(lines):
        text(img, s, (8, 22 + 22 * i))
    if prompt:
        y = img.shape[0] // 2
        cv2.rectangle(img, (0, y - 30), (width, y + 15), (0, 0, 160), -1)
        text(img, prompt, (12, y), 0.75)
    return img


def save_log(rows, path):
    pd.DataFrame(rows, columns=["t", "state", "source"]).sort_values("t", kind="stable").to_csv(
        path, index=False, float_format="%.2f")


def handle_key(k, t, rows, path, probing):
    """-> (new state or None, phase or None)."""
    if k in STATES:
        rows.append((t, STATES[k], "probe" if probing else "press"))
    elif ord("1") <= k <= ord("9"):
        rows.append((t, f"phase{chr(k)}", "phase"))
    else:
        return None, None
    save_log(rows, path)
    print(f"  {t:7.1f} s  {rows[-1][1]} ({rows[-1][2]})", flush=True)
    return (STATES.get(k), None if k in STATES else chr(k))


def probe_range(s):
    lo, _, hi = s.partition("-")
    return (float(lo), float(hi or lo)) if lo else None


def global_keys():
    """b / e / n from any app -> a queue of key codes (None if pynput is missing or not permitted)."""
    try:
        from pynput import keyboard
    except ImportError:
        print("--global-keys: pip install pynput; using the preview window's keys")
        return None
    q = queue.Queue()

    def on_press(key):
        c = getattr(key, "char", None)
        if c and ord(c.lower()) in STATES:
            q.put(ord(c.lower()))
    keyboard.Listener(on_press=on_press, daemon=True).start()   # listen-only tap: needs Input Monitoring only
    time.sleep(0.3)
    try:
        import Quartz
        allowed = Quartz.CGPreflightListenEventAccess()
    except Exception:
        allowed = True
    if allowed:
        print("--global-keys: on (ignore pynput's 'not trusted' line: that is Accessibility, needed only to block keys)")
    else:
        print("--global-keys: macOS has not allowed this app to read keys (System Settings > Privacy & Security > "
              "Input Monitoring: add VS Code / Terminal, then quit and reopen it).\n"
              "  Until then b / e / n only work in the preview window.")
    return q


def record(a):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    video, log_path = out.with_suffix(".mp4"), out.with_suffix(".selfreport.csv")
    if (video.exists() or log_path.exists()) and not a.overwrite:
        sys.exit(f"{video} or its log exists: use another --out (or --overwrite)")
    probe = probe_range(a.probe)
    gq = global_keys() if a.global_keys else None
    cap = cv2.VideoCapture(int(a.camera))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    ok, frame = cap.read()
    for _ in range(30):                                        # the camera can take a moment to deliver a frame
        if ok:
            break
        time.sleep(0.1)
        ok, frame = cap.read()
    if not ok:
        sys.exit("cannot read the camera: is another app using it? (macOS: System Settings > Privacy & Security > "
                 "Camera must list the app running this)")
    h, w = frame.shape[:2]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "20", "-pix_fmt", "yuv420p", str(video)], stdin=subprocess.PIPE)
    print(f"recording {w}x{h} -> {video}\n{KEYS_HELP}" + (f" | probes every {probe[0]:.0f}-{probe[1]:.0f} s"
                                                          if probe else ""))
    win = "record + self-report"
    cv2.namedWindow(win)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)      # stays visible over the browser
    rows, state, phase, written, probing = [], None, None, 0, False
    last_press = -1e9
    next_probe = random.uniform(*probe) if probe else float("inf")
    t0 = time.time()
    try:
        while ok:
            t = round(time.time() - t0, 2)
            for _ in range(int(t * a.fps) + 1 - written):     # repeat frames to keep video time = wall time
                ff.stdin.write(frame.tobytes())
                written += 1
            if not probing and t >= next_probe:
                if t - last_press < a.probe_skip:              # you just told us: redraw instead of asking again
                    next_probe = t + random.uniform(*probe)
                else:
                    probing = True
                    rows.append((t, "probe", "prompt"))
                    save_log(rows, log_path)
                    print(f"  {t:7.1f} s  probe", flush=True)
                    beep()
            lines = [f"REC {int(t) // 60:02d}:{int(t) % 60:02d}   you: {state or '(press b / e / n)'}"
                     + (f"   phase {phase}" if phase else ""), KEYS_HELP]
            cv2.imshow(win, preview(frame, lines, "How do you feel RIGHT NOW?  b / e / n" if probing else None))
            keys = [cv2.waitKey(1) & 0xFF]
            if gq is not None:                                 # b/e/n come from the listener (also when focused)
                keys = [k for k in keys if k not in STATES]
                while not gq.empty():
                    keys.append(gq.get())
            for k in keys:
                if k in (ord("q"), 27):
                    raise KeyboardInterrupt
                was_probe = probing
                new, ph = handle_key(k, t, rows, log_path, probing)
                if new:
                    state, probing = new, False
                    if was_probe:
                        next_probe = t + random.uniform(*probe)
                    else:
                        last_press = t
                phase = ph or phase
            ok, frame = cap.read()
    except KeyboardInterrupt:
        pass
    cap.release()
    ff.stdin.close()
    ff.wait()
    cv2.destroyAllWindows()
    if not rows:
        save_log(rows, log_path)
    n_probe = sum(r[2] == "probe" for r in rows)
    print(f"{written / a.fps:.0f} s of video -> {video}\n{len(rows)} entries ({n_probe} probe answers) -> {log_path}")


def review(a):
    video = Path(a.review)
    log_path = video.with_suffix(".retro.csv")
    cap = cv2.VideoCapture(str(video))
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, state, i, paused = [], None, -1, False
    clock, last = 0.0, time.time()                            # video seconds played (pauses excluded)
    ok, frame = False, None
    print(f"reviewing {video} at x{a.speed}: b / e / n at each change, space pause, j back 10 s, q stop")
    while True:
        now = time.time()
        if not paused:
            clock += (now - last) * a.speed
        last = now
        while i < min(int(clock * fps), n - 1):               # skip what the display could not keep up with
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
        if not ok or i >= n - 1:
            break
        t = round(i / fps, 2)
        lines = [f"REVIEW {int(t) // 60:02d}:{int(t) % 60:02d}  x{a.speed}{'  PAUSED' if paused else ''}   "
                 f"you: {state or '(press b / e / n)'}", "b e n at each change | space pause | j back 10 s | q"]
        cv2.imshow("review", preview(frame, lines))
        k = cv2.waitKey(max(1, int(500 / (fps * a.speed)))) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            paused = not paused
        elif k == ord("j"):
            clock = max(0.0, t - 10)
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(clock * fps))
            i = int(clock * fps) - 1
        elif k in STATES:
            state = STATES[k]
            rows.append((t, state, "retro"))
            save_log(rows, log_path)
            print(f"  {t:7.1f} s  {state}", flush=True)
    cap.release()
    cv2.destroyAllWindows()
    print(f"{len(rows)} entries -> {log_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=time.strftime("data/demo/session_%Y%m%d_%H%M%S"),
                    help="path without extension; writes .mp4 and .selfreport.csv")
    ap.add_argument("--camera", default="0")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--probe", default="", help="LO-HI: probe every LO-HI s, uniform jitter (e.g. 90-120; '' = never)")
    ap.add_argument("--probe-skip", type=float, default=15, help="skip a probe due within this many s of a b/e/n press")
    ap.add_argument("--global-keys", action="store_true", help="b / e / n from any window (pynput; macOS permission)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--review", default="", help="a recorded video: mark change points afterwards")
    ap.add_argument("--speed", type=float, default=2.0, help="review playback speed")
    a = ap.parse_args()
    review(a) if a.review else record(a)


if __name__ == "__main__":
    main()
