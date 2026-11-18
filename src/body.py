"""Per-frame upper-body posture features from 33 MediaPipe pose landmarks (shared by extract_pose.py, and by a
live demo later). Every feature uses only the current frame. No mediapipe import here: input is plain arrays.

Only the upper body is used (the desk hides the rest). Distances are in units of the student's own shoulder width
S, so they do not change with how far the student sits from the camera; positions are fractions of the image.

  body_detected   1 if a pose was assigned to our student in this frame, else 0 (all other columns NaN)
  n_bodies        poses found in the frame (classmates behind count too)
  shoulder_w      S / image width: leaning toward (+) or away from (-) the camera
  shoulder_x      shoulder midpoint, 0-1 across the image: shifting sideways
  shoulder_y      shoulder midpoint, 0-1 down the image: slumping down in the seat
  shoulder_tilt   degrees, + = the image-right shoulder lower: leaning to one side
  neck            (shoulder midpoint y - nose y) / S: head held up (large) vs sunk between the shoulders (small)
  head_lean       (nose x - shoulder midpoint x) / S: head leaning sideways relative to the body
  hand_face       distance from the nose to the nearer visible wrist / S, capped at 3 (no visible wrist = 3):
                  small = chin or cheek resting on a hand, a classic boredom / fatigue posture
  hands_visible   number of wrists MediaPipe considers visible (0-2): hands up on the desk / near the face
"""
import numpy as np

BODY_COLUMNS = ["body_detected", "n_bodies", "shoulder_w", "shoulder_x", "shoulder_y", "shoulder_tilt",
                "neck", "head_lean", "hand_face", "hands_visible"]

NOSE, SH_L, SH_R, WR_L, WR_R = 0, 11, 12, 15, 16          # MediaPipe pose landmark indices
VISIBLE = 0.5                                              # MediaPipe visibility threshold for "in view"
HAND_CAP = 3.0


def empty_body(n_bodies=0):
    f = dict.fromkeys(BODY_COLUMNS, np.nan)
    f["body_detected"], f["n_bodies"] = 0.0, float(n_bodies)
    return f


def body_features(kp, w, h, n_bodies=1):
    """kp: (33, 4) x, y (0-1 of the image), z, visibility for ONE person -> dict of BODY_COLUMNS."""
    f = empty_body(n_bodies)
    px = kp[:, :2] * [w, h]                                # pixels, so x and y share a unit
    l, r, nose = px[SH_L], px[SH_R], px[NOSE]
    S = np.linalg.norm(l - r)
    if not np.isfinite(S) or S < 1:
        return f
    mid = (l + r) / 2
    # image-right shoulder minus image-left shoulder, so the sign does not depend on which way the person faces
    right, left = (l, r) if l[0] > r[0] else (r, l)
    d = [np.linalg.norm(px[i] - nose) / S for i in (WR_L, WR_R) if kp[i, 3] >= VISIBLE]
    f.update(body_detected=1.0, shoulder_w=S / w, shoulder_x=mid[0] / w, shoulder_y=mid[1] / h,
             shoulder_tilt=float(np.degrees(np.arctan2(right[1] - left[1], right[0] - left[0]))),
             neck=(mid[1] - nose[1]) / S, head_lean=(nose[0] - mid[0]) / S,
             hand_face=min(min(d), HAND_CAP) if d else HAND_CAP, hands_visible=float(len(d)))
    return f


def pick_person(poses, w, h, face=None):
    """Index of OUR student among the poses (each (33, 4)), or None.

    face = (cx, cy, side) in pixels from our face pass (the largest face): take the pose whose nose is inside
    that face (within 0.75 * side of its centre). Without a face this frame: the pose with the widest shoulders,
    i.e. the person nearest the camera, the same rule the face pass uses.
    """
    if not poses:
        return None
    noses = np.array([p[NOSE, :2] * [w, h] for p in poses])
    if face is not None:
        dist = np.hypot(noses[:, 0] - face[0], noses[:, 1] - face[1])
        i = int(np.argmin(dist))
        return i if dist[i] <= 0.75 * face[2] else None
    widths = [np.linalg.norm((p[SH_L, :2] - p[SH_R, :2]) * [w, h]) for p in poses]
    return int(np.argmax(widths))
