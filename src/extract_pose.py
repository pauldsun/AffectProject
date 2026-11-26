"""Our own upper-body pose for every frame of the DIPSER videos (MediaPipe PoseLandmarker, 33 landmarks).

A second pass next to extract_features.py: the face features are not touched. For every recording that has
  videos/<rec>/images.mp4        and   features/<rec>/images.csv   (our face pass, used to pick the right person)
it writes, next to images.csv,
  features/<rec>/pose.csv        frame_idx + body.BODY_COLUMNS (one row per video frame, like images.csv)
  features/<rec>/pose.npz        frame_idx, keypoints (frames, 33, 4) float16: x, y (0-1 of the image), z,
                                 visibility of the chosen person; NaN where no pose was assigned

Which person: classmates sit behind the student, so up to --max-poses poses are found per frame and the one whose
nose lies inside OUR face box (the largest face, from images.csv) is kept; with no face that frame, the person with
the widest shoulders (nearest the camera). See body.pick_person.

dipser_align.py then joins pose.csv on frame_idx and compares our landmarks with the dataset's own body pose.

  python src/extract_pose.py --videos data/dipser/videos --features data/dipser/features --include experiment_03
"""
import argparse, os, sys, time, urllib.request
from pathlib import Path
import cv2, numpy as np, pandas as pd
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from body import BODY_COLUMNS, body_features, empty_body, pick_person

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/"
             "pose_landmarker_full.task")


def landmarker(model, max_poses):
    opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                        running_mode=vision.RunningMode.VIDEO, num_poses=max_poses)
    return vision.PoseLandmarker.create_from_options(opts)


def extract(video, faces, model, max_poses):
    """-> (DataFrame frame_idx + BODY_COLUMNS, keypoints (frames, 33, 4))."""
    faces = faces.set_index("frame_idx")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    rows, kps, i = [], [], 0
    with landmarker(model, max_poses) as lm:                # fresh tracker per video
        while True:
            ok, frame = cap.read()                          # every frame, same numbering as extract_features --fps 0
            if not ok:
                break
            h, w = frame.shape[:2]
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            res = lm.detect_for_video(img, i * 100)          # ms; only needs to increase
            poses = [np.array([[p.x, p.y, p.z, p.visibility] for p in pl], np.float32)
                     for pl in res.pose_landmarks]
            face = None
            if i in faces.index and faces.at[i, "face_detected"] == 1:
                r = faces.loc[i]
                face = (r.face_x * w, r.face_y * h, r.face_size * w)
            j = pick_person(poses, w, h, face)
            if j is None:
                rows.append({"frame_idx": i, **empty_body(len(poses))})
                kps.append(np.full((33, 4), np.nan, np.float32))
            else:
                rows.append({"frame_idx": i, **body_features(poses[j], w, h, len(poses))})
                kps.append(poses[j])
            i += 1
    cap.release()
    if not rows:
        raise IOError(f"no frames decoded from {video}")
    return pd.DataFrame(rows, columns=["frame_idx"] + BODY_COLUMNS), np.stack(kps).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="data/dipser/videos")
    ap.add_argument("--features", default="data/dipser/features", help="our face pass; pose files go here too")
    ap.add_argument("--include", default="", help="only recordings whose path contains this, e.g. experiment_03")
    ap.add_argument("--model", default="data/models/pose_landmarker_full.task", help="downloaded if missing")
    ap.add_argument("--max-poses", type=int, default=4, help="poses searched per frame (classmates behind)")
    ap.add_argument("--overwrite", action="store_true", help="redo recordings that already have pose.csv")
    a = ap.parse_args()

    model = Path(a.model)
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, model)
    videos, feats = Path(a.videos), Path(a.features)
    recs = sorted(p.parent.relative_to(videos) for p in videos.glob("**/images.mp4")
                  if a.include in p.as_posix() and not p.name.startswith("._"))
    print(f"{len(recs)} recordings")
    t_all = time.time()
    for k, rec in enumerate(recs, 1):
        dst, face_csv = feats / rec, feats / rec / "images.csv"
        if not face_csv.exists():
            print(f"[{k}/{len(recs)}] {rec}: no face features, skipped")
            continue
        if (dst / "pose.csv").exists() and not a.overwrite:
            print(f"[{k}/{len(recs)}] {rec}: done already")
            continue
        t0 = time.time()
        try:
            faces = pd.read_csv(face_csv, usecols=["frame_idx", "face_detected", "face_x", "face_y", "face_size"])
            df, kp = extract(videos / rec / "images.mp4", faces, model, a.max_poses)
        except Exception as ex:
            print(f"[{k}/{len(recs)}] {rec}: FAILED {type(ex).__name__}: {ex}")
            continue
        # temp names then rename, .npz first: pose.csv (what marks a recording done) only exists once both are whole
        np.savez_compressed(dst / "pose.tmp.npz", frame_idx=df.frame_idx.to_numpy(), keypoints=kp)
        os.replace(dst / "pose.tmp.npz", dst / "pose.npz")
        df.to_csv(dst / "pose.tmp.csv", index=False, float_format="%.6g")
        os.replace(dst / "pose.tmp.csv", dst / "pose.csv")
        dt = time.time() - t0
        print(f"[{k}/{len(recs)}] {rec}: {len(df)} frames, {dt:.0f} s ({len(df) / dt:.0f} fps) | body on our "
              f"student {df.body_detected.mean():.0%}, hand within 1 shoulder width of the nose "
              f"{(df.hand_face < 1).mean():.0%}")
    print(f"total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
