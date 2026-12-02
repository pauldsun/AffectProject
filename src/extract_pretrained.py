"""Pretrained affect encoders on our own face crops (DIPSER), to compare with the OpenFace backbone embedding.

  hsemotion  HSEmotion enet_b0_8_va_mtl (Savchenko; EfficientNet-B0 trained on AffectNet for 8 emotions + valence
             + arousal), per frame -> features/<rec>/hsemotion.npz
               frame_idx (n,)  embedding (n, 1280) float16 = pooled features before its classifier
               emotion (n, 8) softmax in HSE_EMOTIONS order   valence (n,)  arousal (n,)      NaN where no face
             Runs the ONNX release (plain weights, no pickled code) with onnxruntime, on the CPU by default.
  marlin     MARLIN ViT-B (Cai et al., CVPR 2023; masked autoencoder pretrained on face video, YouTube Faces), per
             second: the last 16 face frames before the END of each second (~2-3 s at DIPSER's 5-9 fps, never
             later frames) -> features/<rec>/marlin.npz
               sec (k,)  embedding (k, 768) float16 = mean over the clip's tokens   NaN where < 8 face frames in 4 s
             Needs `pip install --no-deps marlin-pytorch einops ffmpeg-python av future` (--no-deps keeps numpy
             1.26.4 for openface); downloads into ./.marlin. GPU: --device cuda (Mac: mps, ~7 s of video per s).
Install for hsemotion: pip install onnxruntime "onnx==1.17.0" "numpy==1.26.4"  (newer onnx pulls numpy 2).
  dataset    copy a dataset (dipser_dataset.py) with its seconds_emb.npz swapped for hsemotion or marlin (same rows);
             hsemotion also adds hse_valence_mean, hse_arousal_mean, hse_<emotion>_mean (dipser_train.py group hse)

Face crops come from our pipeline, not the encoders' own detectors: the 98 landmarks in features/<rec>/images.npz
(the student's face, after the background-face fix), squared and enlarged to include the forehead, cut from the
frames of videos/<rec>/images.mp4. Existing outputs are skipped, so an interrupted run resumes.

  python src/extract_pretrained.py hsemotion --include group_03/experiment_03/subject_15   # one recording
  nice -n 10 python src/extract_pretrained.py hsemotion --threads 8                     # all recordings
  nice -n 10 python src/extract_pretrained.py marlin --device cuda
  python src/extract_pretrained.py dataset --emb hsemotion --out data/dipser/dataset_all_hse
"""
import argparse, os, re, sys, time, urllib.request, warnings
from collections import deque
from pathlib import Path
import cv2, numpy as np, pandas as pd

HSE_URL = ("https://github.com/av-savchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/"
           "enet_b0_8_va_mtl.onnx")
HSE_EMOTIONS = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
CLIP, MIN_FACES, WINDOW = 16, 8, 4.0          # MARLIN: frames per clip, fewest real face frames, max look-back (s)


def recordings(root, include, out_name, overwrite):
    feats = root / "features"
    recs = [p.parent.relative_to(feats) for p in sorted(feats.glob("**/images.npz"))
            if re.search(include, p.parent.as_posix()) and (root / "videos" / p.parent.relative_to(feats)
                                                             / "images.mp4").exists()]
    todo = [r for r in recs if overwrite or not (feats / r / out_name).exists()]
    print(f"{len(recs)} recordings with video + landmarks, {len(recs) - len(todo)} done, {len(todo)} to do")
    return todo


def face_boxes(lm, scale=1.25, up=0.1):
    """98 landmarks (n, 98, 2) -> square boxes x1 y1 x2 y2 (n, 4), NaN where no face."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanmin(lm, 1), np.nanmax(lm, 1)
    w, h = (hi - lo).T
    side = scale * np.maximum(w, h)
    cx, cy = (lo[:, 0] + hi[:, 0]) / 2, (lo[:, 1] + hi[:, 1]) / 2 - up * h
    return np.stack([cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2], 1)


def crop(frame, box, size=224):
    """RGB face crop, size x size; edges replicated where the box leaves the frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = np.round(box).astype(int)
    pad = max(0, -x1, -y1, x2 - w, y2 - h)
    if pad:
        frame = cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    return cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)


def face_frames(root, rec):
    """frame_idx of every landmark row, and a generator of (frame_idx, RGB crop) for the frames with a face."""
    z = np.load(root / "features" / rec / "images.npz")
    fi, boxes = z["frame_idx"], face_boxes(z["landmarks"].astype(np.float32))
    want = {int(f): b for f, b in zip(fi, boxes) if np.isfinite(b).all()}
    last = max(want) if want else -1

    def gen():
        cap = cv2.VideoCapture(str(root / "videos" / rec / "images.mp4"))
        i = 0
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            if i in want:
                yield i, crop(frame, want[i])
            i += 1
        cap.release()
    return fi, gen()


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------- HSEmotion
def hse_session(model_dir, threads, device):
    import onnxruntime as ort
    feat = model_dir / "hsemotion_enet_b0_8_va_mtl_feat.onnx"
    if not feat.exists():                     # add the pooled features (input of the final Gemm) as a 2nd output
        import onnx
        model_dir.mkdir(parents=True, exist_ok=True)
        raw = model_dir / "enet_b0_8_va_mtl.onnx"
        if not raw.exists():
            print("downloading", HSE_URL)
            urllib.request.urlretrieve(HSE_URL, raw)
        m = onnx.load(raw)
        head = next(n for n in m.graph.node if m.graph.output[0].name in n.output)
        m.graph.output.append(onnx.helper.make_tensor_value_info(head.input[0], onnx.TensorProto.FLOAT,
                                                                 ["batch_size", 1280]))
        onnx.save(m, feat)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(feat), so, providers=prov)


def run_hsemotion(a):
    root = Path(a.data)
    sess = hse_session(Path(a.models), a.threads, a.device)
    print("onnxruntime providers:", sess.get_providers())
    for j, rec in enumerate(recordings(root, a.include, "hsemotion.npz", a.overwrite), 1):
        t0 = time.perf_counter()
        fi, frames = face_frames(root, rec)
        row = {int(f): i for i, f in enumerate(fi)}
        n = len(fi)
        out = dict(frame_idx=fi, embedding=np.full((n, 1280), np.nan, np.float32),
                   emotion=np.full((n, 8), np.nan, np.float32),
                   valence=np.full(n, np.nan, np.float32), arousal=np.full(n, np.nan, np.float32))
        idx, xs = [], []

        def flush():
            logits, emb = sess.run(None, {"input": np.stack(xs)})
            r = [row[i] for i in idx]
            e = np.exp(logits[:, :8] - logits[:, :8].max(1, keepdims=True))
            out["emotion"][r] = e / e.sum(1, keepdims=True)
            out["valence"][r], out["arousal"][r] = logits[:, 8], logits[:, 9]
            out["embedding"][r] = emb
            idx.clear(), xs.clear()

        for i, c in frames:
            idx.append(i), xs.append(((c.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
            if len(xs) == a.batch:
                flush()
        if xs:
            flush()
        out["embedding"] = out["embedding"].astype(np.float16)
        save(root / "features" / rec / "hsemotion.npz", **out)
        k = np.isfinite(out["valence"]).sum()
        print(f"[{j}] {rec}: {k}/{n} face frames, {k / (time.perf_counter() - t0):.0f} frames/s", flush=True)


# ---------------------------------------------------------------- MARLIN
def run_marlin(a):
    import torch
    from marlin_pytorch import Marlin
    root = Path(a.data)
    dev = a.device if a.device != "cuda" or torch.cuda.is_available() else "cpu"
    torch.set_num_threads(a.threads)
    model = Marlin.from_online(a.marlin_model).to(dev).eval()
    print("MARLIN", a.marlin_model, "on", dev)
    for j, rec in enumerate(recordings(root, a.include, "marlin.npz", a.overwrite), 1):
        t0 = time.perf_counter()
        if not (root / "aligned" / rec / "frames.csv.gz").exists():   # not aligned to labels -> not in dataset_all
            print(f"[{j}] {rec}: no aligned/frames.csv.gz, skipped", flush=True)
            continue
        fr = pd.read_csv(root / "aligned" / rec / "frames.csv.gz", usecols=["frame_idx", "t"])
        tof = dict(zip(fr.frame_idx.astype(int), fr.t))
        n_sec = int(fr.t.iloc[-1]) + 1
        emb = np.full((n_sec, 768), np.nan, np.float32)
        buf, ks, clips = deque(), [], []

        def flush():
            x = torch.from_numpy(np.stack(clips)).to(dev).permute(0, 4, 1, 2, 3).float().div_(255)
            with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
                emb[ks] = model.extract_features(x, keep_seq=False).float().cpu().numpy()
            ks.clear(), clips.clear()

        def emit(k):                          # clip for second k: face frames with k + 1 - WINDOW <= t < k + 1
            while buf and buf[0][0] < k + 1 - WINDOW:
                buf.popleft()
            faces = [c for t, c in buf if t < k + 1][-CLIP:]
            if len(faces) >= MIN_FACES:       # fewer than 16: spread the real frames evenly over the clip
                ks.append(k), clips.append(np.stack([faces[i] for i in
                                                     np.linspace(0, len(faces) - 1, CLIP).round().astype(int)]))
                if len(clips) == a.batch:
                    flush()

        fi, frames = face_frames(root, rec)
        k = 0
        for i, c in frames:
            t = tof.get(i)
            if t is None:
                continue
            while k < n_sec and t >= k + 1:   # every frame of second k is in: decide for it
                emit(k)
                k += 1
            buf.append((t, c))
        while k < n_sec:
            emit(k)
            k += 1
        if clips:
            flush()
        save(root / "features" / rec / "marlin.npz", sec=np.arange(n_sec), embedding=emb.astype(np.float16))
        print(f"[{j}] {rec}: {np.isfinite(emb[:, 0]).sum()}/{n_sec} s, "
              f"{n_sec / (time.perf_counter() - t0):.1f} s of video per s", flush=True)


# ---------------------------------------------------------------- dataset
def run_dataset(a):
    root, src, out = Path(a.data), Path(a.src), Path(a.out)
    d = pd.read_csv(src / "seconds.csv.gz")
    dim = 1280 if a.emb == "hsemotion" else 768
    E = np.full((len(d), dim), np.nan, np.float32)
    extra = np.full((len(d), 10), np.nan, np.float32)
    missing = []
    for (g, e, s), ix in d.groupby(["group", "experiment", "subject"]).indices.items():
        rec = Path(f"DIPSEER/group_{g:02d}/experiment_{e:02d}/subject_{s:02d}")
        secs = d.sec.to_numpy()[ix]
        f = root / "features" / rec / f"{a.emb}.npz"
        if not f.exists():
            missing.append(rec)
            continue
        z = np.load(f)
        if a.emb == "marlin":
            E[ix] = pd.DataFrame(z["embedding"].astype(np.float32), index=z["sec"]).reindex(secs).to_numpy()
            continue
        fr = pd.read_csv(root / "aligned" / rec / "frames.csv.gz", usecols=["frame_idx", "t", "face_detected"])
        keep = fr.set_index("frame_idx").reindex(z["frame_idx"])
        ok = ((keep.face_detected == 1).to_numpy() & np.isfinite(z["valence"]))
        k = keep.t.to_numpy()[ok].astype(int)
        per = lambda x: pd.DataFrame(x[ok]).groupby(k).mean().reindex(secs).to_numpy()
        E[ix] = per(z["embedding"].astype(np.float32))
        extra[ix] = per(np.column_stack([z["valence"], z["arousal"], z["emotion"]]))
    out.mkdir(parents=True, exist_ok=True)
    if a.emb == "hsemotion":
        names = ["hse_valence_mean", "hse_arousal_mean"] + [f"hse_{e}_mean" for e in HSE_EMOTIONS]
        d = d.assign(**{c: extra[:, i] for i, c in enumerate(names)})
    d.to_csv(out / "seconds.csv.gz", index=False, float_format="%.6g")
    np.savez_compressed(out / "seconds_emb.npz", emb=E.astype(np.float16))
    print(f"{len(d)} rows -> {out}: {a.emb} embedding on {np.isfinite(E[:, 0]).mean():.1%} of seconds "
          f"(OpenFace's in {src}: {np.isfinite(np.load(src / 'seconds_emb.npz')['emb'][:, 0]).mean():.1%})")
    if missing:
        print(f"{len(missing)} recordings without {a.emb}.npz (left empty):", *missing[:10], sep="\n  ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["hsemotion", "marlin", "dataset"])
    ap.add_argument("--data", default="data/dipser", help="folder with videos/, features/, aligned/")
    ap.add_argument("--include", default="", help="only recordings whose path matches this regex")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--batch", type=int, default=None, help="frames (hsemotion, 64) or clips (marlin, 16) per batch")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--models", default="data/models", help="where the HSEmotion ONNX files are kept")
    ap.add_argument("--marlin-model", default="marlin_vit_base_ytf")
    ap.add_argument("--emb", choices=["hsemotion", "marlin"], help="dataset: which embedding")
    ap.add_argument("--src", default="data/dipser/dataset_all", help="dataset: the dataset to copy")
    ap.add_argument("--out", help="dataset: output folder")
    a = ap.parse_args()
    a.batch = a.batch or (16 if a.step == "marlin" else 64)
    if a.step == "dataset" and not (a.emb and a.out):
        sys.exit("dataset needs --emb and --out")
    {"hsemotion": run_hsemotion, "marlin": run_marlin, "dataset": run_dataset}[a.step](a)


if __name__ == "__main__":
    main()
