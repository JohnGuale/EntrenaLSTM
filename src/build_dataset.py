import os
import csv
import glob
import argparse
from collections import defaultdict, deque

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# =========================
# UTILIDADES
# =========================

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def list_label_folders(videos_dir: str):
    labels = []
    for name in os.listdir(videos_dir):
        p = os.path.join(videos_dir, name)
        if os.path.isdir(p):
            labels.append(name.upper())

    labels = sorted(labels)
    if len(labels) < 2:
        raise RuntimeError(
        )
    return labels


# =========================
# FEATURES (RF opcional)
# =========================

def angle(p1, p2, p3):
    v1 = p1 - p2
    v2 = p3 - p2
    cosang = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))


def rf_features_from_window(seq):
    s = seq.copy().astype(np.float32)

    # centrar
    ref = s[:, 0:1, :]
    s = s - ref

    # normalizar
    max_dist = np.linalg.norm(s.reshape(s.shape[0], -1), axis=1).max()
    if max_dist > 0:
        s = s / max_dist

    # velocidad
    v = np.zeros_like(s)
    v[1:] = s[1:] - s[:-1]
    speed = np.linalg.norm(v, axis=2)

    feats = []
    feats.extend([speed.mean(), speed.std(), speed.max()])

    # manos + pies
    for idx in [9, 10, 15, 16]:
        sp = speed[:, idx]
        feats.extend([sp.mean(), sp.std(), sp.max()])

    # ángulos
    try:
        for (a, b, c) in [(5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16)]:
            angs = [angle(s[t, a], s[t, b], s[t, c]) for t in range(s.shape[0])]
            feats.extend([np.mean(angs), np.std(angs)])
    except Exception:
        feats.extend([0.0] * 8)

    return [float(f) for f in feats]


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", required=True, help="Ej: videos/TRAIN")
    ap.add_argument("--out-dir", required=True, help="Ej: outputs/datasets")
    ap.add_argument("--pose-model", default="yolov8s-pose.pt")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--min-kp-conf", type=float, default=0.5)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--force-cpu", action="store_true")
    args = ap.parse_args()

    device_torch = "cuda:0" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    device_yolo = 0 if device_torch.startswith("cuda") else "cpu"

    print(f"[INFO] Torch device: {device_torch}")
    print(f"[INFO] YOLO device: {device_yolo}")

    out_dir = args.out_dir
    windows_dir = os.path.join(out_dir, "lstm_windows")

    ensure_dir(out_dir)
    ensure_dir(windows_dir)

    rf_csv_path = os.path.join(out_dir, "rf_windows.csv")
    index_csv_path = os.path.join(out_dir, "windows_index.csv")

    labels = list_label_folders(args.videos_dir)
    print(f"[INFO] Clases detectadas: {labels}")

    print("[INFO] Cargando YOLOv8 Pose...")
    model = YOLO(args.pose_model)

    sample_feats_len = 3 + 4 * 3 + 4 * 2

    rf_rows = 0
    lstm_rows = 0
    per_video_counter = defaultdict(int)

    with open(rf_csv_path, "w", newline="", encoding="utf-8") as rf_f, \
         open(index_csv_path, "w", newline="", encoding="utf-8") as idx_f:

        rf_w = csv.writer(rf_f)
        idx_w = csv.writer(idx_f)

        rf_w.writerow(["video", "label"] + [f"f{i}" for i in range(sample_feats_len)])
        idx_w.writerow(["npy", "video", "label", "window", "stride", "min_kp_conf"])

        for label in labels:
            label_dir = os.path.join(args.videos_dir, label)

            videos = []
            for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
                videos.extend(glob.glob(os.path.join(label_dir, ext)))

            if not videos:
                print(f"[WARN] No hay videos en {label_dir}")
                continue

            for vid_path in sorted(videos):
                rel_video = os.path.relpath(vid_path, args.videos_dir).replace("\\", "/")
                print(f"[INFO] Procesando: {rel_video} | label={label}")

                cap = cv2.VideoCapture(vid_path)
                if not cap.isOpened():
                    print(f"[WARN] No se pudo abrir: {vid_path}")
                    continue

                frame_idx = 0
                buffers = defaultdict(lambda: deque(maxlen=args.window))

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_idx += 1
                    if args.max_frames and frame_idx > args.max_frames:
                        break

                    if args.stride > 1 and frame_idx % args.stride != 0:
                        continue

                    results = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                        device=device_yolo,
                    )

                    r0 = results[0]
                    if r0.boxes is None or r0.keypoints is None or r0.boxes.id is None:
                        continue

                    ids = r0.boxes.id.cpu().numpy().astype(int)
                    kps_xy = r0.keypoints.xy.cpu().numpy()
                    kps_conf = r0.keypoints.conf.cpu().numpy()

                    for pid, kp, conf in zip(ids, kps_xy, kps_conf):
                        if kp.shape[0] != 17:
                            continue
                        if float(np.mean(conf)) < args.min_kp_conf:
                            continue

                        buffers[pid].append(kp)

                        if len(buffers[pid]) == args.window:
                            seq = np.stack(buffers[pid]).astype(np.float32)

                            per_video_counter[rel_video] += 1
                            win_id = per_video_counter[rel_video]

                            npy_name = f"{label}__{os.path.splitext(os.path.basename(vid_path))[0]}__{win_id:06d}.npy"
                            npy_rel = os.path.join("lstm_windows", npy_name).replace("\\", "/")
                            npy_abs = os.path.join(out_dir, npy_rel)

                            np.save(npy_abs, seq)
                            lstm_rows += 1

                            idx_w.writerow([
                                npy_rel, rel_video, label,
                                args.window, args.stride, args.min_kp_conf
                            ])

                            feats = rf_features_from_window(seq)
                            if len(feats) != sample_feats_len:
                                feats = feats[:sample_feats_len] + [0.0] * max(0, sample_feats_len - len(feats))

                            rf_w.writerow([rel_video, label] + feats)
                            rf_rows += 1

                cap.release()

    print(f"[OK] Dataset generado en: {out_dir}")
    print(f"[OK] Ventanas LSTM: {lstm_rows}")
    print(f"[OK] RF windows: {rf_rows}")
    print(f"[OK] Index CSV: {index_csv_path}")
    print(f"[INFO] Usando YOLO Pose model: {args.pose_model}")



if __name__ == "__main__":
    main()
