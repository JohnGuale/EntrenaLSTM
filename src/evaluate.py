import os
import cv2
import json
import argparse
import numpy as np
import torch
from collections import defaultdict, deque
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report


# =========================
# MODELO LSTM
# =========================

class ActionLSTM(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc_in = torch.nn.Linear(input_size, hidden_size)
        self.lstm = torch.nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.fc_out = torch.nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = self.fc_in(x)
        out, _ = self.lstm(x)
        out = out.mean(dim=1)
        return self.fc_out(out)


# =========================
# PREPROCESAMIENTO
# =========================

def preprocess_seq(seq):
    seq = seq.astype(np.float32)

    ref = seq[:, 0:1, :]
    seq = seq - ref

    max_dist = np.linalg.norm(seq.reshape(seq.shape[0], -1), axis=1).max()
    if max_dist > 0:
        seq = seq / max_dist

    deltas = np.zeros_like(seq)
    deltas[1:] = seq[1:] - seq[:-1]

    feat = np.concatenate([seq, deltas], axis=-1)
    T, K, C = feat.shape
    return feat.reshape(T, K * C)  # (T,68)


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label-map", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--pose-model", default="yolov8s-pose.pt")
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--force-cpu", action="store_true")
    args = ap.parse_args()

    device = "cuda:0" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    print(f"[INFO] Torch device: {device}")

    # =========================
    # LABELS
    # =========================

    with open(args.label_map, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    id2label = {int(k): v for k, v in label_map["id2label"].items()}
    num_classes = len(id2label)

    # =========================
    # MODELO
    # =========================

    model = ActionLSTM(input_size=68, hidden_size=128, num_classes=num_classes)
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()

    # =========================
    # YOLO
    # =========================

    yolo = YOLO(args.pose_model)

    # =========================
    # VISUALIZACIÓN
    # =========================

    WINDOW_NAME = "Evaluation"
    if args.show:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, 960, 540)

    # =========================
    # MÉTRICAS
    # =========================

    y_true, y_pred = [], []

    print("[INFO] Evaluación por carpetas")

    for class_name in sorted(os.listdir(args.videos_dir)):
        class_dir = os.path.join(args.videos_dir, class_name)
        if not os.path.isdir(class_dir):
            continue

        true_label = class_name.upper()

        for video_file in sorted(os.listdir(class_dir)):
            if not video_file.lower().endswith(".mp4"):
                continue

            video_path = os.path.join(class_dir, video_file)
            print(f"[INFO] Evaluando {video_file} (GT={true_label})")

            cap = cv2.VideoCapture(video_path)
            frame_idx = 0

            buffers = defaultdict(lambda: deque(maxlen=args.window))
            last_pred = {}

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                do_infer = (args.stride == 1 or frame_idx % args.stride == 0)

                results = yolo.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                    device=0 if device.startswith("cuda") else "cpu",
                )

                r0 = results[0]
                if r0.boxes is not None and r0.keypoints is not None and r0.boxes.id is not None:
                    ids = r0.boxes.id.cpu().numpy().astype(int)
                    boxes = r0.boxes.xyxy.cpu().numpy().astype(int)
                    kps = r0.keypoints.xy.cpu().numpy()

                    for pid, box, kp in zip(ids, boxes, kps):
                        if kp.shape[0] != 17:
                            continue

                        buffers[pid].append(kp)

                        if do_infer and len(buffers[pid]) == args.window:
                            seq = np.stack(buffers[pid])
                            x = preprocess_seq(seq)
                            xb = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)

                            with torch.no_grad():
                                logits = model(xb)
                                pred = torch.argmax(logits, dim=1).item()

                            label = id2label[pred]
                            last_pred[pid] = label

                            y_true.append(true_label)
                            y_pred.append(label)

                        # =========================
                        # DIBUJO
                        # =========================

                        label_draw = last_pred.get(pid, "NEUTRAL")
                        color = (0, 255, 0)  # NEUTRAL

                        if label_draw == "DISTURBIO":
                            color = (0, 165, 255)
                        elif label_draw == "PELEAR":
                            color = (0, 0, 255)

                        x1, y1, x2, y2 = box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame,
                            label_draw,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                        )

                        for xk, yk in kp:
                            cv2.circle(frame, (int(xk), int(yk)), 3, color, -1)

                if args.show:
                    h, w = frame.shape[:2]
                    scale = 960 / w
                    frame_show = cv2.resize(frame, (960, int(h * scale)))
                    cv2.imshow(WINDOW_NAME, frame_show)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

            cap.release()

    cv2.destroyAllWindows()

    # =========================
    # MÉTRICAS FINALES
    # =========================

    if len(y_true) == 0:
        print("[WARN] No se generaron predicciones")
        return
    
    print(f"[INFO] Usando YOLO Pose model: {args.pose_model}")
    print("\n=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_true, y_pred))

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_true, y_pred))


if __name__ == "__main__":
    main()
