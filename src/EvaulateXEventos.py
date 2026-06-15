import os
import cv2
import json
import argparse
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict, deque
from sklearn.metrics import confusion_matrix, classification_report

# =========================
# PARÁMETROS DEL SISTEMA
# =========================

WINDOW_SIZE = 32

# Ventanas mínimas para CONFIRMAR evento
MIN_EVENT_PELEAR = 6        # ≈ 1.5 s
MIN_EVENT_DISTURBIO = 10    # ≈ 2.5 s

# Ventanas para FINALIZAR evento
END_EVENT_WINDOWS = 8

# Umbrales
TH_PELEAR = 0.75
TH_DISTURBIO = 0.80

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
# ARGUMENTOS
# =========================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label-map", required=True)
    ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--window", type=int, default=32)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--force-cpu", action="store_true")
    return ap.parse_args()

# =========================
# MAIN
# =========================

def main():
    args = parse_args()

    device = "cuda:0" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    print(f"[INFO] Torch device: {device}")

    # Labels
    with open(args.label_map, "r", encoding="utf-8") as f:
        lm = json.load(f)
    label2id = lm["label2id"]
    id2label = {int(v): k for k, v in label2id.items()}

    # Modelo
    model = ActionLSTM(input_size=68, hidden_size=128, num_classes=len(label2id))
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    model.eval()

    # YOLO Pose
    yolo = YOLO("yolov8s-pose.pt")

    # Métricas por EVENTO
    y_true, y_pred = [], []

    print("[INFO] Evaluación por carpetas")

    for gt_class in os.listdir(args.videos_dir):
        class_dir = os.path.join(args.videos_dir, gt_class)
        if not os.path.isdir(class_dir):
            continue

        gt_class = gt_class.upper()

        for video_name in os.listdir(class_dir):
            if not video_name.lower().endswith(".mp4"):
                continue

            video_path = os.path.join(class_dir, video_name)
            print(f"[INFO] Evaluando {video_name} (GT={gt_class})")

            cap = cv2.VideoCapture(video_path)

            buffers = defaultdict(lambda: deque(maxlen=args.window))

            # ===== EVENT MANAGER =====
            state = "NEUTRAL"
            event_label = None
            event_counter = 0
            end_counter = 0

            event_counts = defaultdict(int)

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = yolo.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml")
                r0 = results[0]

                if r0.boxes is None or r0.keypoints is None or r0.boxes.id is None:
                    if args.show:
                        cv2.imshow("Evaluation", frame)
                        cv2.waitKey(1)
                    continue

                ids = r0.boxes.id.cpu().numpy().astype(int)
                kps = r0.keypoints.xy.cpu().numpy()
                confs = r0.keypoints.conf.cpu().numpy()
                boxes = r0.boxes.xyxy.cpu().numpy()

                for pid, kp, cf, box in zip(ids, kps, confs, boxes):
                    if kp.shape[0] != 17 or np.mean(cf) < 0.5:
                        continue

                    buffers[pid].append(kp)
                    if len(buffers[pid]) < args.window:
                        continue

                    # Preprocesamiento
                    seq = np.stack(buffers[pid]).astype(np.float32)
                    ref = seq[:, 0:1, :]
                    seq -= ref
                    max_dist = np.linalg.norm(seq.reshape(seq.shape[0], -1), axis=1).max()
                    if max_dist > 0:
                        seq /= max_dist

                    deltas = np.zeros_like(seq)
                    deltas[1:] = seq[1:] - seq[:-1]
                    feat = np.concatenate([seq, deltas], axis=-1)
                    x = feat.reshape(args.window, -1)

                    xb = torch.tensor(x).unsqueeze(0).to(device)

                    with torch.no_grad():
                        probs = torch.softmax(model(xb), dim=1).cpu().numpy()[0]

                    pred_id = int(np.argmax(probs))
                    pred_label = id2label[pred_id]
                    prob = probs[pred_id]

                    # =========================
                    # EVENT MANAGER
                    # =========================

                    if state == "NEUTRAL":
                        if pred_label == "PELEAR" and prob >= TH_PELEAR:
                            event_counter += 1
                            if event_counter >= MIN_EVENT_PELEAR:
                                state = "EVENTO"
                                event_label = "PELEAR"
                                event_counts["PELEAR"] += 1
                                y_true.append(gt_class)
                                y_pred.append("PELEAR")
                        elif pred_label == "DISTURBIO" and prob >= TH_DISTURBIO:
                            event_counter += 1
                            if event_counter >= MIN_EVENT_DISTURBIO:
                                state = "EVENTO"
                                event_label = "DISTURBIO"
                                event_counts["DISTURBIO"] += 1
                                y_true.append(gt_class)
                                y_pred.append("DISTURBIO")
                        else:
                            event_counter = 0

                    else:  # EVENTO ACTIVO
                        if pred_label != event_label:
                            end_counter += 1
                            if end_counter >= END_EVENT_WINDOWS:
                                state = "NEUTRAL"
                                event_label = None
                                event_counter = 0
                                end_counter = 0
                        else:
                            end_counter = 0

                    # =========================
                    # VISUALIZACIÓN
                    # =========================
                    if args.show:
                        color = (0, 255, 0)
                        label_text = "NEUTRAL"

                        if state == "EVENTO":
                            if event_label == "PELEAR":
                                color = (0, 0, 255)
                            elif event_label == "DISTURBIO":
                                color = (0, 255, 255)
                            label_text = event_label

                        x1, y1, x2, y2 = map(int, box)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label_text, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                if args.show:
                    cv2.namedWindow("Evaluation", cv2.WINDOW_NORMAL)
                    cv2.imshow("Evaluation", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

            cap.release()

    print("\n=== CONFUSION MATRIX (EVENTOS) ===")
    print(confusion_matrix(y_true, y_pred, labels=["DISTURBIO", "NEUTRAL", "PELEAR"]))

    print("\n=== CLASSIFICATION REPORT (EVENTOS) ===")
    print(classification_report(
        y_true, y_pred,
        labels=["DISTURBIO", "NEUTRAL", "PELEAR"],
        zero_division=0
    ))

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
