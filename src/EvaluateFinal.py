import os
import cv2
import json
import argparse
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict, deque

# =========================
# PARÁMETROS DEL SISTEMA
# =========================
WINDOW_SIZE = 32
MIN_EVENT_PELEAR = 6        
MIN_EVENT_DISTURBIO = 10    
END_EVENT_WINDOWS = 8
TH_PELEAR = 0.75
TH_DISTURBIO = 0.80

class ActionLSTM(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.fc_in = torch.nn.Linear(input_size, hidden_size)
        self.lstm = torch.nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True, bidirectional=True)
        self.fc_out = torch.nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = self.fc_in(x)
        out, _ = self.lstm(x)
        return self.fc_out(out.mean(dim=1))

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label-map", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--output-dir", default="reportes_evidencias")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--force-cpu", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    device = "cuda:0" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    with open(args.label_map, "r", encoding="utf-8") as f:
        lm = json.load(f)
    id2label = {int(v): k for k, v in lm["label2id"].items()}

    model = ActionLSTM(input_size=68, hidden_size=128, num_classes=len(id2label))
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device).eval()

    yolo = YOLO("yolov8s-pose.pt")
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w_vid, h_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_name = os.path.basename(args.video).split('.')[0]

    reporte_eventos = []
    current_event_data = None
    out_clip = None
    
    win_name = "Monitoreo Multipersona"
    if args.show:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    buffers = defaultdict(lambda: deque(maxlen=WINDOW_SIZE))
    state = "NEUTRAL"
    event_label = None
    event_counter = 0
    end_counter = 0
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1
        timestamp_sec = round(frame_idx / fps, 2)

        results = yolo.track(frame, persist=True, verbose=False, tracker="bytetrack.yaml")
        r0 = results[0]

        # Reset visualización por frame
        color_final = (0, 255, 0) # Verde por defecto (Neutral)

        if r0.boxes is not None and r0.boxes.id is not None:
            ids = r0.boxes.id.cpu().numpy().astype(int)
            kps = r0.keypoints.xy.cpu().numpy()
            confs = r0.keypoints.conf.cpu().numpy()
            boxes = r0.boxes.xyxy.cpu().numpy()

            for pid, kp, cf, box in zip(ids, kps, confs, boxes):
                if kp.shape[0] != 17 or np.mean(cf) < 0.5: continue

                buffers[pid].append(kp)
                if len(buffers[pid]) < WINDOW_SIZE: continue

                seq = np.stack(buffers[pid]).astype(np.float32)
                seq -= seq[:, 0:1, :]
                max_d = np.linalg.norm(seq.reshape(seq.shape[0], -1), axis=1).max()
                if max_d > 0: seq /= max_d
                
                deltas = np.zeros_like(seq)
                deltas[1:] = seq[1:] - seq[:-1]
                feat = np.concatenate([seq, deltas], axis=-1).reshape(WINDOW_SIZE, -1)
                
                xb = torch.tensor(feat).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs = torch.softmax(model(xb), dim=1).cpu().numpy()[0]
                
                pred_id = int(np.argmax(probs))
                pred_label, prob = id2label[pred_id], probs[pred_id]

                # --- MÁQUINA DE ESTADOS ---
                if state == "NEUTRAL":
                    if (pred_label == "PELEAR" and prob >= TH_PELEAR) or (pred_label == "DISTURBIO" and prob >= TH_DISTURBIO):
                        event_counter += 1
                        if event_counter >= (MIN_EVENT_PELEAR if pred_label == "PELEAR" else MIN_EVENT_DISTURBIO):
                            state = "EVENTO"
                            event_label = pred_label
                            
                            clip_path = f"{video_name}_ev_{len(reporte_eventos)}_{event_label}.mp4"
                            full_clip_path = os.path.join(args.output_dir, clip_path)
                            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                            out_clip = cv2.VideoWriter(full_clip_path, fourcc, fps, (w_vid, h_vid))
                            
                            current_event_data = {
                                "tipo_evento": event_label,
                                "inicio_segundo": timestamp_sec,
                                "precision_maxima": float(prob),
                                "ruta_clip": clip_path
                            }
                    else:
                        event_counter = 0
                else: 
                    if pred_label != event_label:
                        end_counter += 1
                        if end_counter >= END_EVENT_WINDOWS:
                            current_event_data["fin_segundo"] = timestamp_sec
                            current_event_data["duracion_total"] = round(timestamp_sec - current_event_data["inicio_segundo"], 2)
                            reporte_eventos.append(current_event_data)
                            if out_clip: out_clip.release()
                            out_clip = None
                            current_event_data = None
                            state, event_label, event_counter, end_counter = "NEUTRAL", None, 0, 0
                    else:
                        end_counter = 0
                        if prob > current_event_data["precision_maxima"]:
                            current_event_data["precision_maxima"] = float(prob)

                # --- ASIGNACIÓN DE COLOR (SIN ETIQUETAS) ---
                if state == "EVENTO":
                    if event_label == "PELEAR":
                        color_final = (0, 0, 255) # Rojo
                    elif event_label == "DISTURBIO":
                        color_final = (0, 165, 255) # Naranja
                else:
                    color_final = (0, 255, 0) # Verde

                if args.show:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color_final, 3) # Caja un poco más gruesa para destacar

        if state == "EVENTO" and out_clip:
            out_clip.write(frame)

        if args.show:
            cv2.imshow(win_name, frame)
            if cv2.waitKey(1) & 0xFF == 27: break

    # --- CORRECCIÓN REPORTE FINAL (Cerrar evento pendiente) ---
    if state == "EVENTO" and current_event_data:
        current_event_data["fin_segundo"] = timestamp_sec
        current_event_data["duracion_total"] = round(timestamp_sec - current_event_data["inicio_segundo"], 2)
        current_event_data["nota"] = "Evento finalizado por término de video"
        reporte_eventos.append(current_event_data)
        if out_clip: out_clip.release()

    cap.release()
    cv2.destroyAllWindows()

    # --- EXPORTACIÓN JSON ---
    final_json = {
        "archivo_procesado": args.video,
        "resumen": {
            "total_eventos_detectados": len(reporte_eventos),
            "fecha_proceso": "2026-01-31"
        },
        "detalle_eventos": reporte_eventos
    }
    
    report_name = os.path.join(args.output_dir, f"{video_name}_reporte.json")
    with open(report_name, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=4)
    
    print(f"[OK] Reporte generado con {len(reporte_eventos)} eventos.")

if __name__ == "__main__":
    main()