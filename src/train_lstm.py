import os
import json
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# =========================
# UTILIDADES
# =========================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# DATASET
# =========================

class LSTMWINDOWDataset(Dataset):
    def __init__(self, df: pd.DataFrame, windows_dir: str, label2id: dict):
        self.df = df.reset_index(drop=True)
        self.windows_dir = windows_dir
        self.label2id = label2id

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        rel = row["npy"].replace("\\", "/")
        path = os.path.join(self.windows_dir, os.path.basename(rel))

        seq = np.load(path).astype(np.float32)  # (T,17,2)

        # --- Preprocesamiento (igual que evaluate)
        ref = seq[:, 0:1, :]
        seq = seq - ref
        max_dist = np.linalg.norm(seq.reshape(seq.shape[0], -1), axis=1).max()
        if max_dist > 0:
            seq = seq / max_dist

        deltas = np.zeros_like(seq)
        deltas[1:] = seq[1:] - seq[:-1]

        feat = np.concatenate([seq, deltas], axis=-1)  # (T,17,4)
        T, K, C = feat.shape
        x = feat.reshape(T, K * C)  # (T,68)

        y = self.label2id[row["label"]]

        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# =========================
# MODELO
# =========================

class ActionLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.fc_in = nn.Linear(input_size, hidden_size)
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.fc_out = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        x = self.fc_in(x)
        out, _ = self.lstm(x)
        out = out.mean(dim=1)
        return self.fc_out(out)


# =========================
# EVALUACIÓN
# =========================

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    return correct / total if total else 0.0


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--windows-dir", required=True)
    ap.add_argument("--index-csv", required=True)

    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-label-map", required=True)

    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-cpu", action="store_true")

    args = ap.parse_args()

    set_seed(args.seed)

    device = "cuda:0" if (torch.cuda.is_available() and not args.force_cpu) else "cpu"
    print(f"[INFO] Torch device: {device}")

    # =========================
    # CARGAR ÍNDICE
    # =========================

    df = pd.read_csv(args.index_csv)
    df["label"] = df["label"].astype(str).str.upper()
    df["video"] = df["video"].astype(str)

    labels = sorted(df["label"].unique().tolist())
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {i: lab for lab, i in label2id.items()}

    print(f"[INFO] Clases: {labels}")
    print(f"[INFO] Total ventanas: {len(df)}")

    # =========================
    # SPLIT MANUAL POR VIDEO Y CLASE
    # =========================

    print("[INFO] Split estratificado por VIDEO (manual por clase)")

    rng = random.Random(args.seed)
    videos_por_clase = defaultdict(list)

    for _, row in df.iterrows():
        videos_por_clase[row["label"]].append(row["video"])

    for k in videos_por_clase:
        videos_por_clase[k] = list(set(videos_por_clase[k]))
        rng.shuffle(videos_por_clase[k])

    train_videos = set()
    val_videos = set()

    for label, videos in videos_por_clase.items():
        n_total = len(videos)
        n_val = max(1, int(n_total * args.val_split))

        val = videos[:n_val]
        train = videos[n_val:]

        val_videos.update(val)
        train_videos.update(train)

        print(f"  Clase {label}: {len(train)} train | {len(val)} val")

    train_df = df[df["video"].isin(train_videos)].reset_index(drop=True)
    val_df = df[df["video"].isin(val_videos)].reset_index(drop=True)

    print(f"[INFO] Train windows: {len(train_df)} | Val windows: {len(val_df)}")
    print("[INFO] Val windows por clase:")
    print(val_df["label"].value_counts())

    # =========================
    # DATASETS
    # =========================

    train_ds = LSTMWINDOWDataset(train_df, args.windows_dir, label2id)
    val_ds = LSTMWINDOWDataset(val_df, args.windows_dir, label2id)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    # =========================
    # MODELO
    # =========================

    input_size = train_ds[0][0].shape[1]  # 68
    model = ActionLSTM(input_size, args.hidden, len(labels)).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val = -1.0

    # =========================
    # ENTRENAMIENTO
    # =========================

    for ep in range(1, args.epochs + 1):
        model.train()
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            preds = torch.argmax(logits, dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

        train_acc = correct / total if total else 0.0
        val_acc = evaluate(model, val_loader, device)

        print(f"Epoch {ep}/{args.epochs} | train_acc={train_acc:.3f} | val_acc={val_acc:.3f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), args.out_model)

    # =========================
    # GUARDAR LABEL MAP
    # =========================

    with open(args.out_label_map, "w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

    print(f"[OK] Modelo guardado en: {args.out_model}")
    print(f"[OK] Label map guardado en: {args.out_label_map}")


if __name__ == "__main__":
    main()
