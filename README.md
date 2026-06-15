<<<<<<< HEAD
# 📘 Proyecto de Reconocimiento de Acciones Humanas

Este proyecto implementa un **pipeline de visión por computadora** para detectar y clasificar acciones humanas en video (ej. *PELEAR*, *DISTURBIO*), utilizando **YOLOv8 Pose** para la detección de poses y un modelo **LSTM** para la clasificación temporal.

---

## 📂 Estructura del proyecto
```plaintext
ReconocimientoAcciones/
│
├── data/
│   ├── videos/              # Videos organizados por clases
│   └── outputs/datasets/    # Datasets generados (CSV, npy)
│
├── models/                  # Modelos entrenados y mapas de etiquetas
│   ├── yolov8s-pose.pt
│   ├── action_lstm.pt
│   └── label_map.json
│
├── src/                     # Código fuente
│   ├── dataset_generator.py
│   ├── train_lstm.py
│   ├── evaluate.py
│   ├── EvaluateFinal.py
│   ├── EvaluateXEventos.py
│   └── inference.py
│
├── requirements.txt         # Dependencias
└── README.md                # Documentación

git clone https://gitlab.com/usuario/ReconocimientoAcciones.git
cd ReconocimientoAcciones
python -m venv venv
source venv/bin/activate   # En Windows: venv\Scripts\activate
pip install -r requirements.txt

## 📜 Explicación de cada script
1. build_dataset.py
Procesa videos organizados por clases.

	Usa YOLOv8 Pose para extraer keypoints.

	Genera:

	Ventanas .npy para LSTM.

	Features CSV para Random Forest.

	Salida: rf_windows.csv, windows_index.csv, carpeta lstm_windows/.

2. train_lstm.py
Carga las ventanas .npy.

	Preprocesa secuencias (posiciones + deltas).

	Entrena un modelo LSTM bidireccional.

	Salida:

	Modelo entrenado (action_lstm.pt).

	Mapa de etiquetas (label_map.json).

3. evaluate.py
Evalúa el modelo en videos organizados por carpetas.

	Genera métricas:

	Matriz de confusión.

	Reporte de clasificación (precision, recall, F1).

	Permite visualización en tiempo real con cajas y keypoints.

4. EvaluateFinal.py
Procesa un video específico.

	Detecta eventos (PELEAR, DISTURBIO).

	Graba clips .mp4 de cada evento.

	Salida: reporte JSON con detalles (inicio, fin, duración, precisión).

5. EvaluateXEventos.py
Similar a EvaluateFinal.py, pero enfocado en múltiples eventos consecutivos dentro de un mismo video.

	Cada evento se guarda como clip independiente.

	Salida: reporte JSON con todos los eventos detectados.

## 📊 Flujo del pipeline
Generación de dataset → build_dataset.py

Entrenamiento del modelo → train_lstm.py

Evaluación global → evaluate.py

Detección en video real → EvaluateFinal.py / EvaluateXEventos.py

## 📁 Ejemplo de uso
Generar dataset

python src/build_dataset.py --videos-dir data/videos/TRAIN --out-dir data/outputs/datasets

*****Entrenar modelo

python src/train_lstm.py --windows-dir data/outputs/datasets/lstm_windows --index-csv data/outputs/datasets/windows_index.csv --out-model models/action_lstm.pt --out-label-map models/label_map.json

*****Evaluar modelo

python src/evaluate.py --model models/action_lstm.pt --label-map models/label_map.json --videos-dir data/videos/TEST

*****Detectar eventos en video

python src/EvaluateFinal.py --model models/action_lstm.pt --label-map models/label_map.json --video data/videos/test_video.mp4 --show
=======
# ReconocimientoAcciones
Codigo para crear Dataset y entrenamiento del modelo lstm para reconocimiento de acciones como Pelea o Disturbios
>>>>>>> f8c3eb71bb1a7b427db0e96900fb9a216f66a113
