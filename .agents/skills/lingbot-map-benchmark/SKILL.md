---
name: lingbot-map-benchmark
description: Ejecución de benchmarks, evaluación cuantitativa de trayectorias (ATE/RPE) y métricas de reconstrucción 3D (Chamfer, F-score)
---

# Skill: LingBot-Map Benchmark & Evaluation

Esta skill define cómo ejecutar las evaluaciones científicas del modelo sobre los 9 datasets soportados (KITTI, Oxford Spires, TUM, ETH3D, 7-scenes, VBR, Droid-W, Tanks and Temples, Neural RGB-D).

## 1. Estructura del Módulo `benchmark/`
- **`benchmark/run.py`**: Orquestador principal de evaluación.
- **`benchmark/evaluate.py`**: Cálculo de métricas:
  - **Odometría / Pose**: Absolute Trajectory Error (ATE RMSE), Relative Pose Error (RPE).
  - **Geometría 3D**: Chamfer Distance, F-Score (tau=1cm, 5cm, 10cm), Precision y Recall.
- **`benchmark/viewer.py`**: Visor comparativo interactivo entre trayectoria Ground Truth (GT) y predicción del modelo.
- **`preprocess/oxford.py`**: Script de preprocesamiento para nubes LiDAR de Oxford Spires.

## 2. Preparación y Descarga de Datasets de Evaluación
```bash
# Preparar un dataset específico (ejemplo KITTI o TUM)
python benchmark/prepare.py --dataset kitti --data_dir /ruta/al/dataset
```

## 3. Ejecución del Benchmark de Evaluación

### Evaluación de Odometría y Reconstrucción:
```bash
python benchmark/run.py \
    --config benchmark/configs/kitti.yaml \
    --model_path lingbot-map.pt \
    --output_dir results/kitti
```

### Generación de Reportes y Tablas Comparativas:
```bash
python benchmark/report.py --results_dir results/kitti
```

### Visualización Comparativa con Ground Truth:
```bash
python benchmark/viewer.py \
    --pred_dir results/kitti/predictions \
    --gt_dir /ruta/al/dataset/gt
```
