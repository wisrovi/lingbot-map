---
name: lingbot-map-render
description: Procedimientos para el pipeline de renderizado offline masivo, extensiones CUDA de frustum culling y exportación de vídeo/3D con demo_render
---

# Skill: LingBot-Map Offline Batch Rendering Pipeline

Esta skill cubre la arquitectura de renderizado por lotes offline (`demo_render/`), diseñada para vídeos masivos (>25.000 frames) que exceden la capacidad de la memoria interactiva del navegador con Viser.

## 1. Arquitectura de `demo_render/`
- **`demo_render/batch_demo.py`**: Orquestador principal de renderizado offline.
- **`demo_render/render_cuda_ext/`**: Extensiones C++/CUDA optimizadas:
  - `frustum_cull`: Culling acelerado por hardware para descartar puntos fuera del cono de visión de la cámara.
  - `voxel_morton`: Cuadriculado y ordenamiento de vóxeles por curva de Morton (Z-order curve) para renderizado ultrarrápido.
- **`demo_render/interactive_viewer/npz_to_glb.py`**: Conversor directo de volcados numéricos `.npz` a mallas/nubes `.glb`.

## 2. Requisitos Previos de Compilación
Para usar el pipeline de renderizado por lotes offline se requiere NVIDIA Kaolin y compilar las extensiones locales:

```bash
# Compilar extensiones CUDA locales de renderizado
cd demo_render/render_cuda_ext
pip install -e .
cd ../..
```

## 3. Comandos de Ejecución por Tipo de Escena

### A. Escenas Interiores Largas (Walkthrough)
```bash
python demo_render/batch_demo.py \
    --model_path lingbot-map.pt \
    --video_path videos/official_demos/indoor_travel.MP4 \
    --config demo_render/config/indoor.yaml \
    --output_folder output_render/indoor \
    --save_glb
```

### B. Conducción Exterior / Trayectorias Vehiculares
```bash
python demo_render/batch_demo.py \
    --model_path lingbot-map.pt \
    --video_path example/car/william.mp4 \
    --config demo_render/config/outdoor_drive.yaml \
    --output_folder output_render/car \
    --save_glb
```

## 4. Parámetros Críticos de Configuración (`demo_render/config/*.yaml`)
- `voxel_size`: Tamaño del vóxel para submuestreo de nube de puntos (ej. 0.02 para interiores, 0.05 para exteriores).
- `confidence_threshold`: Umbral de descarte de puntos de baja visibilidad o ruido.
- `frustum_culling`: Activar siempre para no saturar memoria VRAM durante el pase de renderizado de trayectoria.
