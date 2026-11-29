# TODO.md - Plan de Tareas y Objetivos Operativos

Este archivo centraliza el roadmap de ejecución técnica, experimentos pendientes y tareas de reconstrucción 3D para LingBot-Map.

---

## 🎯 Prioridad Inmediata: Reconstrucción 3D del Coche

- [ ] **1. Restauración de Comunicación GPU (Driver NVIDIA)**
  - Instalar los módulos de kernel correspondientes al kernel en ejecución (`7.0.0-43-generic`):
    ```bash
    sudo apt-get update && sudo apt-get install -y linux-modules-nvidia-580-open-7.0.0-43-generic
    sudo modprobe nvidia
    ```
  - Verificar que `nvidia-smi` responda y `torch.cuda.is_available() == True`.

- [ ] **2. Procesar Vídeo del Coche (`example/car/william.mp4`)**
  - **Especificaciones del vídeo:** 720×1280 (vertical), 5.242 frames, 30 FPS.
  - Ejecutar inferencia en modo ventana con submuestreo de FPS y máscara de cielo:
    ```bash
    python demo.py \
        --model_path lingbot-map.pt \
        --video_path example/car/william.mp4 \
        --fps 6 \
        --mode windowed \
        --window_size 128 \
        --overlap_keyframes 16 \
        --keyframe_interval 2 \
        --mask_sky \
        --port 8080
    ```

- [ ] **3. Exportación y Generación del Archivo 3D del Coche**
  - [ ] Generar archivo `.glb` desde la interfaz web de Viser o mediante script por lotes.
  - [ ] Convertir la escena 3D a nube de puntos / malla `.ply` para inspección en MeshLab / CloudCompare.
  - [ ] Evaluar si se requiere recortar el suelo o aislar el vehículo aplicando umbral de confianza (`--conf_threshold 1.2` a `1.5`).

---

## 📦 Tareas de Demostración y Benchmarking Completadas

- [x] Descarga de pesos de modelo base `lingbot-map.pt` (4.4 GB).
- [x] Descarga del modelo ONNX de segmentación de cielo `skyseg.onnx` (168 MB).
- [x] Conversión de secuencias de imágenes de ejemplo a MP4 (`courthouse.mp4`, `loop.mp4`, `university.mp4`).
- [x] Descarga de vídeos largos de demo oficiales de Hugging Face (`indoor_travel.MP4` de 25.000 frames, `lingbo_world_frames.mp4`, `lingbo_world2_frames.mp4`).
- [x] Creación de `AGENTS.md` y las 11 skills especializadas en `.agents/skills/`.

---

## 🚀 Tareas Secundarias / Futuras

- [ ] **Renderizado Batch Offline Masivo:**
  - Compilar extensiones CUDA locales en `demo_render/render_cuda_ext`.
  - Ejecutar `demo_render/batch_demo.py` sobre `videos/official_demos/indoor_travel.MP4`.
- [ ] **Aceleración con `torch.compile`:**
  - Probar la flag `--compile` sobre el vídeo del coche para verificar el aumento en FPS.
- [ ] **Evaluación Cuantitativa:**
  - Correr `benchmark/run.py` sobre secuencias estándar para comparar métricas ATE/RPE de trayectoria.
