# Guía Oficial de Uso de Docker - LingBot-Map
**Imagen:** `wisrovi/lingbot:v1.0`

## 1. Construcción de la Imagen Docker
Para construir la imagen localmente:
```bash
docker build -t wisrovi/lingbot:v1.0 .
```

## 2. Subida a DockerHub
```bash
docker login
docker push wisrovi/lingbot:v1.0
```

## 3. Ejecución en Servidor con GPUs (ej. 2x NVIDIA L4)

### Comando estándar con Docker:
```bash
docker run --gpus all --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.0
```

### O pasando parámetros personalizados:
```bash
docker run --gpus all --rm \
    -v /ruta/a/mis_videos:/input \
    -v /ruta/a/mis_resultados:/output \
    wisrovi/lingbot:v1.0 \
    --input /input/william.mp4 \
    --output /output \
    --fps 6.0 \
    --window_size 16 \
    --overlap_keyframes 4
```

## 4. Estructura de Salida Generada en `/output`
Al terminar la ejecución, la carpeta montada `/output` contendrá:
- `scene_full.ply`: Nube de puntos 3D completa limpia sin cielo (para CloudCompare y MeshLab).
- `scene_blender.glb`: Modelo 3D sólido con micro-esferas y cámaras posicionales (para Blender).
- `camera_extrinsics.npy`: Matrices de pose y trayectoria de cámara (S, 3, 4).
- `camera_intrinsics.npy`: Matrices intrínsecas de calibración (S, 3, 3).
- `input_images_tensor.npy`: Tensores de los fotogramas procesados normalizados.
- `checkpoints/predictions_raw.pt`: Checkpoint de tensores de profundidad, mapas de confianza y transformaciones SE(3).
