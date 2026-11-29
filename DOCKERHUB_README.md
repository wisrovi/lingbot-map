# 🌌 LingBot-Map: Feed-Forward Streaming 3D Reconstruction & Odometry

[![Docker Pulls](https://img.shields.io/docker/pulls/wisrovi/lingbot?style=for-the-badge&logo=docker&color=2496ED)](https://hub.docker.com/r/wisrovi/lingbot)
[![Docker Image Size](https://img.shields.io/docker/image-size/wisrovi/lingbot/latest?style=for-the-badge&color=blue)](https://hub.docker.com/r/wisrovi/lingbot)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1%20%7C%20PyTorch%202.4.0-76B900?style=for-the-badge&logo=nvidia)](https://pytorch.org/)
[![Author](https://img.shields.io/badge/Author-William%20Rodriguez%20(Wisrovi)-orange?style=for-the-badge&logo=orcid)](https://orcid.org/0009-0005-0710-1861)

Imagen oficial en Docker de **LingBot-Map**, el modelo fundacional *feed-forward* de visión artificial para **reconstrucción 3D densa y odometría visual en tiempo real** a partir de vídeo monocular o secuencias continuas de imágenes RGB.

Empaquetada con aceleración **NVIDIA CUDA 12.1**, **PyTorch 2.4.0**, modelo unificado **LingBot-Map (4.4 GB)** preinstalado, segmentador de cielo **SkySeg ONNX** integrado y exportadores directos para **Blender (.glb con esferitas PBR)** y **CloudCompare (.ply denso)**.

---

## ⚡ Quickstart en 1 Línea (GPU)

Solo monta tu carpeta con el vídeo de entrada (`/input`) y la carpeta de destino (`/output`):

```bash
docker run --gpus all --ipc=host --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.1
```

> [!NOTE]
> El contenedor detecta automáticamente cualquier vídeo (`.mp4`, `.mov`, `.mkv`, `.avi`) o carpeta de fotogramas dentro de `/input`.

---

## 🚀 Opciones y Modos de Ejecución

### 1. Inferencia Ultrarrápida y Nube Liviana (`--keyframes_only_points`)
Para secuencias largas o si deseas abrir la nube de puntos instantáneamente en Blender o CloudCompare sin sobrecargar la RAM:
```bash
docker run --gpus all --ipc=host --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.1 \
    --keyframes_only_points \
    --fps 6.0
```

### 2. Filtrado Semántico de Cielo en Exteriores (`--mask_sky`)
Activado por defecto en la `v1.1`. Descarta el ruido del cielo infinito mediante el modelo ONNX en GPU:
```bash
docker run --gpus all --ipc=host --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.1 \
    --mask_sky
```

### 3. Ajuste de Ventana Temporal (Windowed Inference)
Para secuencias que superan los 500 fotogramas continuos:
```bash
docker run --gpus all --ipc=host --rm \
    -v $(pwd)/input:/input \
    -v $(pwd)/output:/output \
    wisrovi/lingbot:v1.1 \
    --window_size 32 \
    --overlap_keyframes 8 \
    --keyframe_interval 2
```

---

## 📂 Archivos Entregables Generados en `/output`

Al finalizar el proceso, encontrarás en tu carpeta montada:

| Archivo | Propósito | Software Recomendado |
|---|---|---|
| `scene_blender.glb` | Malla 3D con esferitas sólidas PBR, colores RGB y visualización de conos de cámaras | **Blender**, MeshLab, Visores Web GLB |
| `scene_full.ply` | Nube de puntos 3D densa completa con colores RGB calibrados | **CloudCompare**, MeshLab, Open3D |
| `camera_extrinsics.npy` | Matrices SE(3) de trayectoria de cámara $4 \times 4$ por cada frame | Python, SciPy, NumPy |
| `camera_intrinsics.npy` | Matriz $K$ de calibración focal y centro óptico | OpenCV, Nerfstudio |
| `input_images_tensor.npy` | Tensor preprocesado $(N, 3, 518, 518)$ | Validación analítica |
| `checkpoints/predictions_raw.pt` | Tensores crudos de profundidad, confianza y latentes | Reentrenamiento o fine-tuning |

---

## 📋 Tabla Completa de Argumentos

| Parámetro | Default | Descripción |
|---|---|---|
| `--input` | `/input` | Ruta del vídeo o carpeta con imágenes PNG/JPG |
| `--output` | `/output` | Ruta donde se depositan los modelos y nubes 3D |
| `--fps` | `6.0` | Frecuencia de muestreo temporal del vídeo |
| `--image_size` | `518` | Resolución cuadrada de entrada de la red GCT |
| `--window_size` | `16` | Tamaño de ventana de atención temporal |
| `--overlap_keyframes` | `4` | Número de keyframes de solape entre ventanas |
| `--keyframe_interval` | `2` | Intervalo de fotogramas clave en memoria |
| `--mask_sky` | `True` | Segmenta y elimina puntos de cielo en exteriores |
| `--keyframes_only_points`| `False`| Desproyecta puntos solo en keyframes (reduce un 80% el tamaño) |
| `--keyframe_step` | `2` | Salto de keyframes para desproyección |

---

## 👤 Autoría y Créditos
- **Mantenimiento y Dockerización Oficial:** William Steve Rodriguez Villamizar ([Wisrovi](https://github.com/wisrovi))
- **Contacto Oficial:** `wisrovi.rodriguez@gmail.com`
- **Sitio Web:** [wisrovi.dev](https://wisrovi.dev)
- **ORCID:** [0009-0005-0710-1861](https://orcid.org/0009-0005-0710-1861)
- **Modelo Base:** Robbyant Team (`robbyant/lingbot-map`). Licencia Apache 2.0.
