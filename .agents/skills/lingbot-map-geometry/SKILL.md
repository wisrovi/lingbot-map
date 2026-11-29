---
name: lingbot-map-geometry
description: Operaciones geométricas 3D, transformaciones SE(3), desproyección de profundidad a nubes de puntos y alineación Umeyama/ICP
---

# Skill: LingBot-Map 3D Geometry & Transformations

Esta skill reúne la formulación matemática y funciones de geometría epipolar, matrices de cámara y posprocesamiento de nubes de puntos implementadas en `lingbot_map/utils/geometry.py`.

## 1. Convención de Coordenadas y Matrices de Cámara
- **Extrínsecos ($E$):** Matriz $4 \times 4$ de transformación World-to-Camera ($w2c$) o Camera-to-World ($c2w$).
  - La inversión cerrada de matrices en el grupo Lie $SE(3)$ se realiza mediante:
    ```python
    from lingbot_map.utils.geometry import closed_form_inverse_se3_general
    c2w = closed_form_inverse_se3_general(w2c)
    ```
- **Intrínsecos ($K$):** Matriz $3 \times 3$ con distancia focal $(f_x, f_y)$ y punto principal $(c_x, c_y)$.
  - Normalización en base a resolución de parche: $H, W$ redimensionados típicamente a múltiplos de 14 (ej. 518x378 o 518x294).

## 2. Decodificación de Poses de Cámara
El cabezal predictivo `CameraCausalHead` emite una codificación compacta de rotación y traslación:
```python
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, img_size=(H, W))
```

## 3. Desproyección de Profundidad a Puntos 3D
Para convertir mapas de disparidad/profundidad proyectada en coordenadas métricas euclidianas 3D:
```python
import torch

def backproject_depth(depth, intrinsics):
    """
    depth: [H, W]
    intrinsics: [3, 3]
    return: pts3d [H, W, 3]
    """
    H, W = depth.shape
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    x = (x - cx) / fx
    y = (y - cy) / fy
    z = depth
    pts3d = torch.stack([x * z, y * z, z], dim=-1)
    return pts3d
```

## 4. Alineación Umeyama e ICP para Evaluación
Para alinear la trayectoria predicha con el Ground Truth (escala, rotación y traslación $Sim(3)$):
- Umeyama calcula la transformación de similitud en forma cerrada.
- ICP (Iterative Closest Point) refina el ajuste fino residual contra la nube LiDAR de referencia.
