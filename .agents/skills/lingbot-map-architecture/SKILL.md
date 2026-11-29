---
name: lingbot-map-architecture
description: Detalles de la arquitectura GCT, capas internas, RoPE 3D, tokens especiales y cabezales DPT / Causal Camera
---

# Skill: LingBot-Map Model Architecture Deep-Dive

Esta skill documenta la estructura interna de módulos y tensores de la red neuronal para tareas de depuración, exportación a TorchScript/ONNX o modificación de capas.

## 1. Componentes Principales del Modelo (`lingbot_map/`)
```
GCTStream (gct_stream.py)
├── Vision Transformer Backbone (ViT-Base con patch 14x14)
├── Rotary Position Embeddings 3D (layers/rope.py - WanRotaryPosEmbed)
├── AggregatorStream (aggregator/stream.py)
│    ├── Paged KV Cache (FlashInfer o SDPA)
│    ├── Temporal Causal Attention
│    └── Scale Token & Anchor Tokens
└── Prediction Heads
     ├── CameraCausalHead (heads/camera_head.py): Emite poses SE(3) e intrínsecos
     └── DPTHead (heads/dpt_head.py): Emite mapas densos de profundidad y confianza
```

## 2. El Mecanismo 3D RoPE (Rotary Position Embeddings)
- A diferencia de los modelos 2D estándar, GCT codifica simultáneamente coordenadas de píxel $(u, v)$ y posición temporal $t$ en los ángulos rotatorios de las cabezas de atención.
- La ventana de entrenamiento temporal es de **320 vistas**. Superar 320 vistas en una única secuencia continua de KV cache sin vaciado o keyframing provoca una saturación en las frecuencias rotacionales y deriva métrica.

## 3. Flujo de Datos por Frame en Inferencia Streaming
1. **Entrada:** Imagen $[1, 3, H, W]$.
2. **Patch Embed:** Proyección a tokens $[1, N, D]$ donde $N = (H/14) \times (W/14)$.
3. **Paso Causal:** Los tokens de la imagen actual atienden a la memoria histórica almacenada en la KV cache paginada (`flashinfer_cache.py`).
4. **Actualización de Memoria:** Si el frame cumple la condición de `--keyframe_interval`, sus claves y valores $(K, V)$ se anexan a la memoria paginada; si no, se descartan tras la predicción.
5. **Salida:** Matriz de cámara actual ($w2c$ / $c2w$) y nube de puntos local desproyectada con mapa de confianza.
