---
name: lingbot-map-kvcache
description: Gestión de la KV Cache temporal, compresión de memoria, FlashInfer paged attention, fallback SDPA y políticas de keyframing
---

# Skill: LingBot-Map KV Cache & Streaming Memory

Esta skill detalla el funcionamiento interno de la memoria temporal del transformer causal, ubicado en `lingbot_map/layers/flashinfer_cache.py` y `lingbot_map/aggregator/stream.py`.

## 1. Modos de Atención y Fallback
- **FlashInfer (`FlashInferBlock`):**
  - Implementa paged KV cache en memoria global de la GPU.
  - Elimina la fragmentación de tensores al crecer dinámicamente en bloques paginados.
- **SDPA (`SDPABlock`):**
  - Fallback con `torch.nn.functional.scaled_dot_product_attention`.
  - Mantiene un buffer continuo con recortes de ventana (`kv_cache_sliding_window`).
  - Activación: `--use_sdpa` en la CLI.

## 2. Estrategia de Keyframing (`keyframe_interval`)
En `lingbot_map/models/gct_stream.py`:
- Los embeddings de posición temporal (3D RoPE) se saturan más allá de **320 vistas**.
- Para secuencias largas, no todos los frames se almacenan en la memoria histórica:
  - Solo los frames donde `t % keyframe_interval == 0` guardan sus vectores $K$ y $V$.
  - Los frames intermedios se decodifican causalmente contra la memoria acumulada, pero no incrementan el tamaño del cache.

## 3. Parámetros Críticos del Agregador
- `sliding_window_size`: Limita el alcance de atención hacia el pasado (-1 para causal completa).
- `num_frame_for_scale`: Fotogramas iniciales dedicados a anclar la escala métrica global del mundo.
- `attend_to_special_tokens`: Permite a los tokens de cámara atender a tokens de anclaje de coordenadas.
