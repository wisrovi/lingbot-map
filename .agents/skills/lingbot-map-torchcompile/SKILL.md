---
name: lingbot-map-torchcompile
description: Optimización con torch.compile, CUDAGraphs, gestión de PYTORCH_CUDA_ALLOC_CONF y resolución de errores con expandable_segments
---

# Skill: LingBot-Map torch.compile & Kernel Optimization

Esta skill aborda la aceleración mediante `torch.compile`, compatibilidad de grafos CUDA y gestión de memoria del allocator en PyTorch.

## 1. Activación de `torch.compile`
El flag `--compile` compila el bloque Transformer del GCT utilizando `torch.compile(model, mode="reduce-overhead")`:
```bash
python demo.py --model_path lingbot-map.pt --image_folder example/courthouse --compile
```
- **Primera pasada (Warmup):** La primera iteración tarda unos segundos mientras compila los grafos CUDA.
- **Pasadas subsiguientes:** Acelera la inferencia entre un 20% y un 35% de FPS sostenidos.

## 2. El Gotcha Crítico: `expandable_segments` vs `cudagraph_trees`
En `demo.py`:
- `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` evita la fragmentación de VRAM por defecto.
- **Conflicto:** En PyTorch $\le 2.8$, `expandable_segments:True` es **incompatible** con `cudagraph_trees`, provocando:
  ```text
  RuntimeError: Expected curr_block->next == nullptr
  ```
- **Regla del Repo:** Cuando se especifica `--compile`, `demo.py` detecta el argumento antes de importar `torch` y **desactiva automáticamente** `expandable_segments` para permitir que el grafo CUDA compile sin crashear.

## 3. Profiling Comparativo
Para auditar la aceleración exacta en tu hardware:
```bash
python gct_profile.py --backend flashinfer --dtype bf16 --compile
```
