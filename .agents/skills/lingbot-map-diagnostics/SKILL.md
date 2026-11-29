---
name: lingbot-map-diagnostics
description: Diagnóstico de fallos de GPU, kernel mismatch, resolución de problemas de compilación JIT de FlashInfer y profiling de VRAM
---

# Skill: LingBot-Map Diagnostics & Hardware Troubleshooting

Esta skill proporciona recetas de depuración para resolver fallos frecuentes de CUDA, memoria y backends de atención en LingBot-Map.

## 1. Kernel Mismatch & Drivers NVIDIA
Si `nvidia-smi` falla con:
> `NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.`

**Diagnóstico rápido:**
```bash
uname -r
dpkg -l | grep linux-modules-nvidia
```
**Solución:** Instalar el paquete de módulos open correspondiente al kernel activo (ejemplo para `7.0.0-43-generic`):
```bash
sudo apt-get install -y linux-modules-nvidia-580-open-$(uname -r)
sudo modprobe nvidia
```

## 2. Fallos de Compilación JIT de FlashInfer
FlashInfer requiere un compilador C++/CUDA funcional. Si la compilación JIT falla en tiempo de ejecución:
1. **Fallback inmediato a SDPA:** Pasar `--use_sdpa` a `demo.py` o scripts de renderizado.
2. **Forzar instalación de caché JIT precompilada:**
   ```bash
   pip install flashinfer-jit-cache -f https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/
   ```

## 3. Profiling de Rendimiento y Memoria
Para medir el rendimiento de la arquitectura GCT (latencia y consumo de VRAM):
```bash
# Profiling con backend FlashInfer y bfloat16
python gct_profile.py --backend flashinfer --dtype bf16 --compile

# Profiling de memoria de la KV cache
python scripts/benchmark_gct_memory.py
```

## 4. OOM (Out Of Memory) en GPU
Si la tarjeta gráfica se queda sin VRAM en vídeos largos:
1. Aumentar `--keyframe_interval` (de 2 a 4 o 6).
2. Reducir `--window_size` en modo windowed (ej. de 128 a 64).
3. Reducir los FPS de entrada: `--fps 5`.
4. Activar `--offload_to_cpu` para descargar tensores pasados a la RAM del sistema.
