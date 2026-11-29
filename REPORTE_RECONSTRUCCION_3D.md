# Reporte Técnico de Reconstrucción 3D - LingBot-Map (/goal)

- **Vídeo analizado:** `example/car/william.mp4`
- **Descripción del Escaneo:** Inspección peatonal continua en 360° (2 vueltas completas al vehículo, escaneo cenital del techo, apertura de puerta y captura del interior)
- **Fotogramas Muestreados:** 1049 frames procesados a 6.0 FPS
- **Resolución por frame:** 518 x 518
- **Estrategia Numérica:** Modo por Ventanas (`windowed` 16 vistas, 4 overlap) con transformaciones SE(3) Umeyama y KV Cache reciclada por ciclo
- **Filtrado Semántico:** Segmentación de cielo con red ONNX (`skyseg.onnx`) para eliminar geometría infinita

## Desglose Cronológico de Tiempos

| Fase | Descripción | Tiempo Aprox. |
|---|---|---|
| **1. Extracción y Preprocesado** | Decodificación OpenCV, muestreo y resizing a 518x518 | ~19.9 s |
| **2. Inferencia GCT por Ventanas** | 53 Ventanas causales con alineación SE(3) (1.049 fotogramas) | ~11 h 13 min |
| **3. Segmentación ONNX & Export 3D** | Filtrado de cielo, desproyección global y escritura | ~9.58 min |
| **TIEMPO TOTAL PIPELINE** | Ejecución autónoma completa sin fallos | **~11 h 25 min** |

## Entregables 3D Generados y Verificados

- **Modelo Escena GLB (con trayectoria de cámaras):** [`car_360_scene.glb`](file:///home/wisrovi/Documents/lingbot-map/car_360_scene.glb) (534.33 MB)
- **Nube de Puntos Densa PLY (limpia sin cielo):** [`car_360_scene.ply`](file:///home/wisrovi/Documents/lingbot-map/car_360_scene.ply) (534.20 MB, 35,009,077 puntos)

## Resumen de Validación Geométrica

- **Vértices 3D válidos:** 35,009,077
- **Escala de escena calculada:** 2.37 unidades métricas relativas
- **Cámaras registradas en escena:** 1.049 poses SE(3) consistentes
