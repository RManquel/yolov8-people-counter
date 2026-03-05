# Ejecutar contenedor

sudo docker start -ai people-counter

## Entrar a la carpeta

cd /workspace/yolov8-people-counter/

## Doble check

python3 - <<'EOF'
import torch, cv2
from ultralytics import YOLO

print("Torch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
print("OpenCV:", cv2.__version__)
print("YOLO OK")
EOF

## Ejecutar

python3 main.py --config configs/config.yaml

##
jtop abre el monitor de recursos

# People Counter — NVIDIA Jetson Orin NX

Sistema profesional de **conteo bidireccional de personas** en tiempo real,  
optimizado para **Jetson Orin NX 16GB / JetPack 5.1.1**.

---

## Stack técnico

| Componente | Tecnología |
|---|---|
| Detección | YOLOv8n (Ultralytics) |
| Tracking | ByteTrack (incluido en Ultralytics) |
| Aceleración | CUDA 11.4 · cuDNN · FP16 |
| Video | OpenCV GStreamer / V4L2 / RTSP |
| Config | YAML |

---

## Estructura del proyecto

```
people_counter_jetson/
├── configs/
│   └── config.yaml          # Toda la configuración
├── models/
│   ├── yolov8n.pt           # Weights (descargar con download_model.py)
│   └── download_model.py    # Script de descarga
├── src/
│   ├── detector.py          # YOLOv8 inference wrapper
│   ├── tracker.py           # ByteTrack / SORT multi-object tracker
│   ├── counter.py           # Conteo bidireccional con línea virtual
│   ├── alert_manager.py     # Sistema de alertas (REST/MQTT/Webhook)
│   └── video_stream.py      # Captura de video en hilo separado
├── utils/
│   └── gpu_utils.py         # CUDA utilities para Jetson
├── main.py                  # Entry point
├── requirements.txt         # Dependencias (sin PyTorch)
└── logs/                    # Auto-generado en tiempo de ejecución
```

---

## Instalación en Jetson Orin NX

### 1 · Prerrequisitos (JetPack 5.1.1 preinstalado)

```bash
# Verificar CUDA
nvcc --version       # debe mostrar 11.4

# Verificar PyTorch NVIDIA
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

> **Si PyTorch no está instalado**, descarga el wheel oficial:  
> [NVIDIA PyTorch para JetPack](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)
>
> ```bash
> pip install torch-2.x.x+nv23.xx-cp38-cp38-linux_aarch64.whl
> ```

### 2 · Clonar e instalar dependencias

```bash
cd people_counter_jetson
pip install -r requirements.txt
```

> **OpenCV**: usa la versión preinstalada de JetPack.  
> No instales `opencv-python` via pip, puede reemplazar la build con soporte CUDA de Jetson.

### 3 · Descargar modelo YOLOv8

```bash
python models/download_model.py
# Alternativas más precisas:
python models/download_model.py --model yolov8s.pt
```

---

## Uso

### Cámara USB
```bash
python main.py --config configs/config.yaml
```

### Stream RTSP
```bash
python main.py --source "rtsp://user:pass@192.168.1.100/stream"
```

### Archivo de video
```bash
python main.py --source /path/to/video.mp4
```

### Modo headless (sin ventana — 24/7 producción)
```bash
python main.py --no-window
```

### Teclas durante ejecución

| Tecla | Acción |
|---|---|
| `q` | Salir |
| `r` | Reset de contadores y tracker |

---

## Configuración (`configs/config.yaml`)

| Parámetro | Descripción |
|---|---|
| `video.source` | `0` (USB) · `"rtsp://..."` · `"/path/video.mp4"` |
| `model.confidence_threshold` | Umbral mínimo de detección (0.0–1.0) |
| `model.use_fp16` | FP16 half precision para GPU |
| `counter.line_position` | Posición fraccional de la línea (0.0–1.0) |
| `counter.line_orientation` | `"horizontal"` o `"vertical"` |
| `counter.cooldown_frames` | Frames de espera antes de recontar mismo ID |
| `alert.threshold` | Conteo NET que activa la alerta (ej: 20000) |

---

## Overlay en pantalla

```
IN:  142
OUT: 98
NET: 44
FPS: 28.3
NORMAL              ← verde en condición normal
                    ← "⚠ ALERTA ACTIVADA" en rojo si NET >= threshold
```

---

## Sistema de alertas

Cuando `NET_COUNT >= alert.threshold`:

- 🔴 Overlay cambia a rojo
- 📋 Log en consola con timestamp
- 🏳️ Flag `alert_manager.is_active = True`

**Integraciones disponibles** (activar en `config.yaml`):

```yaml
alert:
  rest_api:
    enabled: true
    url: "http://mi-servidor/api/alert"
  mqtt:
    enabled: true
    broker: "192.168.1.50"
    topic: "edificio/planta1/alerta"
  webhook:
    enabled: true
    url: "http://mi-servidor/webhook"
```

---

## Optimización Jetson

- **FP16**: inferencia en half-precision reduce latencia ~40%
- **cuDNN benchmark**: auto-optimiza kernels en primera ejecución
- **TF32**: habilitado para multiplicaciones de matrices
- **GStreamer pipeline**: camino GPU-directo para cámara USB
- **VideoStream threading**: captura desacoplada de procesamiento
- **Preparado para TensorRT**: exportar con:

```bash
yolo export model=models/yolov8n.pt format=engine device=0
```

---

## Soporte de hardware verificado

| Hardware | Estado |
|---|---|
| Jetson Orin NX 16GB | ✅ Target principal |
| Jetson AGX Orin 64GB | ✅ Compatible |
| Jetson Orin Nano | ✅ Compatible (reducir batch) |

---

## Licencia

MIT — Uso y modificación libre para proyectos propios y comerciales.