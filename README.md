# Procesador de Fotos Carné Automático

Este proyecto proporciona un script en Python para procesar automáticamente imágenes y convertirlas en fotos tipo carné, con recorte centrado, fondo blanco y cumplimiento de especificaciones clave como no cortar la frente.

## Características

- **Detección y alineación facial:** Utiliza MediaPipe para detectar rostros y puntos clave, y alinea la imagen para corregir la rotación.
- **Recorte inteligente:** Recorta el rostro con márgenes configurables para asegurar que no se corte la frente y se mantenga una proporción adecuada.
- **Fondo blanco automático:** Elimina el fondo original de la imagen y lo reemplaza por un fondo blanco puro.
- **Manejo de errores:** Las imágenes que no pueden ser procesadas con confianza se mueven a una carpeta de errores, con un registro del motivo.
- **Configuración flexible:** Parámetros clave como el tamaño de salida, la relación de aspecto y los márgenes son configurables a través de la línea de comandos o un archivo YAML.
- **Registro detallado:** Genera logs y metadatos JSON para cada imagen procesada, facilitando la auditoría y el seguimiento.

## Requisitos

- Python 3.11+
- `pip` (gestor de paquetes de Python)

## Instalación

Sigue estos pasos para configurar el entorno y las dependencias:

1.  **Clonar el repositorio (si aplica) o navegar a la carpeta del proyecto:**
    ```bash
    cd photo_carnet_processor
    ```

2.  **Crear un entorno virtual:**
    ```bash
    python3.11 -m venv venv
    ```

3.  **Activar el entorno virtual:**
    -   En Linux/macOS:
        ```bash
        source venv/bin/activate
        ```
    -   En Windows:
        ```bash
        .\venv\Scripts\activate
        ```

4.  **Instalar las dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

## Uso

El uso del script es sencillo y se basa en un comando principal. El flujo de trabajo es el siguiente:

1.  **Copiar imágenes a la carpeta `input/`:** Coloca todas las fotos que deseas procesar en la carpeta `photo_carnet_processor/input/`.

2.  **Ejecutar el comando de procesamiento:**
    ```bash
    python -m src.main process
    ```
    Este comando procesará todas las imágenes en `input/`, guardará los resultados en `output/` y moverá las imágenes con errores a `error/`.

3.  **Revisar resultados:**
    -   Las fotos carné generadas se encontrarán en `photo_carnet_processor/output/`.
    -   Las imágenes que no pudieron ser procesadas (junto con un archivo JSON explicando el motivo) se encontrarán en `photo_carnet_processor/error/`.
    -   Los logs y metadatos JSON detallados de cada procesamiento se guardarán en `photo_carnet_processor/artifacts/`.

### Parámetros de Configuración (CLI)

Puedes personalizar el comportamiento del script usando los siguientes argumentos de línea de comandos. Estos anularán los valores por defecto o los definidos en `config.yaml`.

-   `--config` o `-c`: Ruta a un archivo de configuración YAML personalizado.
-   `--input-dir` o `-i`: Directorio de entrada de imágenes (por defecto: `input/`).
-   `--output-dir` o `-o`: Directorio de salida de imágenes procesadas (por defecto: `output/`).
-   `--error-dir` o `-e`: Directorio para imágenes con errores (por defecto: `error/`).
-   `--size` o `-s`: Tamaño de salida de la imagen, por ejemplo, `'600x800'` (ancho x alto).
-   `--ratio` o `-r`: Relación de aspecto de salida, por ejemplo, `'3:4'` o `'4:5'`.
-   `--format` o `-f`: Formato de salida de la imagen, por ejemplo, `'jpg'` o `'png'`.
-   `--top-margin`: Ratio de la altura de la cara para expandir el margen superior (ej: `0.35`).
-   `--bottom-margin`: Ratio de la altura de la cara para expandir el margen inferior (ej: `0.45`).
-   `--side-margin`: Ratio del ancho de la cara para expandir los márgenes laterales (ej: `0.30`).
-   `--min-headroom`: Ratio mínimo de espacio superior en la imagen final (ej: `0.10`).

**Ejemplos:**

```bash
# Procesar con relación de aspecto 4:5 y tamaño 800x1000
python -m src.main process --ratio 4:5 --size 800x1000

# Procesar con un margen superior más conservador
python -m src.main process --top-margin 0.40

# Usar un archivo de configuración YAML personalizado
python -m src.main process --config my_custom_config.yaml
```

### Archivo de Configuración (`config.yaml`)

El proyecto genera un archivo `config.yaml` por defecto en la raíz del proyecto. Puedes modificar este archivo para ajustar los parámetros sin necesidad de pasarlos por la línea de comandos. Un ejemplo de `config.yaml` es:

```yaml
# Contenido de config.yaml (generado automáticamente)
# Puedes modificar estos valores o crear tu propio archivo y usar --config
artifacts_dir: artifacts
aspect_ratio: 3:4
error_dir: error
expand_bottom_ratio: 0.45
expand_sides_ratio: 0.3
expand_top_ratio: 0.35
face_detection_model: mediapipe
input_dir: input
json_dir: artifacts/json
logs_dir: artifacts/logs
max_blur_score: 100.0
max_halo_score: 50.0
min_face_confidence: 0.7
min_headroom_ratio: 0.1
output_dir: output
output_format: jpg
output_quality: 95
output_size:
- 600
- 800
segmentation_model: rembg
```

## Estructura del Proyecto

```
photo_carnet_processor/
  input/             # Imágenes de entrada
  output/            # Imágenes procesadas con éxito
  error/             # Imágenes con errores de procesamiento
  artifacts/         # Archivos generados (logs, metadatos JSON)
    json/            # Metadatos JSON por imagen
    logs/            # Archivos de log
  src/               # Código fuente del proyecto
    __init__.py
    main.py          # Punto de entrada CLI
    pipeline.py      # Orquestación del flujo de procesamiento
    detectors.py     # Detección de rostros y landmarks
    cropper.py       # Recorte y alineación facial
    segmenter.py     # Segmentación de fondo
    exporters.py     # Exportación de imágenes y metadatos
    quality.py       # Métricas de calidad de imagen
    config.py        # Gestión de configuración
    utils.py         # Funciones de utilidad (logging, directorios)
  requirements.txt   # Dependencias del proyecto
  README.md          # Este archivo
  config.yaml        # Archivo de configuración por defecto
```

## Troubleshooting

-   **"No se detectó ninguna cara principal con confianza."**: Asegúrate de que la imagen tenga un rostro claro y bien iluminado. La confianza de detección se puede ajustar en `config.yaml`.
-   **"Fallo la segmentación del fondo."**: La segmentación puede fallar en imágenes con fondos muy complejos o sujetos que se mezclan con el fondo. Intenta con imágenes más contrastadas.
-   **Imágenes borrosas en la salida**: Aunque el script intenta mantener la calidad, la resolución de la imagen de entrada y los parámetros de redimensionamiento pueden afectar. Asegúrate de usar imágenes de buena calidad.

## Desarrollo y Pruebas

Para ejecutar las pruebas unitarias (aún no implementadas en esta versión inicial, pero se recomienda añadir Pytest):

```bash
# Activar el entorno virtual
source venv/bin/activate
# Instalar pytest si no está ya en requirements.txt
pip install pytest
# Ejecutar pruebas
pytest
```

## Contacto

Para soporte o preguntas, por favor contacta al equipo de desarrollo.
