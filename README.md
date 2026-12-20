# MetroPT-3: mantenimiento predictivo del compresor de aire (APU)

Proyecto final de **Analítica de Datos para la Industria** (Universidad de Deusto, curso 2026/2027).
Autores: Iker Morrondo, Igor Ruiz y Diego Razquin.

Lecturas de los sensores de la Unidad de Producción de Aire (APU) de un tren del Metro de Oporto, de
febrero a septiembre de 2020, con 4 averías por fuga de aire. La pregunta: ¿se puede detectar una
fuga con al menos 2 horas de antelación sin falsas alarmas constantes?

## Resultados

- **Horas antes del fallo: no.** En los fallos 1 a 3 las señales no cambian antes de empezar. Solo el fallo 4 se
  anticipa, unos 23 minutos, con una regla sobre el tiempo en carga.
- **Detector final (MLP o regla de 30 minutos en carga):** detecta los 4 fallos a los 35,1, 13,9, 14,2 y 30,2
  minutos de empezar, con 11 falsas alarmas en 21,2 semanas de funcionamiento normal (0,52 por semana).
- **Indicador de la válvula DV:** avisa con 44, 86 y 92 días de antelación de los fallos 1, 2 y 3, que son una
  misma avería. No avisa del fallo 4.
- Con 4 fallos (2 averías independientes) y decisiones tomadas mirando los mismos datos, son resultados
  orientativos. Las conclusiones y limitaciones están en la sección 6 del notebook.

## Estructura

| Archivo | Qué contiene |
|---|---|
| `proyecto.ipynb` | Notebook: documenta cada decisión y genera los ficheros de `data/` y el modelo final |
| `features.py` | Ventanas y características, regla de carga continua, indicador de la válvula DV |
| `modeling.py` | Modelos, validación por fallo, umbral y análisis de costes |
| `detector.py` | Detector final y estado de la válvula (lo usa la API) |
| `service.py` | API de BentoML |
| `app.py` | App de Streamlit |
| `models/` | Modelo final (`detector_apu.joblib`) |
| `data/` | CSV y ficheros que genera el notebook (no se suben a GitHub; Ficheros que genera el notebook y el CSV original (ver Datos para los cuatro que no van en el zip).) |

## Datos


Dataset **MetroPT-3** (Davari, Veloso, Ribeiro y Gama, 2023), del repositorio UCI Machine Learning Repository, con
licencia CC BY 4.0:

- Página: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- DOI: https://doi.org/10.24432/C5VW3R

Por el límite de 50 MB de la entrega, este zip **no incluye cuatro ficheros de `data/`**:
`MetroPT3(AirCompressor).csv` (el dato original, unos 208 MB), `features.parquet`, `features_5min.parquet` y
`features_15min.parquet`.

**Cómo conseguirlos (elige una opción):**

1. Descarga `data_extra` de https://drive.google.com/drive/folders/1CK8asMSRnV6bGnwyRpNdnWaD0EHN7Vj8?usp=drive_link, copia los cuatro ficheros en `data/`.
2. O baja el CSV original de la página de UCI, guárdalo como `data/MetroPT3(AirCompressor).csv` y ejecuta
   `proyecto.ipynb` de arriba abajo: genera los tres `features*.parquet`.

El resto de ficheros de `data/` (el parquet de ventanas de detección, la demo, la válvula, los resultados) ya
vienen en el zip.

Sin esos cuatro ficheros, la página **Datos** del panel de Streamlit avisa de que faltan; las páginas **Modelos** y
**Predicción** funcionan con lo incluido (la API necesita además el modelo de `models/`, que sí va en el zip).

## Instalación

Python 3.12 y un entorno virtual:

```
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Antes de ejecutar nada, coloca el CSV en `data/` (ver *Datos*).

## Cómo ejecutarlo

1. Ejecuta `proyecto.ipynb` de arriba abajo desde la raíz del proyecto. Genera los ficheros de `data/` que usa la
   app y guarda el modelo final (apartado 5.9). Las celdas de 5.5 y 5.7 tardan unos minutos.
2. Arranca la API (escucha en `http://localhost:3000`):

   ```
   bentoml serve service:APU
   ```

3. En otra terminal, arranca la app:

   ```
   streamlit run app.py
   ```

La app tiene tres páginas: **Datos** (exploración, estadísticos y correlaciones), **Modelos** (resultados del notebook y la pestaña *Entrenar y comparar*, donde se entrenan y comparan modelos eligiendo algoritmo, características e hiperparámetros) y **Predicción**, que necesita la API arrancada (la URL se puede cambiar en la barra lateral) y permite subir un CSV propio de lecturas.

## API

| Endpoint | Recibe | Devuelve |
|---|---|---|
| `info` | Nada | Modelo, umbral (0,99), ventanas seguidas (3), regla (30 minutos) |
| `detectar` | Lecturas (`timestamp`, `TP2`, `TP3`, `H1`, `DV_pressure`, `Oil_temperature`, `Motor_current`, `COMP`) de al menos **60 minutos** | Probabilidad, alarma del modelo, alarma de la regla y alarma final |
| `valvula` | Lecturas (`timestamp`, `COMP`, `DV_pressure`) de los **últimos 7 días** | Ciclos con la DV abierta y si el indicador está encendido |

Si las lecturas no cubren lo necesario, responde con un error 400 que lo explica. Documentación interactiva en
`http://localhost:3000`.

## Notas

- `requirements.txt` incluye `setuptools<81` porque BentoML 1.4.12 importa `pkg_resources`.
- Si el almacén de BentoML está vacío, `service.py` importa el modelo de `models/detector_apu.joblib`.
