# rag-seguridad-minera

Asistente con IA que responde preguntas sobre el reglamento colombiano de seguridad en labores mineras subterráneas (**Decreto 1886 de 2015**, con las modificaciones del **Decreto 944 de 2022**) y cita el artículo exacto de cada respuesta. Si la norma no cubre la pregunta, lo dice en lugar de inventar.

`Python 3.13` · `Azure OpenAI` · `RAG` · `OCR` · `FastAPI` · `Docker` · `pandas`

### ▶ Demo en vivo: **https://rag-seguridad-minera-f8cvf0b9gpcegteb.westus3-01.azurewebsites.net**

Escriba cualquier pregunta sobre seguridad minera subterránea. Se ejecuta en Azure App Service (plan gratuito): la primera carga puede tardar hasta un minuto mientras el servidor despierta. Para controlar costos hay un límite de 5 preguntas por minuto por visitante y 200 por día.

> Proyecto de portafolio preparado para la vacante de Ingeniero de IA de Mineros S.A. No oficial ni afiliado a Mineros S.A. ni a ninguna entidad; el logo se usa solo como referencia de la vacante. No constituye asesoría legal.

![Respuesta real con cita al Art. 5 del Decreto 1886 de 2015](docs/demo.png)

## Cómo funciona

```
PDF oficial + PDF escaneado ──► texto (PyMuPDF, NFKC) ──► un fragmento por artículo
      ──► embeddings (Azure OpenAI) ──► búsqueda top-5 por similitud ──► respuesta con citas (gpt-4.1-mini)
```

1. **Ingesta** (`ingest.py`): descarga los PDF públicos, limpia encabezados de página, divide el texto por `ARTÍCULO N`, y parte los artículos largos (p. ej. el Art. 7 de definiciones) por párrafos.
2. **Vigencia**: el Decreto 944 de 2022 reescribe 25 artículos y el Capítulo III (Arts. 14 a 19) del Decreto 1886. El índice guarda **solo la versión vigente** y la cita así: `Art. 2, Dec. 1886/2015 (modificado por Art. 1, Dec. 944/2022)`. La lista detectada coincide con la del Art. 27 del Decreto 944.
3. **Respuesta** (`rag.py`): recupera los 5 artículos más parecidos; si ninguno supera el umbral de similitud, **responde "no cubierto" sin llamar al modelo**. Si sigue, el modelo responde solo con esas fuentes y cita `[n]`, que se convierte en la referencia legal. Una cita a una fuente que no existe se elimina.
4. **API y página** (`app.py`): `POST /ask`, `GET /health` y una página de demostración en `/`.

## Datos y calidad del OCR

| Fuente | Contenido | Uso |
|---|---|---|
| Función Pública (texto oficial) | Decreto 1886: 262 artículos | Texto principal |
| ANM (escaneado, capa OCR) | Decreto 1886 | Medición de calidad del OCR |
| ANM (escaneado, capa OCR) | Decreto 944: 27 artículos | Única fuente disponible; texto vigente de los artículos modificados |

Comparando la capa OCR del escaneo del Decreto 1886 con el texto oficial, artículo por artículo:

- **84,0 %** de similitud media de caracteres en los 205 artículos que se pudieron emparejar (`difflib`, primeros 4.000 caracteres de cada artículo).
- **57 de 262 artículos** ni siquiera se detectan en el escaneo, porque el OCR dañó su encabezado.

Por eso el sistema usa el texto oficial cuando existe, y el OCR solo donde no hay alternativa (Decreto 944). El detalle por artículo queda en `data/ocr_report.json`.

## Evaluación

`eval.py` hace 20 preguntas cubiertas por la norma (cada una con el artículo esperado) y 4 fuera de alcance.

Resultados con Azure OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`), diciembre de 2026:

| Métrica | Resultado | Qué mide |
|---|---|---|
| Artículo correcto en top-5 | **95 %** (19/20) | La búsqueda encuentra el artículo esperado |
| Cita correcta | **95 %** (19/20) | La respuesta cita el artículo esperado |
| Rechazo fuera de alcance | **100 %** (4/4) | Dice "no cubierto" cuando la norma no aplica |
| Rechazo indebido | **0 %** (0/20) | Pregunta cubierta que no respondió (menor es mejor) |

**Fallo conocido:** "¿A quiénes se aplica el reglamento…?" (Art. 2, modificado por el Decreto 944). La pregunta usa las mismas palabras que casi todos los artículos ("reglamento de seguridad en labores mineras"), así que la búsqueda prioriza artículos generales y el modelo cita los Arts. 12 y 24. Las preguntas sobre el reglamento en sí, y no sobre un tema concreto, son el punto débil actual; una búsqueda híbrida (palabras clave + embeddings) es la mejora natural.

La evaluación también encontró un error real: el OCR del Decreto 944 escribe "Ámbito de aplicación**,**" con coma en lugar de punto, lo que dejaba el artículo sin título. Corregirlo eliminó un rechazo indebido. El detalle por pregunta queda en `data/eval_results.csv`.

## Ejecutarlo

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows; en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # endpoint, clave y nombres de deployment de Azure OpenAI
python ingest.py            # descarga, divide por artículos, construye el índice
uvicorn app:app             # http://localhost:8000  (documentación de la API en /docs)
python eval.py              # tabla de evaluación
python test_rag.py          # pruebas con un cliente simulado, sin Azure
```

Con Docker (el índice ya construido se copia a la imagen; las credenciales se pasan al ejecutar, nunca se incluyen en la imagen):

```bash
docker build -t rag-seguridad-minera .
docker run --env-file .env -p 8000:8000 rag-seguridad-minera
```

### Ejemplo de la API

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "¿Qué se necesita para reiniciar labores en un frente abandonado?"}'
```

Formato de la respuesta (`score` es la similitud coseno, entre 0 y 1):

```
{"answered": true | false,
 "answer": "texto con citas como [Art. 4, Dec. 1886/2015]",
 "sources": [{"ref": "...", "score": 0.0-1.0, "snippet": "..."}],
 "cited": ["Art. 4, Dec. 1886/2015"]}
```

## Decisiones de diseño

- **Sin fuente no hay respuesta**: umbral de similitud antes de llamar al modelo, y respuesta explícita "no cubierto".
- **Citas verificables**: el modelo cita por número; el código traduce el número a la referencia legal y descarta números inexistentes.
- **Seguridad**: las claves viven en un `.env` local, ignorado por git y por Docker; la página inserta la respuesta del modelo como texto, nunca como HTML; la API valida la longitud de la pregunta.
- **Pruebas sin costo**: `test_rag.py` usa un cliente simulado, así que la integración continua corre sin credenciales.

## Limitaciones

- Solo cubre los Decretos 1886 de 2015 y 944 de 2022, en el texto disponible públicamente.
- El texto del Decreto 944 proviene del OCR de un escaneo y conserva algunos errores de reconocimiento.
- No se ejecuta un OCR propio: se usa la capa OCR que ya trae el escaneo y se mide su calidad.
