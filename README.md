# rag-seguridad-minera

Asistente con IA que responde preguntas sobre el reglamento colombiano de seguridad en labores mineras subterrÃ¡neas (**Decreto 1886 de 2015**, con las modificaciones del **Decreto 944 de 2022**) y cita el artÃ­culo exacto de cada respuesta. Si la norma no cubre la pregunta, lo dice en lugar de inventar.

`Python 3.13` Â· `Azure OpenAI` Â· `RAG` Â· `OCR` Â· `FastAPI` Â· `Docker` Â· `pandas`

### â–¶ Demo en vivo: **https://rag-seguridad-minera-f8cvf0b9gpcegteb.westus3-01.azurewebsites.net**

Escriba cualquier pregunta sobre seguridad minera subterrÃ¡nea. Se ejecuta en Azure App Service (plan gratuito): la primera carga puede tardar hasta un minuto mientras el servidor despierta. Para controlar costos hay un lÃ­mite de 5 preguntas por minuto por visitante y 200 por dÃ­a.

> Proyecto de portafolio preparado para la vacante de Ingeniero de IA de Mineros S.A. No oficial ni afiliado a Mineros S.A. ni a ninguna entidad; el logo se usa solo como referencia de la vacante. No constituye asesorÃ­a legal.

![Respuesta real con cita al Art. 5 del Decreto 1886 de 2015](docs/demo.jpg)

## CÃ³mo funciona

```
PDF oficial + PDF escaneado â”€â”€â–º texto (PyMuPDF, NFKC) â”€â”€â–º un fragmento por artÃ­culo
      â”€â”€â–º embeddings (Azure OpenAI) â”€â”€â–º bÃºsqueda top-5 por similitud â”€â”€â–º respuesta con citas (gpt-4.1-mini)
```

1. **Ingesta** (`ingest.py`): descarga los PDF pÃºblicos, limpia encabezados de pÃ¡gina, divide el texto por `ARTÃCULO N`, y parte los artÃ­culos largos (p. ej. el Art. 7 de definiciones) por pÃ¡rrafos.
2. **Vigencia**: el Decreto 944 de 2022 reescribe 25 artÃ­culos y el CapÃ­tulo III (Arts. 14 a 19) del Decreto 1886. El Ã­ndice guarda **solo la versiÃ³n vigente** y la cita asÃ­: `Art. 2, Dec. 1886/2015 (modificado por Art. 1, Dec. 944/2022)`. La lista detectada coincide con la del Art. 27 del Decreto 944.
3. **Respuesta** (`rag.py`): recupera los 5 artÃ­culos mÃ¡s parecidos; si ninguno supera el umbral de similitud, **responde "no cubierto" sin llamar al modelo**. Si sigue, el modelo responde solo con esas fuentes y cita `[n]`, que se convierte en la referencia legal. Una cita a una fuente que no existe se elimina.
4. **API y pÃ¡gina** (`app.py`): `POST /ask`, `GET /health` y una pÃ¡gina de demostraciÃ³n en `/`.

## Datos y calidad del OCR

| Fuente | Contenido | Uso |
|---|---|---|
| FunciÃ³n PÃºblica (texto oficial) | Decreto 1886: 262 artÃ­culos | Texto principal |
| ANM (escaneado, capa OCR) | Decreto 1886 | MediciÃ³n de calidad del OCR |
| ANM (escaneado, capa OCR) | Decreto 944: 27 artÃ­culos | Ãšnica fuente disponible; texto vigente de los artÃ­culos modificados |

Comparando la capa OCR del escaneo del Decreto 1886 con el texto oficial, artÃ­culo por artÃ­culo:

- **84,0 %** de similitud media de caracteres en los 205 artÃ­culos que se pudieron emparejar (`difflib`, primeros 4.000 caracteres de cada artÃ­culo).
- **57 de 262 artÃ­culos** ni siquiera se detectan en el escaneo, porque el OCR daÃ±Ã³ su encabezado.

Por eso el sistema usa el texto oficial cuando existe, y el OCR solo donde no hay alternativa (Decreto 944). El detalle por artÃ­culo queda en `data/ocr_report.json`.

## EvaluaciÃ³n

`eval.py` hace 20 preguntas cubiertas por la norma (cada una con el artÃ­culo esperado) y 4 fuera de alcance.

Resultados con Azure OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`), diciembre de 2026:

| MÃ©trica | Resultado | QuÃ© mide |
|---|---|---|
| ArtÃ­culo correcto en top-5 | **95 %** (19/20) | La bÃºsqueda encuentra el artÃ­culo esperado |
| Cita correcta | **95 %** (19/20) | La respuesta cita el artÃ­culo esperado |
| Rechazo fuera de alcance | **100 %** (4/4) | Dice "no cubierto" cuando la norma no aplica |
| Rechazo indebido | **0 %** (0/20) | Pregunta cubierta que no respondiÃ³ (menor es mejor) |

**Fallo conocido:** "Â¿A quiÃ©nes se aplica el reglamentoâ€¦?" (Art. 2, modificado por el Decreto 944). La pregunta usa las mismas palabras que casi todos los artÃ­culos ("reglamento de seguridad en labores mineras"), asÃ­ que la bÃºsqueda prioriza artÃ­culos generales y el modelo cita los Arts. 12 y 24. Las preguntas sobre el reglamento en sÃ­, y no sobre un tema concreto, son el punto dÃ©bil actual; una bÃºsqueda hÃ­brida (palabras clave + embeddings) es la mejora natural.

La evaluaciÃ³n tambiÃ©n encontrÃ³ un error real: el OCR del Decreto 944 escribe "Ãmbito de aplicaciÃ³n**,**" con coma en lugar de punto, lo que dejaba el artÃ­culo sin tÃ­tulo. Corregirlo eliminÃ³ un rechazo indebido. El detalle por pregunta queda en `data/eval_results.csv`.

## Ejecutarlo

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows; en Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # endpoint, clave y nombres de deployment de Azure OpenAI
python ingest.py            # descarga, divide por artÃ­culos, construye el Ã­ndice
uvicorn app:app             # http://localhost:8000  (documentaciÃ³n de la API en /docs)
python eval.py              # tabla de evaluaciÃ³n
python test_rag.py          # pruebas con un cliente simulado, sin Azure
```

Con Docker (el Ã­ndice ya construido se copia a la imagen; las credenciales se pasan al ejecutar, nunca se incluyen en la imagen):

```bash
docker build -t rag-seguridad-minera .
docker run --env-file .env -p 8000:8000 rag-seguridad-minera
```

### Ejemplo de la API

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Â¿QuÃ© se necesita para reiniciar labores en un frente abandonado?"}'
```

Formato de la respuesta (`score` es la similitud coseno, entre 0 y 1):

```
{"answered": true | false,
 "answer": "texto con citas como [Art. 4, Dec. 1886/2015]",
 "sources": [{"ref": "...", "score": 0.0-1.0, "snippet": "..."}],
 "cited": ["Art. 4, Dec. 1886/2015"]}
```

## Decisiones de diseÃ±o

- **Sin fuente no hay respuesta**: umbral de similitud antes de llamar al modelo, y respuesta explÃ­cita "no cubierto".
- **Citas verificables**: el modelo cita por nÃºmero; el cÃ³digo traduce el nÃºmero a la referencia legal y descarta nÃºmeros inexistentes.
- **Seguridad**: las claves viven en un `.env` local, ignorado por git y por Docker; la pÃ¡gina inserta la respuesta del modelo como texto, nunca como HTML; la API valida la longitud de la pregunta.
- **Pruebas sin costo**: `test_rag.py` usa un cliente simulado, asÃ­ que la integraciÃ³n continua corre sin credenciales.

## Limitaciones

- Solo cubre los Decretos 1886 de 2015 y 944 de 2022, en el texto disponible pÃºblicamente.
- El texto del Decreto 944 proviene del OCR de un escaneo y conserva algunos errores de reconocimiento.
- No se ejecuta un OCR propio: se usa la capa OCR que ya trae el escaneo y se mide su calidad.
