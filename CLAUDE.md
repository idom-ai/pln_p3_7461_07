# CLAUDE.md - Práctica 3 de PLN (pln_p3_7461_07)

Contexto para el agente que ayude a ejecutar y monitorizar la práctica en **Windows**.
Responde siempre en **español**, de forma breve y concreta (comandos exactos, qué se verá en pantalla).

## Qué es esta práctica

Práctica 3 de Procesamiento del Lenguaje Natural (UAM, grupo 7461, equipo 07): clasificación de
polaridad (negativas / neutras / positivas) de reviews de Amazon con redes neuronales, y minería de
opinión con un LLM. Parte de la Práctica 2 (P2), que usó TF-IDF + modelos lineales.

- **Ejercicio 1:** MLP y RNN (LSTM) con embeddings estáticos preentrenados (GloVe 300d y Word2Vec 300d).
- **Ejercicio 2:** ajuste fino de dos BERT pequeños: `bert-tiny` genérico y `tiny-bert-sst2-distilled`
  (ya entrenado en sentimiento).
- **Ejercicio 3 (opción 3b):** extracción de aspectos de productos, con su polaridad y evidencias, en
  JSON, con `llama3.2` en Ollama. El prompt se construye automáticamente con la información de la P1/P2.

Corpus (los dos con positivas = 4-5 estrellas, neutras = 2-3, negativas = 1):
- `Gift_Cards`: `data/corpus_pos54_neu32.zip` (~148 000 reviews).
- `All_Beauty`: `data/corpus_All_Beauty_pos54_neu32.zip` (~150 000 reviews).

Se usa una muestra de 50 000 reviews de cada uno, con los mismos 3 folds estratificados que la P2
(semilla 42). En cada fold, el 10 % del train es validación.

## Estructura

```
classifiers.py               EmbeddingClassifier (MLP/RNN) y BertClassifier, envueltos con skorch
P2/                          reader (json_corpus_reader.py) y loader (corpus_loader.py) de la P2, sin cambios
ej1/arquitecturas/           mlp.py y rnn.py (redes en PyTorch)
ej1/embeddings.py            tokenización, Vectorizador e índice -> matriz de embeddings
ej1/pln_p3_7461_07_e1.py     ejercicio 1
ej2/pln_p3_7461_07_e2.py     ejercicio 2
ej2/referencia_p2.py         mejor modelo de la P2 (TF-IDF) con los mismos datos que las redes
ej2/curva_aprendizaje.py     curva de aprendizaje con el corpus entero (10.000 a ~100.000 reviews)
ej2/visualizar_resultados.py gráficas y tablas (lee los JSON de resultados/, no entrena nada)
ej2/analisis_errores.py      análisis de errores frente a la P2 (tabla_errores.tex)
ej3/pln_p3_7461_07_e3.py     ejercicio 3
ejecutar_todo.ps1            lanza todo en Windows (ejecutar_todo.sh es la versión de macOS)
memoria/memoria.tex          informe en LaTeX
corpus/                      corpus descomprimidos (se crean solos; no se suben a git)
resultados/                  todo lo que generan los scripts
```

Los scripts no tienen argumentos: la configuración son constantes al principio de cada fichero.

## Preparación (una vez)

Desde PowerShell, en la carpeta de la práctica:

```
uv sync
uv run dvc pull
uv run python -c "import torch; print(torch.cuda.is_available())"
```
- `dvc pull` descarga los zips de los corpus en `data/`. Si da `Token has been expired or revoked`,
  borra la carpeta `%LOCALAPPDATA%\pydrive2fs` y repite `uv run dvc pull`.
- La última línea debe imprimir `True` si hay gráfica NVIDIA (se entrenará con CUDA). Con `False`
  funciona igual, pero en CPU y mucho más lento.
- Para que Windows no se suspenda: `powercfg /change standby-timeout-ac 0` y el portátil enchufado.

## Ejecución

```
powershell -ExecutionPolicy Bypass -File .\ejecutar_todo.ps1
```

Ejecuta en orden: ej1 -> referencia de la P2 -> ej2 -> curva de aprendizaje -> gráficas -> análisis de
errores. El ej3 **no** se ejecuta (ya está hecho; no hace falta Ollama). Si un script falla, sigue con el
siguiente. La primera vez descarga GloVe (~400 MB), Word2Vec (~1,6 GB, en `%USERPROFILE%\gensim-data`)
y los dos BERT (~17 MB).

Duración aproximada con GPU: 3-4 h (ej1: ~1,5 h; referencia P2: ~5 min; ej2: ~45 min; curva: ~45 min,
tokeniza los dos corpus enteros; gráficas y análisis de errores: ~10 min). Sin GPU, mucho más.

## Monitorización

Todo lo que sale por pantalla se guarda en `resultados\ejecucion.log`.

```
Get-Content resultados\ejecucion.log -Tail 30            # últimas líneas
Get-Content resultados\ejecucion.log -Tail 5 -Wait       # en directo (Ctrl+C para salir)
Select-String -Path resultados\ejecucion.log -Pattern "=====|>> |ERROR|Traceback"   # resumen del progreso
```

Cómo leer el progreso:
- `===== ejX/... (empieza a las HH:MM) =====`: empieza un script.
- `F1 macro en validación: ...`: termina una configuración. Cada modelo prueba 4 en el ej1 y 3
  learning rates en el ej2, y se queda con la mejor en validación.
- `>> ...: F1 macro en test 0.xxx`: termina un modelo en un fold. Hay **24** en el ej1
  (2 embeddings x 2 corpus x 3 folds x 2 modelos), **6** en la referencia de la P2, **12** en el ej2
  (2 corpus x 3 folds x 2 modelos) y **32** en la curva (2 corpus x 4 tamaños x 4 modelos).
- Las tablas de skorch (`epoch  train_loss  valid_loss ...`) son las épocas; el early stopping para
  cuando la pérdida de validación deja de bajar (paciencia 3 en ej1, 2 en ej2).
- `ERROR con ...` en el ej2 significa que ese modelo no se pudo cargar; los demás siguen.
- `===== Terminado a las HH:MM =====`: ha acabado todo.

Los resultados se guardan **sobre la marcha** (no se pierden si algo falla después):
`resultados\resultados_e1.json` tras cada corpus del ej1, `resultados\resultados_e2.json` tras cada
modelo del ej2 y `resultados\curva_aprendizaje.json` tras cada punto de la curva.

Mientras se ejecuta: **no modificar el código, no abrir/guardar los .py en el editor y no borrar
`corpus/` ni `resultados/`**.

## Si algo falla

- Busca `Traceback` en el log y lee las últimas líneas antes de él.
- Para seguir tras un fallo o un apagón, lanza otra vez `ejecutar_todo.ps1`: se salta los scripts que ya
  terminaron bien (marcas en `resultados\hecho\`) y sigue desde el primero que falta. Para repetir todo
  desde cero, borra `resultados\hecho\`.
- Se puede relanzar un solo ejercicio: `uv run python -u ej2\pln_p3_7461_07_e2.py`.
  Ojo: **sobrescribe** su JSON de resultados. La curva de aprendizaje necesita los JSON del ej1 y el ej2
  (usa la configuración que más ganó), y el análisis de errores, los del ej1, ej2 y la referencia de la P2.
- Las gráficas y tablas se regeneran en segundos sin entrenar: `uv run python ej2\visualizar_resultados.py`.
- El ej3 (si se lanza aparte) falla si Ollama no está abierto o falta `llama3.2`.

## Salidas (en `resultados/`)

- `resultados_e1.json`, `resultados_e2.json`: por modelo y fold, pérdidas por época, predicciones en
  test, configuración elegida, F1 en validación de cada configuración y segundos de entrenamiento.
- `resultados_p2.json`: predicciones en test de la referencia de la P2 (TF-IDF).
- `curva_aprendizaje.json` y `curva_aprendizaje.png`.
- `tabla_resultados.csv`, `tabla_resultados.tex`, `tabla_configuraciones.tex` y `tabla_errores.tex`.
- Por corpus: `f1_macro_<corpus>.png`, `f1_por_clase_<corpus>.png`, `accuracy_por_clase_<corpus>.png`,
  `curvas_loss_<corpus>.png`, `matrices_confusion_<corpus>.png`.
- `e3/`: `prompt_<producto>.txt` y `aspectos_<producto>.json` de cada producto.
- `ejecucion.log`: la salida completa.

## Resumen para la memoria (al terminar)

Cuando acabe, prepara un resumen breve a partir de `tabla_resultados.csv`, los JSON y `e3/`:
1. F1 macro de cada modelo en cada corpus, frente a la referencia TF-IDF (P2).
2. GloVe frente a Word2Vec, MLP frente a RNN, y BERT-tiny frente a BERT-tiny-SST2.
3. Qué configuración ganó en validación (media/máximo, último estado/atención, learning rate de BERT).
4. Curva de aprendizaje: si las redes mejoran más que TF-IDF al aumentar las reviews.
5. Rendimiento por clase (las neutras son las difíciles).
6. Coste: tiempo de entrenamiento de cada modelo.

Estilo de la memoria: conciso, con viñetas y conclusiones apoyadas en datos. Sin comandos de
ejecución con opciones ni detalle excesivo.

## Convenciones del código

- Código lo más simple y entendible posible (es prioritario): sin argparse, configuración en
  constantes al principio del fichero, comentarios y docstrings en español.
- Los dos alumnos tienen que entender todo el código para el examen: explica cualquier cambio.
- No cambiar los nombres de los ficheros ni la estructura de carpetas sin preguntar.
