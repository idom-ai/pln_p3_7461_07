"""
pln_p3_7461_07_e2.py - EJERCICIO 2: ajuste fino de dos BERT pequeños en los dos corpus.

  - BERT-tiny: bert-tiny genérico (prajjwal1/bert-tiny), sin ningún entrenamiento de sentimiento.
  - BERT-tiny-SST2: el mismo tamaño, pero ya ajustado para sentimiento positivo/negativo con SST-2
    (philschmid/tiny-bert-sst2-distilled); se le cambia la capa de salida a 3 clases.
  Así se compara partir de un BERT genérico o de uno que ya sabe de sentimiento.

  - Mismas reviews, folds y validación que en el ejercicio 1 (50000 reviews, 3 folds, 10 % del
    train para validación, semilla 42).
  - BERT recibe el texto de cada review (ya limpio por el reader, sin quitar stopwords).
  - Muestra el F1 macro en test (media de los 3 folds) y guarda en resultados/resultados_e2.json
    las pérdidas de cada época y las predicciones en test (para visualizar_resultados.py).

Los corpus se descomprimen solos (de data/*.zip a corpus/) la primera vez que se ejecuta.
La primera vez se descargan los dos modelos de Hugging Face (~17 MB cada uno).
"""
import json
import os
import sys
import time
import zipfile

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# Carpeta raíz de la práctica (la de arriba): ahí están P2/, classifiers.py, data/, corpus/ y resultados/
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)   # para poder importar P2/ y classifiers.py

from classifiers import BertClassifier
from P2.corpus_loader import CorpusLoader
from P2.json_corpus_reader import JsonCorpusReader

# Los corpus están comprimidos en data/ (versionados con DVC). La primera vez se descomprimen en
# corpus/, fuera de data/, para que DVC no los vea como un cambio de los datos.
CARPETA_CORPUS = os.path.join(RAIZ, 'corpus')
ZIPS = {'Gift_Cards': 'corpus_pos54_neu32', 'All_Beauty': 'corpus_All_Beauty_pos54_neu32'}
for nombre in ZIPS.values():
    if not os.path.isdir(os.path.join(CARPETA_CORPUS, nombre)):
        print(f'Descomprimiendo data/{nombre}.zip en corpus/...')
        with zipfile.ZipFile(os.path.join(RAIZ, 'data', nombre + '.zip')) as z:
            z.extractall(CARPETA_CORPUS)
CORPUS = {corpus: os.path.join(CARPETA_CORPUS, nombre) for corpus, nombre in ZIPS.items()}
RESULTADOS = os.path.join(RAIZ, 'resultados')
N_REVIEWS = 50000
MODELOS = {'BERT-tiny': 'prajjwal1/bert-tiny',
           'BERT-tiny-SST2': 'philschmid/tiny-bert-sst2-distilled'}

os.makedirs(RESULTADOS, exist_ok=True)
resultados = []
for corpus, carpeta in CORPUS.items():
    reader = JsonCorpusReader(carpeta)
    loader = CorpusLoader(reader, folds=3, n_total=N_REVIEWS)
    etiquetas = np.array(loader.labels())
    textos = np.array(list(reader.texts(fileids=list(loader.fileids()))))
    folds = loader.splitter.split(loader.fileids(), etiquetas)

    for fold, (train, test) in enumerate(folds, start=1):
        train, val = train_test_split(train, test_size=0.1, stratify=etiquetas[train], random_state=42)
        for modelo, nombre_hf in MODELOS.items():
            print(f'\n{corpus} - fold {fold} - {modelo}')
            inicio = time.time()
            clf = BertClassifier(nombre=nombre_hf)
            try:
                clf.fit(textos[train], etiquetas[train], textos[val], etiquetas[val])
            except Exception as error:   # p. ej. no se puede descargar el modelo: se sigue con el siguiente
                print(f'ERROR con {modelo}: {error}')
                continue
            segundos = time.time() - inicio
            print(f'{segundos:.0f} s de entrenamiento')
            pred = clf.predict(textos[test])
            print(f'>> {modelo}: F1 macro en test {f1_score(etiquetas[test], pred, average="macro"):.3f}')
            resultados.append({
                'corpus': corpus,
                'modelo': modelo,
                'fold': fold,
                'segundos': segundos,
                'train_loss': list(clf.modelo_.history[:, 'train_loss']),
                'valid_loss': list(clf.modelo_.history[:, 'valid_loss']),
                'y_test': list(etiquetas[test]),
                'y_pred': list(pred),
            })
            # Se guarda después de cada entrenamiento: si algo falla más adelante, no se pierde lo hecho
            with open(os.path.join(RESULTADOS, 'resultados_e2.json'), 'w') as f:
                json.dump(resultados, f)

print('\n===== F1 MACRO EN TEST (media de los 3 folds) =====')
for corpus in CORPUS:
    for modelo in MODELOS:
        f1 = [f1_score(r['y_test'], r['y_pred'], average='macro')
              for r in resultados if r['corpus'] == corpus and r['modelo'] == modelo]
        if f1:
            print(f'  {corpus:12s} {modelo:16s} {np.mean(f1):.3f}')
print('\nResultados guardados en resultados/resultados_e2.json')
