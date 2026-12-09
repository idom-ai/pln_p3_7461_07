"""
referencia_p2.py - Referencia de la P2 en las mismas condiciones que los ejercicios 1 y 2.

Repite el mejor modelo de la P2 (TF-IDF con unigramas y bigramas y pesos 'balanced';
SGDClassifier en Gift_Cards y LogisticRegression en All_Beauty) con:
  - las mismas 50000 reviews y los mismos 3 folds (semilla 42),
  - el mismo 90 % del train para entrenar (el 10 % de validación no se usa: no hay nada que elegir),
  - los mismos tokens que el ejercicio 1 (en minúsculas, sin lematizar).
Así la comparación con las redes es exacta, y de la P2 se tienen también las predicciones de cada
review (para el F1 por clase con media y desviación, y para analisis_errores.py).

Guarda resultados/resultados_p2.json con el mismo formato que resultados_e1.json.
"""
import json
import os
import sys
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'ej1'))

from embeddings import tokenizar
from P2.corpus_loader import CorpusLoader
from P2.json_corpus_reader import JsonCorpusReader

RESULTADOS = os.path.join(RAIZ, 'resultados')
CORPUS = {'Gift_Cards': os.path.join(RAIZ, 'corpus', 'corpus_pos54_neu32'),
          'All_Beauty': os.path.join(RAIZ, 'corpus', 'corpus_All_Beauty_pos54_neu32')}
# Mejor clasificador de la P2 en cada corpus
CLASIFICADORES = {'Gift_Cards': SGDClassifier(random_state=42, class_weight='balanced'),
                  'All_Beauty': LogisticRegression(max_iter=1000, class_weight='balanced')}
N_REVIEWS = 50000

resultados = []
for corpus, carpeta in CORPUS.items():
    reader = JsonCorpusReader(carpeta)
    loader = CorpusLoader(reader, folds=3, n_total=N_REVIEWS)
    etiquetas = np.array(loader.labels())
    textos = tokenizar(reader, loader.fileids())
    folds = loader.splitter.split(loader.fileids(), etiquetas)

    for fold, (train, test) in enumerate(folds, start=1):
        # La misma partición que en los ejercicios 1 y 2; se entrena solo con el 90 %
        train, _ = train_test_split(train, test_size=0.1, stratify=etiquetas[train], random_state=42)
        inicio = time.time()
        # Los textos ya están tokenizados: TfidfVectorizer los usa tal cual
        tfidf = TfidfVectorizer(preprocessor=lambda x: x, tokenizer=lambda x: x, token_pattern=None,
                                ngram_range=(1, 2))
        X_train = tfidf.fit_transform([textos[i] for i in train])
        X_test = tfidf.transform([textos[i] for i in test])
        clasificador = CLASIFICADORES[corpus].fit(X_train, etiquetas[train])
        pred = clasificador.predict(X_test)
        print(f'>> {corpus} - fold {fold} - TF-IDF (P2): F1 macro en test '
              f'{f1_score(etiquetas[test], pred, average="macro"):.3f}')
        resultados.append({
            'corpus': corpus,
            'modelo': 'TF-IDF (P2)',
            'fold': fold,
            'segundos': time.time() - inicio,
            'y_test': list(etiquetas[test]),
            'y_pred': list(pred),
        })

os.makedirs(RESULTADOS, exist_ok=True)
with open(os.path.join(RESULTADOS, 'resultados_p2.json'), 'w') as f:
    json.dump(resultados, f)
print('\nResultados guardados en resultados/resultados_p2.json')
