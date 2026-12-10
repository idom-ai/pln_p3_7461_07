"""
curva_aprendizaje.py - ¿Mejorarían las redes con más datos? Curva de aprendizaje con el corpus entero.

En los ejercicios 1 y 2 cada modelo entrena con unas 30000 reviews (50000 de muestra, 2/3 por fold
y el 10 % para validación). Aquí se usa el corpus entero (~150000 reviews):
  1. Se parte en 3 folds estratificados (semilla 42) y se usa solo el fold 1: el test son ~50000
     reviews, siempre las mismas, y el resto (~100000) es de donde se sacan las de entrenamiento.
  2. Para cada tamaño de TAMANOS se toma una muestra estratificada de ese número de reviews, se
     separa el 10 % para validación y se entrena cada modelo de MODELOS.
  3. Se mide el F1 macro en el test.
Si las redes suben más que TF-IDF al crecer los datos, el que no superen a la P2 con 30000 reviews
se debe en parte a la falta de datos.

De cada red se usa la configuración que más veces ganó en validación en los ejercicios 1 y 2 (lee
resultados_e1.json y resultados_e2.json: hay que ejecutarlos antes).

Guarda resultados/curva_aprendizaje.json y resultados/curva_aprendizaje.png.
"""
import ast
import json
import os
import sys
import time
from collections import Counter

import gensim.downloader
import matplotlib
matplotlib.use('Agg')   # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'ej1'))

from arquitecturas.mlp import MLP
from arquitecturas.rnn import RNN
from classifiers import BertClassifier, EmbeddingClassifier
from embeddings import Vectorizador, matriz_embeddings, tokenizar
from P2.corpus_loader import CorpusLoader
from P2.json_corpus_reader import JsonCorpusReader

RESULTADOS = os.path.join(RAIZ, 'resultados')
CORPUS = {'Gift_Cards': os.path.join(RAIZ, 'corpus', 'corpus_pos54_neu32'),
          'All_Beauty': os.path.join(RAIZ, 'corpus', 'corpus_All_Beauty_pos54_neu32')}
# Reviews de entrenamiento + validación; None = todas las del fold (~100000).
# 30000 es aproximadamente lo que usan los ejercicios 1 y 2.
TAMANOS = [10000, 30000, 60000, None]
# Un modelo de cada tipo: TF-IDF de la P2, MLP y RNN con GloVe, y el BERT de sentimiento
MODELOS = ['TF-IDF (P2)', 'MLP + GloVe', 'RNN + GloVe', 'BERT-tiny-SST2']
CLASIFICADORES_P2 = {'Gift_Cards': SGDClassifier(random_state=42, class_weight='balanced'),
                     'All_Beauty': LogisticRegression(max_iter=1000, class_weight='balanced')}
NOMBRE_BERT = 'philschmid/tiny-bert-sst2-distilled'
COLORES = {'TF-IDF (P2)': '#a3a29c', 'MLP + GloVe': '#2a78d6', 'RNN + GloVe': '#eb6834',
           'BERT-tiny-SST2': '#008300'}


def configuracion_mas_elegida(corpus, modelo):
    """
    Parámetros:
        corpus (str): nombre del corpus.
        modelo (str): nombre del modelo, p. ej. 'MLP + GloVe'.

    Devuelve:
        dict: la configuración que más folds ganó en validación en el ejercicio 1 o 2.
    """
    elegidas = []
    for fichero in ['resultados_e1.json', 'resultados_e2.json']:
        with open(os.path.join(RESULTADOS, fichero)) as f:
            elegidas += [r['parametros'] for r in json.load(f)
                         if r['corpus'] == corpus and r['modelo'] == modelo]
    return ast.literal_eval(Counter(elegidas).most_common(1)[0][0])   # texto "{...}" -> diccionario


def entrenar(modelo, corpus, datos, train, val, test, glove):
    """
    Entrena un modelo y lo evalúa en test.

    Parámetros:
        modelo (str): 'TF-IDF (P2)', 'MLP + GloVe', 'RNN + GloVe' o 'BERT-tiny-SST2'.
        corpus (str): nombre del corpus.
        datos (tupla): (tokens, textos, etiquetas) de todas las reviews del corpus.
        train, val, test (np.ndarray): índices de las reviews de entrenamiento, validación y test.
        glove (gensim KeyedVectors): embeddings GloVe.

    Devuelve:
        float: F1 macro en test.
    """
    tokens, textos, etiquetas = datos
    if modelo == 'TF-IDF (P2)':
        tfidf = TfidfVectorizer(preprocessor=lambda x: x, tokenizer=lambda x: x, token_pattern=None,
                                ngram_range=(1, 2))
        X_train = tfidf.fit_transform([tokens[i] for i in train])
        clf = CLASIFICADORES_P2[corpus].fit(X_train, etiquetas[train])
        pred = clf.predict(tfidf.transform([tokens[i] for i in test]))
    elif modelo == 'BERT-tiny-SST2':
        clf = BertClassifier(nombre=NOMBRE_BERT, **configuracion_mas_elegida(corpus, modelo))
        clf.fit(textos[train], etiquetas[train], textos[val], etiquetas[val])
        pred = clf.predict(textos[test])
    else:   # MLP o RNN con GloVe
        red = MLP if modelo.startswith('MLP') else RNN
        vectorizador = Vectorizador().fit([tokens[i] for i in train])
        clf = EmbeddingClassifier(red, matriz_embeddings(vectorizador, glove),
                                  configuracion_mas_elegida(corpus, modelo))
        clf.fit(vectorizador.transform([tokens[i] for i in train]), etiquetas[train],
                vectorizador.transform([tokens[i] for i in val]), etiquetas[val])
        pred = clf.predict(vectorizador.transform([tokens[i] for i in test]))
    return f1_score(etiquetas[test], pred, average='macro')


print('Cargando GloVe...')
glove = gensim.downloader.load('glove-wiki-gigaword-300')
curva = []
for corpus, carpeta in CORPUS.items():
    # 1. Corpus entero y fold 1
    print(f'\nTokenizando {corpus} entero...')
    reader = JsonCorpusReader(carpeta)
    loader = CorpusLoader(reader, folds=3)   # sin n_total: todas las reviews
    etiquetas = np.array(loader.labels())
    datos = (tokenizar(reader, loader.fileids()),
             np.array(list(reader.texts(fileids=list(loader.fileids())))), etiquetas)
    disponibles, test = next(loader.splitter.split(loader.fileids(), etiquetas))
    print(f'{len(etiquetas)} reviews: {len(test)} de test y hasta {len(disponibles)} para entrenar')

    # 2. Cada tamaño de entrenamiento
    for tamano in TAMANOS:
        if tamano is None:
            muestra = disponibles
        else:
            muestra, _ = train_test_split(disponibles, train_size=tamano,
                                          stratify=etiquetas[disponibles], random_state=42)
        train, val = train_test_split(muestra, test_size=0.1, stratify=etiquetas[muestra], random_state=42)
        for modelo in MODELOS:
            print(f'\n{corpus} - {len(muestra)} reviews - {modelo}')
            inicio = time.time()
            f1 = entrenar(modelo, corpus, datos, train, val, test, glove)
            print(f'>> {corpus} - {len(muestra)} reviews - {modelo}: F1 macro en test {f1:.3f} '
                  f'({time.time() - inicio:.0f} s)')
            curva.append({'corpus': corpus, 'modelo': modelo, 'reviews': len(muestra), 'f1_macro': f1})
            with open(os.path.join(RESULTADOS, 'curva_aprendizaje.json'), 'w') as f:
                json.dump(curva, f)

# 3. Gráfica: F1 macro en test frente al número de reviews de entrenamiento, un panel por corpus
fig, ejes = plt.subplots(1, len(CORPUS), figsize=(11, 4), layout='constrained')
for ax, corpus in zip(np.atleast_1d(ejes), CORPUS):
    for modelo in MODELOS:
        puntos = [(c['reviews'], c['f1_macro']) for c in curva if c['corpus'] == corpus and c['modelo'] == modelo]
        ax.plot(*zip(*puntos), color=COLORES[modelo], lw=2, marker='o', ms=5, label=modelo)
    ax.set_xscale('log')
    tamanos = sorted({n for n, _ in puntos})
    ax.set_xticks(tamanos, [f'{n:,}'.replace(',', '.') for n in tamanos])   # 10000 -> 10.000
    ax.minorticks_off()
    ax.set_xlabel('reviews de entrenamiento y validación (escala logarítmica)')
    ax.set_title(corpus, loc='left')
    ax.grid(color='#e1e0d9', lw=0.8)
    ax.spines[['top', 'right']].set_visible(False)
np.atleast_1d(ejes)[0].set_ylabel('F1 macro en test')
np.atleast_1d(ejes)[0].legend(frameon=False, fontsize=8)
fig.suptitle('Curva de aprendizaje (fold 1 del corpus entero)', x=0.01, ha='left')
fig.savefig(os.path.join(RESULTADOS, 'curva_aprendizaje.png'), dpi=150)
print('\nGuardadas resultados/curva_aprendizaje.json y resultados/curva_aprendizaje.png')
