"""
analisis_errores.py - Análisis de errores de los modelos de los ejercicios 1 y 2, frente a la P2.

  1. F1 macro de cada modelo por grupos de reviews: según su longitud, si tienen una negación y si
     tienen un conector adversativo (but, however...). Lo guarda en resultados/tabla_errores.tex.
  2. Cuántas reviews fallan todos los modelos, y F1 macro de la votación de los modelos.

Lee resultados/resultados_e1.json, resultados_e2.json y resultados_p2.json (hay que ejecutar antes
e1, e2 y referencia_p2.py). Tokeniza los corpus para saber la longitud y las palabras de cada review.
"""
import json
import os
import sys
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'ej1'))

from embeddings import tokenizar
from P2.corpus_loader import CorpusLoader
from P2.json_corpus_reader import JsonCorpusReader

RESULTADOS = os.path.join(RAIZ, 'resultados')
CORPUS = {'Gift_Cards': os.path.join(RAIZ, 'corpus', 'corpus_pos54_neu32'),
          'All_Beauty': os.path.join(RAIZ, 'corpus', 'corpus_All_Beauty_pos54_neu32')}
NEGACIONES = {'not', "n't", 'never', 'no', 'nothing', 'nor'}
ADVERSATIVOS = {'but', 'however', 'though', 'although'}


def votacion(predicciones):
    """
    Parámetros:
        predicciones (lista de np.ndarray): predicciones de cada modelo, en el mismo orden de reviews.

    Devuelve:
        np.ndarray: para cada review, la clase que más modelos predicen.
    """
    return np.array([Counter(votos).most_common(1)[0][0] for votos in zip(*predicciones)])


resultados = []
for fichero in ['resultados_p2.json', 'resultados_e1.json', 'resultados_e2.json']:
    with open(os.path.join(RESULTADOS, fichero)) as f:
        resultados += json.load(f)

filas_tabla = []
for corpus, carpeta in CORPUS.items():
    print(f'\n===== {corpus} =====')
    # 1. Mismas reviews y folds que en los ejercicios 1 y 2
    reader = JsonCorpusReader(carpeta)
    loader = CorpusLoader(reader, folds=3, n_total=50000)
    etiquetas = np.array(loader.labels())
    folds = list(loader.splitter.split(loader.fileids(), etiquetas))
    textos = tokenizar(reader, loader.fileids())

    # Clases reales y tokens del test, fold tras fold (el mismo orden que las predicciones guardadas)
    y_test = np.concatenate([etiquetas[test] for _, test in folds])
    tokens = [textos[i] for _, test in folds for i in test]

    # Predicciones en test de cada modelo, fold tras fold (la P2 la primera)
    redes = sorted({r['modelo'] for r in resultados if r['corpus'] == corpus and r['modelo'] != 'TF-IDF (P2)'})
    predicciones = {}
    for modelo in ['TF-IDF (P2)'] + redes:
        por_fold = sorted([r for r in resultados if r['corpus'] == corpus and r['modelo'] == modelo],
                          key=lambda r: r['fold'])
        predicciones[modelo] = np.concatenate([r['y_pred'] for r in por_fold])
    for modelo, pred in predicciones.items():
        print(f'  F1 macro {modelo:16s} {f1_score(y_test, pred, average="macro"):.3f}')

    # 2. F1 macro por grupos de reviews
    longitud = np.array([len(t) for t in tokens])
    grupos = {'Todas': longitud >= 0,
              'Hasta 10 tokens': longitud <= 10,
              '11 a 30 tokens': (longitud > 10) & (longitud <= 30),
              '31 a 100 tokens': (longitud > 30) & (longitud <= 100),
              'Más de 100 tokens': longitud > 100,
              'Con negación': np.array([bool(NEGACIONES & set(t)) for t in tokens]),
              'Con adversativo': np.array([bool(ADVERSATIVOS & set(t)) for t in tokens])}
    for i, (grupo, filtro) in enumerate(grupos.items()):
        f1 = [f1_score(y_test[filtro], pred[filtro], average='macro') for pred in predicciones.values()]
        filas_tabla.append((corpus if i == 0 else '', grupo, filtro.mean(), f1))

    # 3. Reviews que fallan todos los modelos, y votación
    fallan_todos = np.all([pred != y_test for pred in predicciones.values()], axis=0)
    print(f'  Fallan todos los modelos: {fallan_todos.mean():.1%} de las reviews')
    for clase in ['negativas', 'neutras', 'positivas']:
        print(f'    {clase}: {fallan_todos[y_test == clase].mean():.1%}')
    neuronales = [pred for modelo, pred in predicciones.items() if modelo != 'TF-IDF (P2)']
    print(f'  Votación de los 6 modelos neuronales: F1 macro {f1_score(y_test, votacion(neuronales), average="macro"):.3f}')
    print(f'  Votación de los 7 modelos (con la P2): '
          f'{f1_score(y_test, votacion(list(predicciones.values())), average="macro"):.3f}')

# Tabla de LaTeX: una columna por modelo; en negrita, el mejor de cada fila
modelos = list(predicciones)
lineas = [r'\begin{table}[H]', r'\centering', r'\resizebox{\textwidth}{!}{%',
          r'\begin{tabular}{llr' + 'c' * len(modelos) + '}', r'\toprule',
          r'Corpus & Reviews & \% & ' + ' & '.join(modelos) + r' \\', r'\midrule']
for corpus, grupo, porcentaje, f1 in filas_tabla:
    if corpus and corpus != 'Gift_Cards':
        lineas.append(r'\midrule')
    celdas = [corpus.replace('_', r'\_'), grupo, f'{100 * porcentaje:.0f}']
    for valor in f1:
        texto = f'{valor:.3f}'.replace('.', ',')
        celdas.append(r'\textbf{' + texto + '}' if round(valor, 3) == round(max(f1), 3) else texto)
    lineas.append(' & '.join(celdas) + r' \\')
lineas += [r'\bottomrule', r'\end{tabular}}',
           r'\caption{F1 macro en test por grupos de reviews (3 \textit{folds} juntos). \%: porcentaje de las reviews del '
           r'corpus en el grupo. Negación: \textit{not}, \textit{n\textquotesingle t}, \textit{never}, \textit{no}, '
           r'\textit{nothing} o \textit{nor}; adversativo: \textit{but}, \textit{however}, \textit{though} o '
           r'\textit{although}. En negrita, el mejor de cada fila.}',
           r'\label{tab-errores}', r'\end{table}']
with open(os.path.join(RESULTADOS, 'tabla_errores.tex'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lineas) + '\n')
print('\nGuardada resultados/tabla_errores.tex')
