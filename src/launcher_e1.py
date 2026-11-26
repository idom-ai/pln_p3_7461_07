"""
launcher_e1.py - EJERCICIO 1: lanza creación, ajuste y evaluación de los modelos MLP y RNN.

Protocolo de evaluación (lo que hay que contar en el informe):
    1. Split ESTRATIFICADO y FIJO (semilla) train / val / test, guardado en disco para que
       el ejercicio 2 (BERT) use exactamente las mismas reseñas.
    2. Vocabulario construido SOLO con train.
    3. Pequeño grid de hiperparámetros: cada configuración se entrena en train y se elige
       con early stopping + F1 macro en VALIDACIÓN.
    4. La mejor configuración de cada tipo (MLP, RNN) se evalúa UNA vez en TEST.
    5. Baseline de la P2 (TF-IDF + LogisticRegression) entrenado en el mismo train y
       evaluado en el mismo test, para que la comparación sea justa.

Uso (desde pln_p3_7461_07/):
    uv run python src/launcher_e1.py --corpus data/corpus_pos54_neu32 --n-reviews 20000
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from json_corpus_reader import JsonCorpusReader
from keras_classifier import (MLPClassifier, NeuralSentimentClassifier, RNNClassifier,
                              Vocabulario, cargar_embeddings, matriz_embeddings, tokenizar)

CLASES = ['negativas', 'neutras', 'positivas']


# -------------------------------------------------------------------------------------
# Datos
# -------------------------------------------------------------------------------------

def cargar_corpus(ruta):
    """
    Lee el corpus de la P2 con JsonCorpusReader (copiado de la P2 a src/).

    El texto de cada reseña es "título. texto": el título suele ser muy opinativo
    ("Great gift!", "Not $10 Gift Cards") y aporta señal extra a la clasificación.
    El reader ya limpia el texto (HTML como <br />, emojis, puntuación y letras repetidas);
    al título se le aplica la misma limpieza.

    Parámetros:
        ruta (str): carpeta raíz del corpus (la que contiene negativas/, neutras/ y positivas/).

    Devuelve:
        (list de str, list de str, list de str): textos, etiquetas ('negativas', 'neutras',
            'positivas') y fileids ('positivas/positivas_17.json'), alineados por posición.
    """
    reader = JsonCorpusReader(ruta)
    textos, etiquetas, fileids = [], [], []
    t0 = time.time()
    # Se lee fichero a fichero (y no reader.docs() de golpe) para que cada texto quede
    # emparejado con su fileid aunque un fichero tuviera más de una línea.
    for fileid in reader.fileids():
        for doc in reader.docs(fileids=fileid):
            titulo = reader._limpiar(doc.get('title') or '')
            texto = doc.get('text') or ''
            if titulo and titulo[-1] not in '.!?':
                titulo += '.'
            textos.append(f'{titulo} {texto}'.strip())
            etiquetas.append(doc['category'])
            fileids.append(fileid)

    print(f'Corpus {ruta}: {len(textos)} reseñas leídas en {time.time() - t0:.0f}s')
    for clase in CLASES:
        n = etiquetas.count(clase)
        print(f'  {clase:10s} {n:7d}  ({n / len(etiquetas):.1%})')
    return textos, etiquetas, fileids


def split_fijo(fileids, etiquetas, n_reviews, ruta_split, semilla=42, val=0.15, test=0.15):
    """
    Split estratificado train/val/test. Si ruta_split existe se carga; si no, se crea y guarda
    (json con las listas de fileids). Así el ejercicio 2 reutiliza el mismo split.

    n_reviews: submuestreo estratificado opcional (None = todo) para que entrene en tiempo razonable.
    """
    if os.path.exists(ruta_split):
        with open(ruta_split) as f:
            return json.load(f)

    # 1. Submuestreo estratificado (opcional): nos quedamos con n_reviews conservando la
    #    proporción de clases. Lo descartado no se usa para nada.
    if n_reviews is not None and n_reviews < len(fileids):
        fileids, _, etiquetas, _ = train_test_split(fileids, etiquetas, train_size=n_reviews, stratify=etiquetas, random_state=semilla)

    # 2. Test: el `test` (15%) del total.
    f_resto, f_test, y_resto, y_test = train_test_split(
        fileids, etiquetas, test_size=test, stratify=etiquetas, random_state=semilla)

    f_train, f_val, y_train, y_val = train_test_split(f_resto, y_resto, test_size=val / (1 - test), stratify=y_resto, random_state=semilla)

    split = {'train': list(f_train), 'val': list(f_val), 'test': list(f_test)}

    # Resumen por partición (para el informe: comprobar que la estratificación funciona)
    for nombre, ys in [('train', y_train), ('val', y_val), ('test', y_test)]:
        reparto = ', '.join(f'{c}={list(ys).count(c) / len(ys):.1%}' for c in CLASES)
        print(f'  {nombre:5s} {len(ys):7d} reseñas  ({reparto})')


    os.makedirs(os.path.dirname(ruta_split) or '.', exist_ok=True)
    with open(ruta_split, 'w') as f:
        json.dump(split, f, indent=1)
    return split


# -------------------------------------------------------------------------------------
# Evaluación
# -------------------------------------------------------------------------------------

def informe(nombre, y_true, y_pred):
    """Imprime y devuelve las métricas de test de un modelo."""
    print(f'\n===== {nombre} (TEST) =====')
    print(classification_report(y_true, y_pred, labels=CLASES, zero_division=0, digits=3))
    print(confusion_matrix(y_true, y_pred, labels=CLASES))
    return {
        'modelo': nombre,
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'report': classification_report(y_true, y_pred, labels=CLASES, zero_division=0, output_dict=True),
        'confusion': confusion_matrix(y_true, y_pred, labels=CLASES).tolist(),
    }


def baseline_p2(textos_train, y_train, textos_test, y_test):
    """
    TODO: el mejor modelo de la P2 (TfidfVectorizer ngram (1,2) + LogisticRegression
    class_weight='balanced', o el que os saliera óptimo) entrenado en ESTE train y evaluado
    en ESTE test. Podéis reutilizar SentimentClassifier de la P2 o hacer un Pipeline simple.
    """
    raise NotImplementedError


# -------------------------------------------------------------------------------------
# Grid de hiperparámetros (pequeño a propósito: el enunciado pide rigor, no exhaustividad)
# -------------------------------------------------------------------------------------

def grid_mlp(pesos):
    # TODO: ajustar. Cada elemento: (nombre_config, función sin argumentos que crea el modelo, kwargs del entrenador)
    configs = []
    for agregacion in ['mean', 'sum']:
        for congelar in [True, False]:
            for hidden in [(128,), (256, 64)]:
                nombre = f'MLP agg={agregacion} frozen={congelar} hidden={hidden}'
                crear = (lambda a=agregacion, c=congelar, h=hidden:
                         MLPClassifier(pesos, n_clases=len(CLASES), hidden=h, agregacion=a, congelar=c))
                configs.append((nombre, crear, {'lr': 1e-3}))
    return configs


def grid_rnn(pesos):
    # TODO: ajustar. Las RNN son más lentas: pocas configuraciones.
    configs = []
    for tipo in ['lstm', 'gru']:
        for bi in [True]:
            for n_capas in [1, 2]:
                nombre = f'RNN {tipo} bi={bi} capas={n_capas}'
                crear = (lambda t=tipo, b=bi, n=n_capas:
                         RNNClassifier(pesos, n_clases=len(CLASES), hidden=128, n_capas=n,
                                       tipo=t, bidireccional=b, congelar=False))
                configs.append((nombre, crear, {'lr': 1e-3}))
    return configs


def seleccionar(configs, X_tr, y_tr, X_va, y_va, epochs):
    """Entrena cada configuración y devuelve (mejor_clf, mejor_nombre, tabla_resultados_val)."""
    tabla, mejor = [], (None, None, -1.0)
    for nombre, crear, kwargs in configs:
        print(f'\n--- {nombre}')
        t0 = time.time()
        clf = NeuralSentimentClassifier(crear, CLASES, epochs=epochs, **kwargs)
        clf.fit(X_tr, y_tr, X_va, y_va)
        fila = {'config': nombre, 'val_f1_macro': clf.mejor_val_f1_,
                'epocas': len(clf.historial_), 'segundos': round(time.time() - t0, 1),
                'historial': clf.historial_}
        tabla.append(fila)
        # TODO: actualizar `mejor` si clf.mejor_val_f1_ es mayor
    return mejor[0], mejor[1], tabla


# -------------------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--corpus', default='data/corpus_pos54_neu32')
    p.add_argument('--n-reviews', type=int, default=20000, help='0 = todo el corpus')
    p.add_argument('--embeddings', default='glove-wiki-gigaword-100')
    p.add_argument('--max-len', type=int, default=200)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--salida', default='resultados/e1')
    args = p.parse_args()
    os.makedirs(args.salida, exist_ok=True)

    # 1. Datos y split
    textos, etiquetas, fileids = cargar_corpus(args.corpus)
    split = split_fijo(fileids, etiquetas, args.n_reviews or None,
                       ruta_split=os.path.join('resultados', f'split_{args.n_reviews or "todo"}.json'))

    # El split solo guarda fileids: con este diccionario fileid -> posición se recuperan
    # su texto y su etiqueta de las listas que devolvió cargar_corpus.
    pos = {f: i for i, f in enumerate(fileids)}

    def particion(nombre):
        """Devuelve (textos, etiquetas) de la partición 'train', 'val' o 'test'."""
        indices = [pos[f] for f in split[nombre]]
        return [textos[i] for i in indices], [etiquetas[i] for i in indices]

    t_tr, y_tr = particion('train')
    t_va, y_va = particion('val')
    t_te, y_te = particion('test')

    # 2. Tokenizar + vocabulario (solo train) + codificar
    # TODO: tok_tr = [tokenizar(t) for t in t_tr] (ídem val, test)
    #       vocab = Vocabulario(min_freq=2).fit(tok_tr)
    #       X_tr = [vocab.encode(t, args.max_len) for t in tok_tr] (ídem val, test)
    #       (Para el informe: longitud media / percentil 95 de las reseñas -> justifica max_len)
    def tokenizar(texto):
        
    X_tr = X_va = X_te = None
    vocab = None

    # 3. Embeddings preentrenados
    kv = cargar_embeddings(args.embeddings)
    pesos, cobertura = matriz_embeddings(vocab, kv)
    print(f'Vocabulario: {len(vocab)} palabras | cobertura {args.embeddings}: {cobertura:.1%}')

    resultados = {'args': vars(args), 'cobertura': cobertura, 'test': []}

    # 4. Selección de modelo en validación y evaluación en test
    for tipo, grid in [('MLP', grid_mlp), ('RNN', grid_rnn)]:
        clf, nombre, tabla = seleccionar(grid(pesos), X_tr, y_tr, X_va, y_va, args.epochs)
        resultados[f'grid_{tipo}'] = tabla
        resultados['test'].append(informe(f'{tipo}: {nombre}', y_te, clf.predict(X_te)))

    # 5. Baseline P2 en el mismo split
    resultados['test'].append(informe('P2: TF-IDF + LogReg', y_te, baseline_p2(t_tr, y_tr, t_te, y_te)))

    # 6. Guardar (para tablas/gráficas del informe: curvas de loss/F1 por época, matrices de confusión)
    with open(os.path.join(args.salida, 'resultados.json'), 'w') as f:
        json.dump(resultados, f, indent=2, default=float)
    # TODO (opcional): gráfica de val_f1 por época de cada config y matrices de confusión con matplotlib


if __name__ == '__main__':
    main()
