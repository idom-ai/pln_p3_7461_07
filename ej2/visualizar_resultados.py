"""
visualizar_resultados.py - Gráficas del rendimiento de los modelos de los ejercicios 1 y 2.

Lee resultados/resultados_e1.json, resultados_e2.json y resultados_p2.json (los que existan;
resultados/ está en la raíz de la práctica; la P2 es un modelo más, en gris) y guarda en
resultados/, para cada corpus:
  f1_macro_<corpus>.png            F1 macro en test de cada modelo (media y desviación de los
                                   3 folds)
  f1_por_clase_<corpus>.png        F1 en test de cada clase y modelo
  accuracy_por_clase_<corpus>.png  accuracy de cada clase (recall: % de reviews de la clase que
                                   se aciertan) y modelo
  curvas_loss_<corpus>.png         pérdida de entrenamiento y de validación por época (fold 1)
  matrices_confusion_<corpus>.png  matriz de confusión de cada modelo (suma de los 3 folds, en %
                                   de cada clase real)
y, para todos los corpus, tabla_resultados.csv: accuracy, F1 macro, F1 y accuracy de cada clase
y tiempo de entrenamiento de cada modelo (media ± desviación de los 3 folds), para el informe, y
tabla_resultados.tex: la misma información resumida en una tabla de LaTeX (booktabs) lista para
\\input{} en la memoria, y tabla_configuraciones.tex: F1 en validación de cada configuración
probada y cuántas veces se eligió.
"""
import ast
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')   # dibuja en fichero, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import confusion_matrix, f1_score, recall_score

CLASES = ['negativas', 'neutras', 'positivas']
CARPETA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'resultados')

# Un color fijo por modelo (paleta categórica validada) y gris para la P2 (TF-IDF)
GRIS = '#a3a29c'
COLORES = {'MLP + GloVe': '#2a78d6', 'RNN + GloVe': '#eb6834', 'MLP + Word2Vec': '#1baf7a',
           'RNN + Word2Vec': '#eda100', 'BERT-tiny': '#e87ba4', 'BERT-tiny-SST2': '#008300',
           'TF-IDF (P2)': GRIS}
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#b5b4ad', 'axes.labelcolor': '#52514e',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e', 'font.size': 10})

# Resultados de los dos ejercicios y de la referencia de la P2
resultados = []
for fichero in ['resultados_e1.json', 'resultados_e2.json', 'resultados_p2.json']:
    ruta = os.path.join(CARPETA, fichero)
    if os.path.exists(ruta):
        with open(ruta) as f:
            resultados += json.load(f)


def modelos_de(corpus):
    """
    Modelos evaluados en el corpus, en el orden de COLORES.
    Parámetros:
        corpus (str): nombre del corpus ('Gift_Cards' o 'All_Beauty').
    """
    presentes = {r['modelo'] for r in resultados if r['corpus'] == corpus}
    return [m for m in COLORES if m in presentes]


def de(corpus, modelo):
    """
    Resultados (uno por fold) de un modelo en un corpus.

    Parámetros:
        corpus (str): nombre del corpus.
        modelo (str): nombre del modelo.
    """
    return [r for r in resultados if r['corpus'] == corpus and r['modelo'] == modelo]


def guardar(fig, nombre):
    """
    Guarda una figura en resultados/ y la cierra.

    Parámetros:
        fig (matplotlib Figure): la figura.
        nombre (str): nombre del fichero, p. ej. 'f1_macro_Gift_Cards.png'.
    """
    fig.savefig(os.path.join(CARPETA, nombre), dpi=150)
    plt.close(fig)
    print(f'Guardada resultados/{nombre}')


def grafica_f1_macro(corpus):
    """
    Barras horizontales: F1 macro de cada modelo (media ± desviación de los folds).
    Parámetros:
        corpus (str): nombre del corpus ('Gift_Cards' o 'All_Beauty').
    """
    modelos = modelos_de(corpus)
    medias = [np.mean([f1_score(r['y_test'], r['y_pred'], average='macro') for r in de(corpus, m)])
              for m in modelos]
    desviaciones = [np.std([f1_score(r['y_test'], r['y_pred'], average='macro') for r in de(corpus, m)])
                    for m in modelos]
    etiquetas, valores, colores = modelos, medias, [COLORES[m] for m in modelos]

    fig, ax = plt.subplots(figsize=(7, 0.55 * len(etiquetas) + 1), layout='constrained')
    y = np.arange(len(etiquetas))[::-1]
    ax.barh(y, valores, color=colores, height=0.6, xerr=desviaciones,
            error_kw={'ecolor': '#52514e', 'capsize': 3, 'lw': 1})
    for yi, v, d in zip(y, valores, desviaciones):
        ax.text(v + d + 0.015, yi, f'{v:.3f}', va='center', color='#0b0b0b')   # tras la barra de error
    ax.set_yticks(y, etiquetas)
    ax.set_xlim(0, 1)
    ax.set_xlabel('F1 macro en test (media de 3 folds)')
    ax.set_title(f'F1 macro por modelo - {corpus}', loc='left')
    ax.grid(axis='x', color='#e1e0d9', lw=0.8)
    ax.set_axisbelow(True)
    guardar(fig, f'f1_macro_{corpus}.png')


def grafica_por_clase(corpus, metrica):
    """
    Barras agrupadas por clase: F1 o accuracy (recall) de cada clase para cada modelo.

    Parámetros:
        corpus (str): nombre del corpus.
        metrica (str): 'f1' o 'accuracy'.
    """
    modelos = modelos_de(corpus)
    valores = {}
    for m in modelos:
        por_fold = []
        for r in de(corpus, m):
            if metrica == 'f1':
                por_fold.append(f1_score(r['y_test'], r['y_pred'], labels=CLASES, average=None))
            else:
                por_fold.append(recall_score(r['y_test'], r['y_pred'], labels=CLASES, average=None))
        valores[m] = np.mean(por_fold, axis=0)
    colores = [COLORES[m] for m in modelos]

    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    ancho = 0.8 / len(valores)
    x = np.arange(len(CLASES))
    for i, (m, v) in enumerate(valores.items()):
        posiciones = x - 0.4 + ancho * (i + 0.5)
        ax.bar(posiciones, v, width=ancho * 0.9, color=colores[i], label=m)
        for p, vi in zip(posiciones, v):
            ax.text(p, vi + 0.01, f'{vi:.2f}', ha='center', fontsize=7, color='#52514e')
    ax.set_xticks(x, CLASES)
    ax.set_ylim(0, 1.05)
    nombre = 'F1' if metrica == 'f1' else 'Accuracy (recall)'
    ax.set_ylabel(f'{nombre} en test (media de 3 folds)')
    ax.set_title(f'{nombre} por clase - {corpus}', loc='left')
    ax.grid(axis='y', color='#e1e0d9', lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc='upper left')
    guardar(fig, f'{metrica}_por_clase_{corpus}.png')


def grafica_loss(corpus):
    """
    Un panel por red: pérdida de entrenamiento y de validación en cada época (fold 1).
    Parámetros:
        corpus (str): nombre del corpus ('Gift_Cards' o 'All_Beauty').
    """
    modelos = [m for m in modelos_de(corpus) if 'train_loss' in de(corpus, m)[0]]   # la P2 no tiene épocas
    fig, ejes = plt.subplots(1, len(modelos), figsize=(3.2 * len(modelos), 3.4), squeeze=False,
                             layout='constrained')
    for ax, m in zip(ejes[0], modelos):
        r = de(corpus, m)[0]
        epocas = np.arange(1, len(r['train_loss']) + 1)
        ax.plot(epocas, r['train_loss'], color='#2a78d6', lw=2, marker='o', ms=4, label='entrenamiento')
        ax.plot(epocas, r['valid_loss'], color='#eb6834', lw=2, marker='o', ms=4, label='validación')
        mejor = int(np.argmin(r['valid_loss']))     # la época que se queda el early stopping
        ax.axvline(epocas[mejor], color=GRIS, ls='--', lw=1)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel('época')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # épocas enteras
        ax.ticklabel_format(axis='y', useOffset=False)
        ax.grid(color='#e1e0d9', lw=0.8)
    ejes[0][0].set_ylabel('pérdida (entropía cruzada)')
    ejes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(f'Curvas de pérdida (fold 1; línea discontinua = mejor época) - {corpus}',
                 x=0.01, ha='left')
    guardar(fig, f'curvas_loss_{corpus}.png')


def grafica_confusion(corpus):
    """
    Una matriz de confusión por modelo, sumando los folds y en % de cada clase real.
    Parámetros:
        corpus (str): nombre del corpus ('Gift_Cards' o 'All_Beauty').
    """
    modelos = modelos_de(corpus)
    fig, ejes = plt.subplots(1, len(modelos), figsize=(3.2 * len(modelos), 3.8), squeeze=False,
                             layout='constrained')
    for ax, m in zip(ejes[0], modelos):
        cm = sum(confusion_matrix(r['y_test'], r['y_pred'], labels=CLASES) for r in de(corpus, m))
        cm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{cm[i, j]:.0%}', ha='center', va='center',
                        color='white' if cm[i, j] > 0.5 else '#0b0b0b')
        ax.set_xticks(range(3), ['neg', 'neu', 'pos'])
        ax.set_yticks(range(3), ['neg', 'neu', 'pos'])
        ax.set_xlabel('predicha')
        ax.set_title(m, fontsize=10)
        ax.spines[:].set_visible(False)
    ejes[0][0].set_ylabel('real')
    fig.suptitle(f'Matrices de confusión (% de cada clase real, 3 folds) - {corpus}', x=0.01, ha='left')
    guardar(fig, f'matrices_confusion_{corpus}.png')


def tabla(corpus_todos):
    """
    CSV con todas las métricas de cada corpus y modelo (media ± desviación de los folds).
    Parámetros:
        corpus_todos (lista de str): corpus que se incluyen.
    """
    def media(valores):
        """Texto 'media ± desviación' de una lista de valores (valores: lista de float)."""
        return f'{np.mean(valores):.3f} ± {np.std(valores):.3f}'

    with open(os.path.join(CARPETA, 'tabla_resultados.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['corpus', 'modelo', 'accuracy', 'f1_macro']
                   + [f'f1_{c}' for c in CLASES] + [f'accuracy_{c}' for c in CLASES]
                   + ['segundos_entrenamiento'])
        for corpus in corpus_todos:
            for m in modelos_de(corpus):
                rs = de(corpus, m)
                f1_clase = [f1_score(r['y_test'], r['y_pred'], labels=CLASES, average=None) for r in rs]
                acc_clase = [recall_score(r['y_test'], r['y_pred'], labels=CLASES, average=None) for r in rs]
                w.writerow([corpus, m,
                            media([np.mean(np.array(r['y_test']) == np.array(r['y_pred'])) for r in rs]),
                            media([f1_score(r['y_test'], r['y_pred'], average='macro') for r in rs])]
                           + [media([v[i] for v in f1_clase]) for i in range(3)]
                           + [media([v[i] for v in acc_clase]) for i in range(3)]
                           + [f'{np.mean([r.get("segundos", np.nan) for r in rs]):.0f}'])
    print('Guardada resultados/tabla_resultados.csv')


def tabla_latex(corpus_todos):
    """
    Tabla de LaTeX (booktabs): F1 macro, F1 por clase y accuracy de cada modelo y corpus. En cada
    corpus, el mejor valor de cada columna va en negrita.
    Parámetros:
        corpus_todos (lista de str): corpus que se incluyen.
    """
    def texto(numero):
        """numero (float) con 3 decimales y coma decimal, como en la memoria."""
        return f'{numero:.3f}'.replace('.', ',')

    # \resizebox (paquete graphicx) ajusta la tabla al ancho del texto
    lineas = [r'\begin{table}[H]', r'\centering', r'\resizebox{\textwidth}{!}{%',
              r'\begin{tabular}{llccccc}', r'\toprule',
              r'Corpus & Modelo & F1 macro & F1 neg. & F1 neu. & F1 pos. & Accuracy \\', r'\midrule']
    for corpus in corpus_todos:
        # 1. Media y desviación de las 5 métricas de cada modelo
        filas = {}
        for m in modelos_de(corpus):
            por_fold = []
            for r in de(corpus, m):
                f1_clase = f1_score(r['y_test'], r['y_pred'], labels=CLASES, average=None)
                por_fold.append([f1_score(r['y_test'], r['y_pred'], average='macro'), *f1_clase,
                                 np.mean(np.array(r['y_test']) == np.array(r['y_pred']))])
            filas[m] = (np.mean(por_fold, axis=0), np.std(por_fold, axis=0))

        # 2. El mejor valor de cada columna (redondeado, como se escribe en la tabla)
        mejores = [round(max(media[k] for media, _ in filas.values()), 3) for k in range(5)]

        # 3. Filas de la tabla, con el mejor de cada columna en negrita
        for i, (m, (media, desviacion)) in enumerate(filas.items()):
            celdas = [corpus.replace('_', r'\_') if i == 0 else '', m]
            for k in range(5):
                valor = f'{texto(media[k])} $\\pm$ {texto(desviacion[k])}'
                celdas.append(r'\textbf{' + valor + '}' if round(media[k], 3) == mejores[k] else valor)
            lineas.append(' & '.join(celdas) + r' \\')
        lineas.append(r'\midrule' if corpus != corpus_todos[-1] else r'\bottomrule')
    lineas += [r'\end{tabular}}',
               r'\caption{Resultados en test (media $\pm$ desviación de los 3 \textit{folds}, 50.000 reviews por corpus). '
               r'TF-IDF (P2): el mejor modelo de la práctica 2, repetido con los mismos datos. '
               r'En negrita, el mejor valor de cada columna en cada corpus.}',
               r'\label{tab-resultados}', r'\end{table}']
    with open(os.path.join(CARPETA, 'tabla_resultados.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n')
    print('Guardada resultados/tabla_resultados.tex')


def nombre_configuracion(texto):
    """
    Texto legible de una configuración: "{'entrenable': True, 'resumen': 'media'}" -> 'entrenables, media'.

    Parámetros:
        texto (str): la configuración tal como se guarda en el JSON.
    """
    parametros = ast.literal_eval(texto)
    partes = []
    if 'lr' in parametros:
        partes.append('lr = ' + f"{parametros['lr']:.0e}".replace('e-0', 'e-'))   # 0.0001 -> 1e-4
    if 'bidireccional' in parametros:
        partes.append('bidireccional' if parametros['bidireccional'] else 'unidireccional')
    elif 'entrenable' in parametros:   # en la RNN siempre son entrenables: no se indica
        partes.append('entrenables' if parametros['entrenable'] else 'congelados')
    if 'resumen' in parametros:
        partes.append({'media': 'media', 'maximo': 'máximo', 'media_maximo': 'media y máximo',
                       'ultimo': 'último estado', 'atencion': 'atención'}[parametros['resumen']])
    return ', '.join(partes)


def tabla_configuraciones(corpus_todos):
    """
    Tabla de LaTeX con cada configuración probada: F1 macro en validación (media ± desviación de
    los 3 folds) y en cuántos folds fue la elegida. En negrita, la mejor de cada modelo y corpus.
    Parámetros:
        corpus_todos (lista de str): corpus que se incluyen.
    """
    def texto(numero):
        """numero (float) con 3 decimales y coma decimal, como en la memoria."""
        return f'{numero:.3f}'.replace('.', ',')

    lineas = [r'\begin{table}[H]', r'\centering', r'\small', r'\begin{tabular}{lllcc}', r'\toprule',
              r'Corpus & Modelo & Configuración & F1 macro en validación & Elegida \\', r'\midrule']
    for corpus in corpus_todos:
        modelos = [m for m in modelos_de(corpus) if 'f1_validacion' in de(corpus, m)[0]]
        for i, m in enumerate(modelos):
            rs = de(corpus, m)
            configuraciones = list(rs[0]['f1_validacion'])
            medias = {c: np.mean([r['f1_validacion'][c] for r in rs]) for c in configuraciones}
            for j, c in enumerate(configuraciones):
                valor = f"{texto(medias[c])} $\\pm$ {texto(np.std([r['f1_validacion'][c] for r in rs]))}"
                if medias[c] == max(medias.values()):
                    valor = r'\textbf{' + valor + '}'
                elegida = sum(r['parametros'] == c for r in rs)
                lineas.append(' & '.join([corpus.replace('_', r'\_') if i == 0 and j == 0 else '',
                                          m if j == 0 else '', nombre_configuracion(c), valor,
                                          f'{elegida}/{len(rs)}']) + r' \\')
            if i < len(modelos) - 1:
                lineas.append(r'\cmidrule(l){2-5}')
        lineas.append(r'\midrule' if corpus != corpus_todos[-1] else r'\bottomrule')
    lineas += [r'\end{tabular}',
               r'\caption{Configuraciones probadas: F1 macro en validación (media $\pm$ desviación de los 3 '
               r'\textit{folds}) y en cuántos \textit{folds} se eligió. En negrita, la mejor media de cada modelo.}',
               r'\label{tab-configuraciones}', r'\end{table}']
    with open(os.path.join(CARPETA, 'tabla_configuraciones.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lineas) + '\n')
    print('Guardada resultados/tabla_configuraciones.tex')


tabla(sorted({r['corpus'] for r in resultados}))
tabla_latex(sorted({r['corpus'] for r in resultados}))
tabla_configuraciones(sorted({r['corpus'] for r in resultados}))
for corpus in sorted({r['corpus'] for r in resultados}):
    grafica_f1_macro(corpus)
    grafica_por_clase(corpus, 'f1')
    grafica_por_clase(corpus, 'accuracy')
    grafica_loss(corpus)
    grafica_confusion(corpus)
