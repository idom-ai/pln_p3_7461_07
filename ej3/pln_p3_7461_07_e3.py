"""
pln_p3_7461_07_e3.py - EJERCICIO 3 (opción 3b): opiniones sobre aspectos de un producto con un LLM.

  1. Agrupa las reviews de All_Beauty por producto (parent_asin) y elige los N_PRODUCTOS con más
     reviews que tengan opiniones de las tres clases.
  2. Para cada producto construye automáticamente un prompt estructurado con la información de
     la P1 y la P2: número de reviews, reparto por polaridad, puntuación media y unas reviews de
     cada clase (título, estrellas y texto ya limpio).
  3. Se lo envía a llama3.2 con Ollama y le pide un JSON con los aspectos del producto
     (características y contextos de uso), su polaridad y las evidencias (fragmentos de las reviews).
  4. Guarda el prompt y la respuesta en resultados/e3/ y hace un chequeo sencillo: cuántas de las
     evidencias aparecen de verdad en las reviews (si no aparecen, el modelo se las ha inventado).

Requisitos: Ollama abierto y el modelo descargado (ollama pull llama3.2).
"""
import json
import os
import random
import sys
import zipfile
from collections import Counter, defaultdict

import ollama

# Carpeta raíz de la práctica (la de arriba): ahí están P2/, data/, corpus/ y resultados/
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)   # para poder importar P2/

from P2.json_corpus_reader import JsonCorpusReader

MODELO = 'llama3.2'
N_PRODUCTOS = 3          # productos que se analizan
POR_CLASE = 5            # reviews de cada polaridad que entran en el prompt
MAX_CARACTERES = 600     # las reviews más largas se cortan
CLASES = ['positivas', 'neutras', 'negativas']
RESULTADOS = os.path.join(RAIZ, 'resultados', 'e3')

# Corpus: se descomprime en corpus/ la primera vez (igual que en los ejercicios 1 y 2)
NOMBRE = 'corpus_All_Beauty_pos54_neu32'
CORPUS = os.path.join(RAIZ, 'corpus', NOMBRE)
if not os.path.isdir(CORPUS):
    print(f'Descomprimiendo data/{NOMBRE}.zip en corpus/...')
    with zipfile.ZipFile(os.path.join(RAIZ, 'data', NOMBRE + '.zip')) as z:
        z.extractall(os.path.join(RAIZ, 'corpus'))

INSTRUCCIONES = """You are an opinion mining system. Below are customer reviews of one beauty product,
grouped by polarity. Identify the aspects customers talk about: product features (e.g. scent,
texture, packaging, price, size, effectiveness, durability) and usage contexts (e.g. type of user,
skin or hair type, situation of use).

Answer ONLY with a JSON object with this format:
{
  "aspects": [
    {
      "aspect": "short name of the aspect",
      "type": "feature" or "usage context",
      "polarity": "positive", "negative" or "mixed",
      "evidence": ["exact fragment copied from a review", "..."]
    }
  ],
  "summary": "one or two sentences with the overall opinion"
}
Copy the evidence fragments literally from the reviews. Do not invent aspects that are not in them."""

# Esquema JSON que Ollama obliga a cumplir (salida estructurada): las claves de arriba, solo los
# valores permitidos de "type" y "polarity", y como mucho 10 aspectos con 3 evidencias cada uno.
# Con format='json' a secas el modelo podía repetir aspectos sin fin y no acabar nunca.
ESQUEMA = {
    'type': 'object',
    'properties': {
        'aspects': {
            'type': 'array', 'maxItems': 10,
            'items': {
                'type': 'object',
                'properties': {
                    'aspect': {'type': 'string'},
                    'type': {'type': 'string', 'enum': ['feature', 'usage context']},
                    'polarity': {'type': 'string', 'enum': ['positive', 'negative', 'mixed']},
                    'evidence': {'type': 'array', 'maxItems': 3, 'items': {'type': 'string'}},
                },
                'required': ['aspect', 'type', 'polarity', 'evidence'],
            },
        },
        'summary': {'type': 'string'},
    },
    'required': ['aspects', 'summary'],
}
MAX_TOKENS = 2048        # tope de tokens de la respuesta, por si el modelo entra en bucle


def construir_prompt(asin, reviews):
    """
    Prompt estructurado: instrucciones, datos del producto y reviews de cada polaridad.

    Parámetros:
        asin (str): identificador del producto (parent_asin).
        reviews (lista de dict): reviews del producto (de JsonCorpusReader.docs()).

    Devuelve:
        str: el prompt.
    """
    reparto = Counter(r['category'] for r in reviews)
    media = sum(r['rating'] for r in reviews) / len(reviews)
    lineas = [INSTRUCCIONES, '',
              f'PRODUCT: {asin}',
              f'Number of reviews: {len(reviews)} (positive: {reparto["positivas"]}, '
              f'neutral: {reparto["neutras"]}, negative: {reparto["negativas"]})',
              f'Average rating: {media:.1f} / 5']

    rng = random.Random(42)
    for clase, titulo in zip(CLASES, ['POSITIVE', 'NEUTRAL', 'NEGATIVE']):
        de_la_clase = [r for r in reviews if r['category'] == clase]
        elegidas = rng.sample(de_la_clase, min(POR_CLASE, len(de_la_clase)))
        lineas += ['', f'=== {titulo} REVIEWS ===']
        for r in elegidas:
            lineas.append(f'- [{r["rating"]:.0f} stars] {r["title"]}: {r["text"][:MAX_CARACTERES]}')
    return '\n'.join(lineas)


# 1. Reviews de cada producto
print('Leyendo las reviews...')
productos = defaultdict(list)
for review in JsonCorpusReader(CORPUS).docs():
    productos[review['parent_asin']].append(review)

# Los productos con más reviews que tengan al menos 2 de cada clase
candidatos = sorted(productos, key=lambda asin: len(productos[asin]), reverse=True)
elegidos = [asin for asin in candidatos
            if all(Counter(r['category'] for r in productos[asin])[c] >= 2 for c in CLASES)]
elegidos = elegidos[:N_PRODUCTOS]

os.makedirs(RESULTADOS, exist_ok=True)
for asin in elegidos:
    # 2. Prompt
    prompt = construir_prompt(asin, productos[asin])
    with open(os.path.join(RESULTADOS, f'prompt_{asin}.txt'), 'w', encoding='utf-8') as f:
        f.write(prompt)

    # 3. Respuesta del LLM (format=ESQUEMA obliga a Ollama a devolver un JSON con ese formato)
    print(f'\n===== Producto {asin} ({len(productos[asin])} reviews): preguntando a {MODELO}...')
    respuesta = ollama.chat(model=MODELO, messages=[{'role': 'user', 'content': prompt}],
                            format=ESQUEMA, options={'temperature': 0, 'num_predict': MAX_TOKENS})
    try:
        resultado = json.loads(respuesta['message']['content'])
    except json.JSONDecodeError:
        # Si se llega al tope de tokens el JSON queda cortado: se guarda el texto y se sigue
        print(f'  AVISO: respuesta no válida (¿cortada por MAX_TOKENS?); se guarda en aspectos_{asin}.txt')
        with open(os.path.join(RESULTADOS, f'aspectos_{asin}.txt'), 'w', encoding='utf-8') as f:
            f.write(respuesta['message']['content'])
        continue
    with open(os.path.join(RESULTADOS, f'aspectos_{asin}.json'), 'w', encoding='utf-8') as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    # 4. Chequeo: ¿las evidencias aparecen de verdad en el prompt?
    aspectos = resultado.get('aspects', [])
    evidencias = [e for a in aspectos for e in a.get('evidence', [])]
    encontradas = [e for e in evidencias if e.lower().strip(' ."') in prompt.lower()]
    for a in aspectos:
        print(f'  {a.get("aspect")} ({a.get("type")}): {a.get("polarity")}')
    print(f'  Resumen: {resultado.get("summary")}')
    print(f'  Evidencias que aparecen literalmente en las reviews: {len(encontradas)} de {len(evidencias)}')

print(f'\nPrompts y respuestas guardados en resultados/e3/')
