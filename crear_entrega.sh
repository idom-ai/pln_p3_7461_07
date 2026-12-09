#!/bin/bash
# crear_entrega.sh - Construye pln_p3_7461_07.zip con lo que pide el enunciado:
#   src/            el código de los tres ejercicios
#   resultados_e3/  los prompts y las respuestas del ejercicio 3
#   el informe      memoria/memoria.pdf, como pln_p3_7461_07_memoria.pdf
# No se entregan los corpus (data/, con DVC), ni los JSON y gráficas de los ejercicios 1 y 2
# (están en el informe y se regeneran con los scripts).
#
# Uso (desde la carpeta de la práctica, con la memoria ya compilada):
#   ./crear_entrega.sh

cd "$(dirname "$0")"
ENTREGA=entrega/pln_p3_7461_07
rm -rf entrega pln_p3_7461_07.zip
mkdir -p "$ENTREGA/src" "$ENTREGA/resultados_e3"

cp -r classifiers.py P2 ej1 ej2 ej3 ejecutar_todo.sh ejecutar_todo.ps1 \
      requirements.txt pyproject.toml uv.lock "$ENTREGA/src/"
cp resultados/e3/prompt_*.txt resultados/e3/aspectos_*.json "$ENTREGA/resultados_e3/"
cp memoria/memoria.pdf "$ENTREGA/pln_p3_7461_07_memoria.pdf"

# Fuera los ficheros que genera Python o macOS
find "$ENTREGA" -name __pycache__ -type d -prune -exec rm -rf {} +
find "$ENTREGA" -name .DS_Store -delete

cd entrega && zip -rq ../pln_p3_7461_07.zip pln_p3_7461_07
cd .. && echo "Creado pln_p3_7461_07.zip:" && unzip -l pln_p3_7461_07.zip
