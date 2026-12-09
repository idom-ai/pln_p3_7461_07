#!/bin/bash
# ejecutar_todo.sh - Lanza los ejercicios 1 y 2, la referencia de la P2, la curva de aprendizaje,
# las gráficas y el análisis de errores, uno detrás de otro. El ejercicio 3 no se lanza (ya está
# hecho y necesita Ollama); para repetirlo, añade ej3/pln_p3_7461_07_e3.py a la lista.
# Si un script falla, sigue con el siguiente. Todo lo que sale por pantalla se guarda
# también en resultados/ejecucion.log.
#
# Uso (desde la carpeta de la práctica):
#   caffeinate -i ./ejecutar_todo.sh        (caffeinate evita que el Mac se duerma)

cd "$(dirname "$0")"
mkdir -p resultados

for script in ej1/pln_p3_7461_07_e1.py ej2/referencia_p2.py ej2/pln_p3_7461_07_e2.py \
              ej2/curva_aprendizaje.py ej2/visualizar_resultados.py ej2/analisis_errores.py; do
    echo "===== $script (empieza a las $(date +%H:%M)) =====" | tee -a resultados/ejecucion.log
    # -u: sin búfer, para que el log se escriba en el momento
    uv run python -u "$script" 2>&1 | tee -a resultados/ejecucion.log
done
echo "===== Terminado a las $(date +%H:%M) =====" | tee -a resultados/ejecucion.log
