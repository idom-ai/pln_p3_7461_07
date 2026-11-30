#!/bin/bash
# ejecutar_todo.sh - Lanza los tres ejercicios y las gráficas, uno detrás de otro.
# Si un script falla, sigue con el siguiente. Todo lo que sale por pantalla se guarda
# también en resultados/ejecucion.log.
#
# Uso (desde la carpeta de la práctica, con Ollama abierto):
#   caffeinate -i ./ejecutar_todo.sh        (caffeinate evita que el Mac se duerma)

cd "$(dirname "$0")"
mkdir -p resultados

for script in ej1/pln_p3_7461_07_e1.py ej2/pln_p3_7461_07_e2.py ej2/visualizar_resultados.py ej3/pln_p3_7461_07_e3.py; do
    echo "===== $script (empieza a las $(date +%H:%M)) =====" | tee -a resultados/ejecucion.log
    # -u: sin búfer, para que el log se escriba en el momento
    uv run python -u "$script" 2>&1 | tee -a resultados/ejecucion.log
done
echo "===== Terminado a las $(date +%H:%M) =====" | tee -a resultados/ejecucion.log
