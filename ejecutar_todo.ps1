# ejecutar_todo.ps1 - Versión para Windows de ejecutar_todo.sh: lanza los ejercicios 1 y 2, la
# referencia de la P2, la curva de aprendizaje, las gráficas y el análisis de errores, uno detrás
# de otro. El ejercicio 3 no se lanza (ya está hecho y necesita Ollama); para repetirlo, añade
# 'ej3\pln_p3_7461_07_e3.py' al final de $scripts.
# Si un script falla, sigue con el siguiente. Todo lo que sale por pantalla se guarda también en
# resultados\ejecucion.log.
#
# Uso (en PowerShell, desde la carpeta de la práctica):
#   powershell -ExecutionPolicy Bypass -File .\ejecutar_todo.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force resultados | Out-Null
$log = 'resultados\ejecucion.log'
$env:PYTHONUTF8 = '1'   # para que las tildes y la ñ salgan bien en el log

$scripts = 'ej1\pln_p3_7461_07_e1.py', 'ej2\referencia_p2.py', 'ej2\pln_p3_7461_07_e2.py',
           'ej2\curva_aprendizaje.py', 'ej2\visualizar_resultados.py', 'ej2\analisis_errores.py'

foreach ($script in $scripts) {
    "===== $script (empieza a las $(Get-Date -Format HH:mm)) =====" | Tee-Object -FilePath $log -Append
    # -u: sin búfer, para que el log se escriba en el momento
    uv run python -u $script 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
}
"===== Terminado a las $(Get-Date -Format HH:mm) =====" | Tee-Object -FilePath $log -Append
