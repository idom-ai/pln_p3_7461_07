# ejecutar_todo.ps1 - Versión para Windows de ejecutar_todo.sh: lanza los tres ejercicios y las
# gráficas, uno detrás de otro. Si un script falla, sigue con el siguiente. Todo lo que sale por
# pantalla se guarda también en resultados\ejecucion.log.
#
# Uso (en PowerShell, desde la carpeta de la práctica, con Ollama abierto):
#   powershell -ExecutionPolicy Bypass -File .\ejecutar_todo.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force resultados | Out-Null
$log = 'resultados\ejecucion.log'
$env:PYTHONUTF8 = '1'   # para que las tildes y la ñ salgan bien en el log

$scripts = 'ej1\pln_p3_7461_07_e1.py', 'ej2\pln_p3_7461_07_e2.py',
           'ej2\visualizar_resultados.py', 'ej3\pln_p3_7461_07_e3.py'

foreach ($script in $scripts) {
    "===== $script (empieza a las $(Get-Date -Format HH:mm)) =====" | Tee-Object -FilePath $log -Append
    # -u: sin búfer, para que el log se escriba en el momento
    uv run python -u $script 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
}
"===== Terminado a las $(Get-Date -Format HH:mm) =====" | Tee-Object -FilePath $log -Append
