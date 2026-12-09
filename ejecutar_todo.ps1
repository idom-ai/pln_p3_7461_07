# ejecutar_todo.ps1 - Versión para Windows de ejecutar_todo.sh: lanza los ejercicios 1 y 2, la
# referencia de la P2, la curva de aprendizaje, las gráficas y el análisis de errores, uno detrás
# de otro. El ejercicio 3 no se lanza (ya está hecho y necesita Ollama).
#
# Solo ejecuta lo necesario: cuando un script termina bien, deja una marca en
# resultados\hecho\<script>.txt. Si se vuelve a lanzar (p. ej. tras un fallo o un apagón), se
# salta los scripts que ya terminaron y sigue desde el primero que falta. Como cada script usa
# los resultados de los anteriores, a partir del primero que se ejecuta se ejecutan todos.
# Para repetirlo todo desde cero, borra la carpeta resultados\hecho.
#
# Todo lo que sale por pantalla se guarda también en resultados\ejecucion.log.
#
# Uso (en PowerShell, desde la carpeta de la práctica):
#   powershell -ExecutionPolicy Bypass -File .\ejecutar_todo.ps1

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force resultados\hecho | Out-Null
$log = 'resultados\ejecucion.log'
$env:PYTHONUTF8 = '1'   # para que las tildes y la ñ salgan bien en el log

$scripts = 'ej1\pln_p3_7461_07_e1.py', 'ej2\referencia_p2.py', 'ej2\pln_p3_7461_07_e2.py',
           'ej2\curva_aprendizaje.py', 'ej2\visualizar_resultados.py', 'ej2\analisis_errores.py'

$ejecutar = $false   # pasa a $true con el primer script que falta: desde ahí se ejecutan todos
foreach ($script in $scripts) {
    $marca = 'resultados\hecho\' + (Split-Path $script -Leaf) + '.txt'
    if (-not $ejecutar -and (Test-Path $marca)) {
        "===== $script ya terminado: se salta =====" | Tee-Object -FilePath $log -Append
        continue
    }
    $ejecutar = $true

    "===== $script (empieza a las $(Get-Date -Format HH:mm)) =====" | Tee-Object -FilePath $log -Append
    # -u: sin búfer, para que el log se escriba en el momento
    uv run python -u $script 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append

    if ($LASTEXITCODE -eq 0) {
        Get-Date -Format 'yyyy-MM-dd HH:mm' | Out-File $marca   # terminó bien
    } else {
        "===== ERROR en $script: se sigue con el siguiente =====" | Tee-Object -FilePath $log -Append
        Remove-Item $marca -ErrorAction SilentlyContinue
    }
}
"===== Terminado a las $(Get-Date -Format HH:mm) =====" | Tee-Object -FilePath $log -Append
