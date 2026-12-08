#!/bin/bash
# Mide una candidata (G3, K = 7, firma oficial) contra la v9 y el grupo de validación 3, con 200 y 1000 pasos.
# Uso: bash ejercicio_snake/agente2/lanzar_cand.sh NOMBRE REDES [PRUEBAS]
#   PRUEBAS por defecto: "cara val3" (también val2 y decision). Registros en results/agente2/logs/NOMBRE_PRUEBA_msPASOS.log
DIR="$(cd "$(dirname "$0")" && pwd)"
LOGS="$DIR/../results/agente2/logs"
NOMBRE=$1; REDES=$2; PRUEBAS=${3:-"cara val3"}
for ms in 200 1000; do
  for p in $PRUEBAS; do
    # partidas: cara 1000 / 500 y grupos 500 / 300 por rival (con 200 / 1000 pasos)
    if [ "$p" = "cara" ]; then n=$([ $ms = 200 ] && echo 1000 || echo 500); else n=$([ $ms = 200 ] && echo 500 || echo 300); fi
    python3 -u "$DIR/medir_candidata.py" "$REDES" 7 $p $n $ms 2>&1 | grep --line-buffered -v "^pygame\|Hello from" \
      > "$LOGS/${NOMBRE}_${p}_ms${ms}.log"
  done
done
