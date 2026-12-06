# Anexo computacional — PINN y Poisson 2D

El repositorio público [PINN_Poisson](https://github.com/MichaelMobius/PINN_Poisson) contiene los programas A01–A18 y las instrucciones de ejecución. Este anexo digital reúne los registros experimentales, cuadernos y estados de modelos disponibles que acompañan a la tesis.

## Estructura

- `codigos/`: implementaciones A01–A18 y variante de A08 con peso calculado desde el lote.
- `cuadernos/`: experimentos integrados y ensayo con regularización discreta.
- `resultados/`: métricas, tablas CSV, parámetros y 42 estados finales del ensayo $J_{m,P}$.
- `modelos_2d_barrido/`, `checkpoints_shin/`, `diagnostico_shin_modelos/`: estados disponibles para evaluaciones específicas.
- `reproducibilidad/`: protocolos, inventario A–C y scripts de comprobación.

## Alcance de los registros

El archivo `resultados/resultados_shin_oscilatorio.csv` tiene 16 registros y campos `firma_protocolo` y `version_objetivo`. La variante `codigos/A08_shin_oscilatorio_peso_lote.py` no produce esos campos y calcula el peso LIPR desde el tamaño del lote. No está establecida la procedencia ejecutable de cada fila; estos resultados permiten un diagnóstico del comportamiento del entrenamiento, pero no una reproducción certificada del artículo de referencia.

Los protocolos A–C iniciales corresponden a 14 entrenamientos independientes; sus 14 estados finales originales y sus historiales individuales no están incluidos. El archivo `reproducibilidad/INVENTARIO_EJECUCIONES_ABC.csv` detalla esa disponibilidad. Los 42 archivos de pesos del ensayo posterior $J_{m,P}$ corresponden a otro protocolo y no sustituyen los estados faltantes.

## Integridad

El `MANIFIESTO_SHA256.csv` consigna la ruta, los bytes y el hash de cada archivo incluido, salvo el propio manifiesto. Las rutas se normalizaron para esta entrega; los datos numéricos CSV y estados de modelos no fueron modificados. Los cuadernos y scripts que mencionaban rutas renombradas fueron actualizados solo en esos nombres, sin alterar el procedimiento de cálculo.

Este anexo no sustituye un depósito público con DOI ni constituye un informe oficial de similitud.
