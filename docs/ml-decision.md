# ¿Machine Learning? — decisión del 18 de diciembre de 2026

## El criterio, fijado de antemano

En septiembre se escribió el criterio antes de tener los datos, para no
decidir mirando el resultado: **si tras dos rondas de ajuste manual el
sesgo persiste, se justifica usar ML. Si no, no tocarlo.**

Las dos rondas ocurrieron:

1. **GW6** — se reemplazó el motor propio (xG/xA, clean sheet, DEFCON) por
   `points_per_game × disponibilidad × fixture`.
2. **GW11** — se reconstruyó el horizonte de 4 fechas sobre
   `points_per_game`, tras medir que el horizonte dedicado (0.497) perdía
   contra el modelo de una fecha (0.728).

## Primera pregunta: ¿el sesgo persiste?

Sí, y es más estable de lo que esperaba.

| Ventana | n | Sesgo (pred − real) | MAE |
|---|---|---|---|
| GW1–5 (motor propio) | 2 412 | −0.291 | 1.725 |
| GW6–10 (tras ajuste 1) | 2 332 | −0.491 | 1.448 |
| GW11–15 (tras ajuste 2) | 2 391 | −0.523 | 1.511 |

Las 10 fechas desde GW6 tienen sesgo negativo, entre −0.43 y −0.64. No es
ruido: es un corrimiento sistemático.

Y no es una constante. Ajustando la recta `real = a + b·xP`:

| Ventana | a | b |
|---|---|---|
| GW1–5 | +0.699 | **0.743** |
| GW6–10 | +0.847 | **0.741** |
| GW11–15 | +0.875 | **0.738** |

La pendiente es **0.74 en las tres ventanas, estable a tres decimales**,
pese a dos rondas de ajuste. Las predicciones están sobre-dispersas ~35%:
el modelo sobrestima al tope (+1.75 en los de xP ≥ 5) y subestima al medio
(−1.16 en los de xP 1–2).

Por el criterio literal, el gatillo se dispara. Así que se evaluó ML.

## Segunda pregunta: ¿corregir el sesgo mejora algo?

No. Lo **empeora**.

Aplicando la recta fuera de muestra (ajustada con todo lo anterior a cada
fecha, aplicada a la siguiente), el MAE sube de 1.486 a 1.620: **+9%**. El
intercepto de +0.87 le regala casi un punto a cada jugador que no jugó, y
esos son el **37% de las filas**.

El "sesgo" no es un defecto. Es la aritmética de predecir un valor
esperado sobre una distribución con exceso de ceros: un jugador con 60% de
probabilidad de jugar va a parecer subestimado entre los que jugaron y
sobrestimado entre los que no. Eso es lo que *significa* un valor
esperado, no un error a corregir.

## Tercera pregunta: ¿ML le gana al modelo vigente?

Prueba *walk-forward* honesta: entrenar con todas las fechas anteriores,
predecir la siguiente, GW9 a GW15. Solo columnas `_at_prediction`, que por
construcción existían antes del deadline.

**En Spearman global, sí — y de forma sólida:**

| Predictor | ρ global (7 fechas) |
|---|---|
| modelo vigente | 0.6227 |
| gradient boosting (con las salidas del modelo) | 0.6466 |
| gradient boosting (solo 5 features crudas) | **0.6553** |
| ridge | 0.6338 |

El gradient boosting gana en 7 de 7 fechas. Bootstrap de la diferencia:
IC95% **[+0.0135, +0.0335]**, excluye el cero. Repetido con 5 semillas × 3
configuraciones: Δρ entre +0.019 y +0.036, **positivo en las 15**.

Dato incómodo para el repo: ML con **solo 5 features crudas** (precio,
propiedad, points_per_game, ep_next, start_rate) le gana a ML *con* las
salidas del motor hecho a mano. El motor no aporta; estorba.

**En lo que decide, no:**

| | ρ global | ρ top-30 | Puntos del XI (7 fechas) |
|---|---|---|---|
| modelo vigente | 0.623 | **+0.101** | **335** |
| ML (features crudas) | **0.655** | −0.026 | 313 |
| híbrido (paramétrico + minutos por ML) | 0.643 | −0.044 | 315 |

ML perdió la prueba del XI en **15 de 15 configuraciones**. En el top 30
—donde de verdad se elige— su orden quedó por debajo del azar.

### Por qué las dos cosas son ciertas a la vez

No es contradicción, es la métrica equivocada. Spearman global pondera
igual a los ~476 jugadores de cada fecha. De esos:

- **55%** tiene xP < 1.0: nunca van a ser elegidos.
- **37%** no jugó ni un minuto.
- Candidatos reales (xP ≥ 3): **72 por fecha**, el 15% de las filas.

El ILP elige 15. La capitanía elige 1. Mejorar el orden de los 300 que
jamás se van a mirar sube el número y no cambia ninguna decisión.

## Lo que se encontró de paso: el techo no es el modelo, es la información

Condicionando en que el jugador **jugó 60+ minutos** (GW6–15, n = 2 001),
el poder de ordenamiento se desploma para *todos* los predictores:

| Predictor | ρ dentro del grupo que jugó |
|---|---|
| `xp_next` (el nuestro) | +0.075 |
| `now_cost` (el mercado) | +0.135 |
| `points_per_game` | +0.075 |
| `ep_next` (el de FPL) | +0.054 |
| `selected_by_percent` | +0.060 |

**No es restricción de rango**: el desvío de xP *dentro* de ese grupo es
1.66, **mayor** que el 1.59 del pool completo. La dispersión está; la
señal no.

O sea: casi todo el ρ = 0.62 del modelo es acertar **quién juega**. Una vez
que el jugador pisa la cancha, nada de lo que hay disponible anticipa su
puntaje — ni la estimación de FPL, ni el precio, que es el juicio agregado
de millones de managers.

Ningún modelo extrae señal que las features no contienen. Esto confirma y
generaliza lo que la calibración de GW4 ya había visto en el motor propio
(scoring 0.036 contra start_rate 0.367): no era un defecto de *ese* motor.

El único lugar donde ML sí midió mejor es, consistentemente, **predecir
quién juega**: Brier 0.1436 → 0.1277 (−11%), ordenamiento 0.646 → 0.685.
Pero al enchufarlo al modelo paramétrico (el híbrido de la tabla de
arriba), el XI empeoró igual.

## Decisión: no se adopta ML

El gatillo se disparó y la evaluación se hizo. El resultado es que **ML
mejora la métrica con la que se iba a juzgar, y empeora la decisión**.

Honestidad sobre la fuerza de la evidencia: las pruebas a nivel decisión
**no son concluyentes por sí solas** — 7 fechas, 11 jugadores por fecha.

- Δ puntos del XI: −3.1/fecha, IC95% **[−11.7, +5.4]** — incluye el cero.
- Δ ρ top-30: −0.128, IC95% **[−0.273, +0.000]** — incluye el cero, apenas.

Lo que sí es sólido es que la ventaja de ML está **concentrada donde no se
decide**. Una mejora significativa sobre el objetivo equivocado no
justifica el cambio, y el costo no es cero: una dependencia nueva
(scikit-learn), un pipeline de entrenamiento, no-determinismo, y perder la
explicabilidad de la que vive el briefing — hoy se puede decir *por qué*
un jugador proyecta lo que proyecta.

**Lo que sí cambia es la métrica, no el modelo.** El reporte de
calibración ahora publica ρ del top-30 y puntos del XI junto al Spearman
global (`_decision_power_section`). El próximo cambio de modelo se juzga
con eso.

## Lo que queda abierto

El motor propio **retirado** sigue grabado como sombra, y en la prueba del
XI con formación legal (GW6–15) saca **+2.10 pts/fecha** sobre `xp_next`,
ganando 5 de 10 fechas — IC95% [−2.40, +7.00], incluye el cero, y en
capitanía va levemente **peor** (−0.60/fecha). No alcanza para revertir
GW6, pero sí deja una pregunta: el motor quedó último en Spearman global
(0.353) y no está claramente peor donde se decide. Se decidió con la
métrica que hoy sabemos que es la equivocada.

Se sigue midiendo. Con 10 fechas más, el intervalo se parte al medio y la
pregunta se contesta.

## Reproducir

Los scripts de esta evaluación fueron temporales a propósito (scikit-learn
no entra en `requirements.txt`). Lo que queda en el repo es la sección de
métricas de decisión en `gameweek_lab/calibration.py` y este documento.
Todo lo medido sale de `data/processed/xp_calibration.csv`, que guarda
cada predicción con las features que existían antes del deadline.
