# Estrategia de chips — reglas guía

El timing óptimo de chips requiere proyectar la temporada completa
(incluyendo double gameweeks que aún no existen en el calendario), lo cual
excede lo que nuestra heurística de xP puede sostener con honestidad. Estas
reglas capturan la mayor parte del valor sin fingir precisión:

## Recordatorio estructural (2026/27)

- Hay **dos sets de chips** (uno por mitad de temporada). El primer set
  **expira en el deadline de GW19** (18:30 UTC, vie 1 enero 2027 — dato
  tomado de la API, no de memoria: esta línea decía "13:30 GMT, sáb 2 de
  enero", un día tarde) — un chip
  del primer set sin usar se pierde, no se acumula.
- **Un solo chip por fecha.** Dos que superen su umbral la misma semana no
  se juegan los dos: se juega uno y el otro espera. Esta línea faltaba, y
  en GW16 el briefing publicó Bench Boost y Triple Captain a la vez — el
  modelo había elegido uno solo (Bench Boost), pero la tabla los marcaba
  los dos. La regla vive ahora en `best_one_week_chip()` en `chips.py`, y
  tanto la decisión como el briefing la consultan ahí.
- Corolario: hacia GW15-18, bajá el estándar de "momento perfecto". Un chip
  usado en un momento decente vale más que un chip vencido.

## Wildcard

Usalo cuando el equipo tiene **4+ problemas simultáneos** (lesionados,
suspendidos, jugadores cuyo calendario se pone cuesta arriba) — ahí los
hits individuales costarían más que rehacer todo. Momentos típicos: tras
las ventanas internacionales (lesiones acumuladas) o cuando el mercado se
movió tanto que tu equipo quedó descalzado de precio.

## Bench Boost

Solo en un **double gameweek** donde tus 15 jugadores tengan partido (ideal:
la semana siguiente a un Wildcard armado a propósito para eso). El asesor de
transferencias avisa cuando detecta un double gameweek en el horizonte.

## Triple Captain

Un capitán premium en double gameweek con dos fixtures accesibles, o en el
fixture más fácil de la temporada de tu mejor jugador. No lo "guardes para
siempre": si llegó GW17 del primer set sin double gameweek a la vista, usalo
en el mejor single fixture disponible.

## Free Hit

Para un **blank gameweek** (pocos de tus jugadores tienen partido) o una
fecha donde el calendario favorece masivamente a equipos que no tenés.
Es el chip de emergencia — no lo quemes en una mejora marginal.
