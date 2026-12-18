"""Loop de calibración: compara el xP proyectado contra los puntos reales,
fecha a fecha, para poder responder con datos si el modelo tiene sesgos
sistemáticos (¿sobrestima delanteros? ¿subestima defensas baratas?) — en
vez de solo confiar en que la heurística "se siente bien".

Dos pasos independientes, cada uno gateado para no duplicar trabajo:

1. `snapshot_predictions()`: graba qué proyecta el modelo para cada
   jugador de la fecha que viene, y lo **refresca en cada corrida hasta
   el deadline**. Sin esto la proyección se pierde apenas se refrescan
   los datos al día siguiente — `players_scored.csv` se sobreescribe, no
   guarda historial. Se refresca porque la decisión se toma sobre el
   último dato previo al deadline, no sobre el de días antes.
2. `record_actual_points()`: una vez que una fecha queda con resultados y
   bonus points ya asignados (todos sus partidos terminados),
   completa los puntos reales de esa fecha en el historial, usando
   `/event/{id}/live/` — a diferencia de `event_points` en
   bootstrap-static (que solo refleja la fecha "actual" del juego y se
   pisa apenas arranca la siguiente), este endpoint no es ambiguo sobre
   a qué fecha se refiere.

Deliberadamente NO auto-corrige el modelo con lo que encuentra: con dos
o tres fechas jugadas, "corregir" sería ajustar contra ruido, no señal.
`build_calibration_report` imprime el análisis para que lo lea una
persona — decidir si vale ajustar el modelo, una vez haya semanas
suficientes, es aparte.
"""

import json
from datetime import datetime, timezone

import pandas as pd

from gameweek_lab.config import DATA_PROCESSED_DIR, DATA_RAW_DIR
from gameweek_lab.analysis import shadow_expected_points
from gameweek_lab.build_dataset import get_deadline_for_gameweek
from gameweek_lab.fetch import fetch_event_live

CALIBRATION_PATH = DATA_PROCESSED_DIR / "xp_calibration.csv"
CALIBRATION_COLUMNS = [
    "gameweek", "player_id", "web_name", "position", "team_name",
    "xp_predicted", "now_cost_at_prediction", "selected_by_percent_at_prediction",
    "points_per_game_at_prediction", "ep_next_at_prediction", "start_rate_at_prediction",
    "xp_horizon_at_prediction",
    "xp_model_at_prediction", "xp_horizon_model_at_prediction",
    "ep_x_fixture_at_prediction",
    "ep_x_start_rate_at_prediction", "ep_x_availability_at_prediction",
    "actual_points", "actual_minutes",
]
# Predictores contra los que se compara el modelo, además de él mismo.
# Sin un baseline, un MAE de 1.44 no dice nada: lo que importa es si
# `xp_next` ordena mejor que alternativas triviales que no requieren
# modelo alguno. `ep_next` es la propia estimación de FPL, el rival
# natural; `points_per_game` es el predictor de una línea; y
# `selected_by_percent` es el consenso del mercado.
BASELINE_COLUMNS = {
    # `xp_predicted` es lo que el sistema usó EN ESA FECHA, no un modelo
    # fijo: hasta GW5 fue el motor propio, en GW6 brevemente `ep_next`, y
    # desde GW6 es `points_per_game × disponibilidad × fixture` (ver
    # _next_gameweek_ranking en analysis.py). Por eso el rótulo no nombra
    # un modelo — nombrar uno haría que las fechas viejas mintieran.
    "xp_predicted": "xp_next (lo que se usó esa fecha)",
    "ep_next_at_prediction": "ep_next (estimación de FPL)",
    # `points_per_game` es de la temporada EN CURSO (FPL lo resetea), y
    # desde GW6 es la base del modelo vigente — acá aparece crudo, sin el
    # ajuste por disponibilidad ni por calendario que el modelo le aplica.
    "points_per_game_at_prediction": "points_per_game (crudo, sin ajustes)",
    "selected_by_percent_at_prediction": "selected_by_percent (el mercado)",
    "start_rate_at_prediction": "start_rate (solo titularidad)",
    "now_cost_at_prediction": "now_cost (solo precio)",
    # Variantes candidatas del propio modelo (ver shadow_expected_points en
    # analysis.py). No deciden nada: se miden al lado del modelo vigente
    # para que el ajuste de GW6 salga de datos y no de una apuesta.
    # Al retirar una sombra hay que sacarla de ACÁ, no solo de
    # `shadow_expected_points`: `available` la mantendría viva por las
    # fechas viejas que sí la tienen, y entonces `common` —que exige
    # todas las columnas presentes— descartaría cada fecha nueva.
    # Retiradas tras GW6 con su pregunta contestada: `xp_fresh`,
    # `ppg_shrunk` y `xp_ep_blend` (ver analysis.py).
    "xp_model_at_prediction": "[sombra] el motor propio (xG/xA/CS/DEFCON)",
    "xp_horizon_model_at_prediction": "[sombra] el horizonte viejo (motor propio)",
    "ep_x_fixture_at_prediction": "[sombra] ep_next x dificultad del rival",
    "ep_x_start_rate_at_prediction": "[sombra] ep_next x start_rate",
    "ep_x_availability_at_prediction": "[sombra] ep_next x disponibilidad",
}
# El umbral se cuenta en FECHAS, no en observaciones. Una fecha aporta
# ~480 filas, pero no son 480 evidencias independientes: comparten los
# mismos 10 partidos, el mismo clima de resultados y las mismas sorpresas.
# Un umbral por observaciones daba vía libre tras un solo gameweek, que es
# justo cuando las conclusiones son menos confiables.
MIN_GAMEWEEKS_FOR_BIAS_REPORT = 4


def _load_history() -> pd.DataFrame:
    if CALIBRATION_PATH.exists():
        return pd.read_csv(CALIBRATION_PATH)
    return pd.DataFrame(columns=CALIBRATION_COLUMNS)


def _save_history(history: pd.DataFrame) -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    history.to_csv(CALIBRATION_PATH, index=False)


def _completed_gameweeks() -> set[int]:
    """Gameweeks cuyos partidos ya terminaron todos.

    Se mira `finished_provisional` (o `finished`) en los fixtures, no
    `data_checked` en los events. Verificado en GW1: los 10 partidos
    terminaron, los bonus ya estaban asignados y los puntos eran
    definitivos, pero `data_checked` seguía en False — FPL lo marca
    recién tras su verificación final, que puede tardar días. Esperar ese
    flag dejaba la calibración parada indefinidamente sobre datos que ya
    estaban completos.

    Exige que TODOS los partidos de la fecha hayan terminado: capturar con
    un partido en curso daría puntos parciales.
    """
    path = DATA_RAW_DIR / "fixtures.json"
    with open(path, encoding="utf-8") as f:
        fixtures = json.load(f)

    by_gameweek: dict[int, list[bool]] = {}
    for fixture in fixtures:
        gameweek = fixture.get("event")
        if gameweek is None:
            continue  # partido postergado sin fecha asignada
        done = bool(fixture.get("finished") or fixture.get("finished_provisional"))
        by_gameweek.setdefault(gameweek, []).append(done)

    return {gw for gw, done_flags in by_gameweek.items() if all(done_flags)}


def snapshot_predictions(players: pd.DataFrame) -> str:
    """Graba la proyección de cada jugador disponible para el próximo
    gameweek, **refrescándola en cada corrida hasta que pase el
    deadline**. Después del deadline queda congelada.

    Antes se grababa una sola vez, apenas `next_gameweek` cambiaba, y no
    se volvía a tocar. Eso dejaba dos problemas:

    1. **Se medía una predicción vieja, no la que el modelo usa.** Las
       decisiones se toman en las últimas 3 horas antes del deadline (ver
       `evolve_base_squad`); el snapshot se tomaba días antes. Se estaba
       calibrando contra un número que el sistema nunca llegó a usar.
    2. **Las fechas no eran comparables entre sí.** GW5 se grabó 4 días
       antes de su deadline; GW6, por el parate de selecciones, se grabó
       **19 días antes**. Medir las dos con la misma vara no tiene
       sentido cuando una tuvo cinco veces más tiempo para desactualizarse.

    Refrescar en cada corrida resuelve ambos y además es más robusto que
    grabar solo dentro de la ventana del deadline: si una corrida falla,
    queda la anterior en vez de perderse la fecha entera. Lo que se
    conserva es siempre la última proyección **previa** al deadline, que
    es exactamente la que el modelo va a usar para decidir.

    Se congela en dos casos, y en ninguno se toca lo ya grabado: cuando
    el deadline ya pasó (el equipo real está bloqueado, la predicción es
    definitiva) y cuando la fecha ya tiene puntos reales cargados.
    """
    history = _load_history()
    next_gw = int(players["next_gameweek"].dropna().mode().iloc[0])
    existing = history["gameweek"] == next_gw if not history.empty else pd.Series(dtype=bool)

    if existing.any():
        if history.loc[existing, "actual_points"].notna().any():
            return f"GW{next_gw} ya está cerrado con puntos reales — no se toca."
        deadline = get_deadline_for_gameweek(next_gw)
        if deadline is not None and datetime.now(timezone.utc) > deadline:
            return f"GW{next_gw}: el deadline ya pasó — la predicción queda como estaba."
        history = history[~existing]
        accion = "actualizada"
    else:
        accion = "grabada"

    eligible = players[players["status"] == "a"].copy()
    snapshot = pd.DataFrame({
        "gameweek": next_gw,
        "player_id": eligible["id"],
        "web_name": eligible["web_name"],
        "position": eligible["position"],
        "team_name": eligible["team_name"],
        "xp_predicted": eligible["xp_next"],
        "now_cost_at_prediction": eligible["now_cost"],
        "selected_by_percent_at_prediction": eligible["selected_by_percent"],
        # Baselines congelados junto con la predicción: comparar contra
        # ellos más tarde exige tener su valor *previo al deadline*, no el
        # de hoy. Sin esto no hay forma de saber si el modelo aporta algo
        # sobre predictores triviales.
        "points_per_game_at_prediction": eligible["points_per_game"],
        "ep_next_at_prediction": eligible["ep_next"],
        "start_rate_at_prediction": eligible["start_rate"],
        # El horizonte a 4 fechas es lo que decide las TRANSFERENCIAS, y
        # nunca se había grabado: por eso no hay forma de saber si ordena
        # bien. Medirlo exige cruzarlo contra la suma de puntos reales de
        # las 4 fechas siguientes, así que el dato tiene que empezar a
        # acumularse antes de poder responder la pregunta.
        "xp_horizon_at_prediction": eligible.get("xp_horizon"),
        "actual_points": pd.NA,
    })
    # Variantes candidatas: se graban junto a la prediccion real para poder
    # compararlas despues sobre las mismas filas. No influyen en ninguna
    # decision de esta fecha ni de ninguna otra.
    for name, values in shadow_expected_points(eligible).items():
        snapshot[f"{name}_at_prediction"] = values.values
    history = pd.concat([history, snapshot], ignore_index=True)
    _save_history(history)
    return f"GW{next_gw}: predicción {accion} para {len(snapshot)} jugadores."


def record_actual_points() -> str:
    """Completa `actual_points` para cualquier fecha ya finalizada
    (todos sus partidos jugados) que todavía tenga huecos en el historial.

    Frágil a propósito, documentado: si el pipeline no corre por un buen
    tiempo, no se pierde nada — /event/{id}/live/ siempre da los puntos
    de esa fecha puntual sin importar cuánto avanzó la temporada después
    (a diferencia de event_points en bootstrap-static).
    """
    history = _load_history()
    if history.empty:
        return "Sin predicciones grabadas todavía — nada que completar."

    pending_mask = history["actual_points"].isna()
    if not pending_mask.any():
        return "El historial ya tiene todos los puntos reales completados."

    completed_gws = _completed_gameweeks()
    pending_gws = sorted(set(history.loc[pending_mask, "gameweek"]) & completed_gws)

    if not pending_gws:
        return "No hay fechas finalizadas todavía pendientes de completar."

    filled = 0
    for gw in pending_gws:
        live = fetch_event_live(gw)
        if not live["elements"]:
            continue  # la fecha figura terminada pero el endpoint vino vacío — se reintenta después
        points_by_id = {e["id"]: e["stats"]["total_points"] for e in live["elements"]}
        # Los minutos hacen falta para las auto-suplencias: FPL reemplaza a
        # un titular que jugó 0 minutos, y sin eso el total de un plantel
        # sale mal. Con `actual_points` solo no se distingue "jugó y no
        # puntuó" de "no jugó" — ver gameweek_lab/lineups.py.
        minutes_by_id = {e["id"]: e["stats"]["minutes"] for e in live["elements"]}
        rows = history.index[(history["gameweek"] == gw) & pending_mask]
        for idx in rows:
            player_id = history.loc[idx, "player_id"]
            if player_id in points_by_id:
                history.loc[idx, "actual_points"] = points_by_id[player_id]
                history.loc[idx, "actual_minutes"] = minutes_by_id.get(player_id)
                filled += 1

    _save_history(history)
    return f"Completados {filled} puntos reales en {len(pending_gws)} fecha(s): {pending_gws}."


def build_calibration_report() -> str:
    """Compara xP proyectado vs. puntos reales — sesgo general y por
    posición. Con pocas observaciones, dice explícitamente que es
    demasiado pronto para sacar conclusiones, en vez de mostrar un
    "sesgo" que en realidad es ruido de muestra chica.
    """
    history = _load_history()
    complete = history.dropna(subset=["actual_points"])
    if complete.empty:
        return "Sin puntos reales registrados todavía — nada que calibrar."

    complete = complete.copy()
    complete["error"] = complete["actual_points"] - complete["xp_predicted"]

    lines = [
        f"=== Calibración del modelo — {len(complete)} observaciones "
        f"({complete['gameweek'].nunique()} fecha(s)) ==="
    ]
    gameweeks = complete["gameweek"].nunique()
    if gameweeks < MIN_GAMEWEEKS_FOR_BIAS_REPORT:
        lines.append(
            f"AVISO: solo {gameweeks} fecha(s) de datos (hacen falta "
            f"{MIN_GAMEWEEKS_FOR_BIAS_REPORT} para leer esto como tendencia). Las "
            f"{len(complete)} filas provienen de los mismos partidos, así que no son "
            "observaciones independientes: es un vistazo, no un diagnóstico."
        )

    overall_bias = complete["error"].mean()
    mae = complete["error"].abs().mean()
    direction = "el modelo SUBestima" if overall_bias > 0 else "el modelo SOBREestima"
    lines.append(
        f"Sesgo general: {overall_bias:+.2f} pts/jugador ({direction} en promedio) "
        f"| Error absoluto promedio: {mae:.2f} pts"
    )

    lines += _availability_vs_scoring_section(complete)
    lines += _ranking_power_section(complete)
    lines += _decision_power_section(complete)

    played = complete[complete["actual_points"] > 0]
    by_position = played.groupby("position")["error"].agg(["mean", "count"]).round(2)
    lines.append("\n-- Sesgo por posición (SOLO jugadores con puntos) --")
    lines.append("Positivo = el modelo se quedó corto.")
    lines.append(by_position.to_string())

    return "\n".join(lines)


def _availability_vs_scoring_section(complete: pd.DataFrame) -> list[str]:
    """Separa el error de disponibilidad del error de scoring.

    El sesgo agregado promedia dos poblaciones que fallan en direcciones
    opuestas y se cancelan: al que no juega se le regalan puntos que nunca
    va a cobrar (sesgo negativo), y al que juega se le queda corto (sesgo
    positivo). Un solo número no permite saber cuál de los dos problemas
    se está arreglando.

    Cuidado al leer la fila "jugó": una parte de ese sesgo es artefacto de
    condicionar, no un defecto. Si a un jugador con 60% de probabilidad de
    arrancar se le cobran 1.2 de los 2 puntos de aparición, al mirar solo
    a quienes efectivamente jugaron el modelo SIEMPRE va a quedar corto.
    Ese componente es correcto por diseño (el xP es un valor esperado
    incondicional); lo que importa es cuánto sesgo queda por encima de él.
    """
    played = complete[complete["actual_points"] > 0]
    missed = complete[complete["actual_points"] == 0]

    rows = [
        ("No apareció", missed["error"].mean(), len(missed)),
        ("Jugó", played["error"].mean(), len(played)),
        ("Agregado", complete["error"].mean(), len(complete)),
    ]
    lines = ["\n-- Sesgo separado: disponibilidad vs scoring --"]
    lines.append(f"{'Población':<14}{'Sesgo':>9}{'n':>7}")
    for label, bias, n in rows:
        bias_text = f"{bias:+.2f}" if n else "—"
        lines.append(f"{label:<14}{bias_text:>9}{n:>7}")

    if len(played):
        # Cuánto del sesgo de los que jugaron es el artefacto de
        # condicionar: los puntos de aparición que el modelo repartió
        # hacia el escenario "no juega" y que, visto solo entre quienes
        # jugaron, nunca podía cobrar.
        start_rate = complete.get("start_rate_at_prediction")
        if start_rate is not None and played["start_rate_at_prediction"].notna().any():
            expected_shortfall = (2 * (1 - played["start_rate_at_prediction"])).mean()
            residual = played["error"].mean() - expected_shortfall
            lines.append(
                f"\nDe los {played['error'].mean():+.2f} de quienes jugaron, ~{expected_shortfall:.2f} "
                f"es artefacto de condicionar (puntos de aparición asignados al escenario "
                f"'no juega'). Sesgo de scoring residual: {residual:+.2f}."
            )
        else:
            lines.append(
                "\n(Sin `start_rate_at_prediction` en estas fechas no se puede separar el "
                "artefacto de condicionar del sesgo real; disponible desde el próximo snapshot.)"
            )
    return lines


def _best_legal_xi(group: pd.DataFrame, column: str) -> pd.DataFrame:
    """Los 11 mejores según `column` que forman una alineación LEGAL.

    Sin la restricción de formación el número miente: `nlargest(11)` puede
    devolver once defensores, y entonces el predictor que más infla una
    posición gana la comparación sin ordenar mejor a nadie. Medido: el
    motor propio parecía sacarle 4.8 pts/fecha a `xp_next` con el top-11
    libre; con formación legal la diferencia baja a 2.1 y el IC95% pasa a
    incluir el cero.
    """
    group = group.sort_values(column, ascending=False)
    minimos = {"GKP": 1, "DEF": 3, "MID": 2, "FWD": 1}
    topes = {"GKP": 1, "DEF": 5, "MID": 5, "FWD": 3}
    elegidos: list = []
    cuenta = {pos: 0 for pos in topes}
    for pos, minimo in minimos.items():
        for idx in group[group["position"] == pos].head(minimo).index:
            elegidos.append(idx)
            cuenta[pos] += 1
    for idx, row in group.drop(index=elegidos).iterrows():
        if len(elegidos) >= 11:
            break
        if cuenta.get(row["position"], 0) < topes.get(row["position"], 0):
            elegidos.append(idx)
            cuenta[row["position"]] += 1
    return group.loc[elegidos]


# Cuántos jugadores entran en la medición "donde se decide". El ILP elige
# 15 de ~480 y la capitanía 1; medir el orden de los 480 reparte el peso
# sobre jugadores que jamás van a entrar. 30 es el pool realista de
# candidatos de cada fecha (medido: 72 filas por fecha con xP >= 3).
DECISION_POOL = 30


def _decision_power_section(complete: pd.DataFrame) -> list[str]:
    """Poder de ordenamiento DONDE SE DECIDE, no sobre el pool entero.

    Esta sección existe por lo que se midió el 18/12/2026 al evaluar si
    convenía pasar a Machine Learning (ver `docs/ml-decision.md`). Un
    gradient boosting entrenado fecha a fecha le ganaba al modelo vigente
    en Spearman global por +0.029, con IC95% [+0.014, +0.034] que excluye
    el cero —y aun así armaba un XI PEOR en 15 de 15 configuraciones.

    La contradicción no era del modelo, era de la métrica. Spearman global
    pondera igual a los ~480 jugadores de la fecha, y de esos el 55% tiene
    xP < 1.0: nunca van a ser elegidos. Mejorar su orden sube el número y
    no cambia ninguna decisión. Peor: el 37% no jugó ni un minuto, así que
    buena parte de lo que Spearman premia es acertar quién NO juega, un
    problema ya resuelto por `start_rate`.

    Por eso acá se miden dos cosas que sí se parecen a una decisión:

    - **Spearman en el top 30** de cada predictor: ¿ordena bien a los que
      de verdad compiten por un puesto?
    - **Puntos reales del mejor XI** que ese predictor habría elegido: la
      traducción más directa al objetivo real, que es puntos totales.

    El segundo es ruidoso —11 jugadores por fecha— y por sí solo no
    concluye nada; se publica igual porque es lo único que está en las
    unidades que importan. El primero es la métrica con la que conviene
    juzgar el próximo cambio de modelo.
    """
    lines = ["\n-- Donde se decide: top 30 y XI (no el pool de 480) --"]
    available = {
        column: label for column, label in BASELINE_COLUMNS.items()
        if column in complete.columns and complete[column].notna().any()
    }
    common = complete.dropna(subset=list(available)) if available else complete
    if len(common) <= 10 or common["gameweek"].nunique() < 2:
        lines.append("Todavía no hay fechas suficientes para medir el top 30.")
        return lines

    lines.append(
        f"Spearman calculado SOLO sobre los {DECISION_POOL} mejores de cada predictor, "
        "y puntos reales del XI que habría elegido. Promedios por fecha."
    )
    lines.append("")

    filas = []
    for column, label in available.items():
        rhos, puntos = [], []
        for _, group in common.groupby("gameweek"):
            top = group.nlargest(DECISION_POOL, column)
            if len(top) >= 3:
                rhos.append(top[column].rank().corr(top["actual_points"].rank()))
            puntos.append(_best_legal_xi(group, column)["actual_points"].sum())
        if rhos:
            serie = pd.Series(rhos).dropna()
            filas.append((label, serie.mean() if len(serie) else float("nan"),
                          pd.Series(puntos).mean()))

    lines.append(f"{'Predictor':<44}{'ρ top30':>9}{'XI pts/fecha':>14}")
    for label, rho, pts in sorted(filas, key=lambda item: item[2], reverse=True):
        marker = "  <-- lo que se usó" if label.startswith("xp_next") else ""
        lines.append(f"{label:<44}{rho:>9.3f}{pts:>14.1f}{marker}")

    return lines


def _ranking_power_section(complete: pd.DataFrame) -> list[str]:
    """Poder de ORDENAMIENTO del modelo frente a predictores triviales.

    Lo que el modelo realmente vende es el ranking — a quién capitanear,
    a quién transferir. Un modelo perfectamente insesgado puede ser inútil
    para elegir jugadores, y uno sesgado puede ordenar perfecto.

    Acá decía que el sesgo "es una constante que se puede corregir
    sumando". Medido el 18/12/2026: no lo es, y corregirlo EMPEORA. La
    recta `real = a + b·xP` da b=0.74 en las tres ventanas de la
    temporada (GW1-5, GW6-10, GW11-15), estable a tres decimales pese a
    dos rondas de ajuste manual. Aplicar esa recta fuera de muestra sube
    el MAE un 9%, porque su intercepto (+0.87) le regala casi un punto a
    cada jugador que no jugó, y esos son el 37% de las filas. El "sesgo"
    no es un defecto: es la aritmética de predecir un valor esperado
    sobre una distribución con exceso de ceros. Ver `docs/ml-decision.md`.

    ATENCIÓN a la métrica: este Spearman es GLOBAL, sobre los ~480
    jugadores de la fecha. Sirve para comparar predictores entre sí, pero
    NO para decidir un cambio de modelo — un predictor puede ganar acá y
    elegir un XI peor. Para eso está `_decision_power_section`.

    Se usa Spearman (correlación de rangos) porque mide exactamente eso:
    si el orden propuesto coincide con el orden real, sin importar la
    escala. Si `xp_next` no le gana a `points_per_game` de forma
    sostenida, la complejidad del modelo no se está pagando.
    """
    lines = ["\n-- Poder de ordenamiento (Spearman vs puntos reales) --"]
    available = {
        column: label for column, label in BASELINE_COLUMNS.items()
        if column in complete.columns and complete[column].notna().any()
    }
    if len(available) <= 1:
        lines.append(
            "Todavía sin baselines guardados para comparar — se registran desde el "
            "próximo snapshot (points_per_game, ep_next, start_rate)."
        )
        return lines

    # TODOS los predictores se miden sobre las MISMAS filas. Los baselines
    # se empezaron a guardar despues que `xp_predicted`, asi que cada uno
    # cubre distintas fechas; comparar el promedio de 4 fechas del modelo
    # contra el de 1 fecha de un baseline no dice nada sobre cual ordena
    # mejor, solo sobre que fechas fueron mas faciles de predecir.
    common = complete.dropna(subset=list(available))
    if len(common) <= 10:
        lines.append("Todavia no hay filas con todos los predictores guardados a la vez.")
        return lines

    covered = ", ".join(f"GW{int(gw)}" for gw in sorted(common["gameweek"].unique()))
    lines.append(f"Medido sobre {len(common)} filas con todos los predictores presentes ({covered}).")
    lines.append(
        "Ojo: `xp_next` cambió de motor en GW6. Hasta GW5 era el modelo propio de este "
        "repo (0.353); desde GW6 es `points_per_game × disponibilidad × fixture`. Las "
        "fechas previas a GW6 miden el motor viejo, así que esta fila no es una serie "
        "homogénea."
    )
    lines.append("")

    scores = []
    for column, label in available.items():
        # Spearman = Pearson sobre los rangos. Se calcula asi en vez de con
        # method="spearman" porque esa via exige scipy, una dependencia
        # pesada para una transformacion de una linea (mismo criterio que
        # la Poisson en analysis.py).
        scores.append((label, common[column].rank().corr(common["actual_points"].rank())))

    lines.append(f"{'Predictor':<38}{'Spearman':>10}")
    for label, score in sorted(scores, key=lambda item: item[1], reverse=True):
        marker = "  <-- lo que se usó" if label.startswith("xp_next") else ""
        lines.append(f"{label:<38}{score:>10.3f}{marker}")

    # El modelo tiene historia mas larga que los baselines. Se muestra
    # aparte y etiquetado como NO comparable, para no perder el dato ni
    # mezclarlo con la tabla de arriba.
    lines.append("")
    lines.append("xp_next fecha por fecha (historia completa, NO comparable con la tabla de arriba):")
    for gameweek, group in complete.groupby("gameweek"):
        score = group["xp_predicted"].rank().corr(group["actual_points"].rank())
        lines.append(f"   GW{int(gameweek)}: {score:.3f}  (n={len(group)})")

    lines.append(
        "\nSi un predictor trivial le gana al modelo de forma sostenida, la complejidad "
        "no se está pagando. Una fecha aislada no alcanza para concluirlo."
    )
    return lines
