"""Briefing compacto en Markdown para redactar posts.

Por qué existe: el Project de claude.ai leía `players_scored.csv`
(592 jugadores × 32 columnas, ~39k tokens) para armar un post que usa
~20 jugadores. Además exponía dos trampas — jugadores con pocos minutos
y tasas por 90' infladas, y columnas crudas que hay que saber
interpretar.

Este archivo resuelve las tres cosas: ~10x menos tokens, ya filtrado por
muestra confiable, y en Markdown (más fácil de leer para un modelo que un
CSV ancho). Se publica en GitHub como el resto de los datos.
"""

from datetime import datetime, timezone

import pandas as pd

from gameweek_lab.analysis import (
    HORIZON_GAMEWEEKS,
    MIN_MINUTES_FOR_RANKING,
    captaincy_picks,
    top_differentials,
)
from gameweek_lab.calibration import _load_history
from gameweek_lab.transfer_advisor import (
    HIT_COST,
    HIT_UNCERTAINTY_MARGIN,
    _load_base_state,
    preview_base_transfers,
)
from gameweek_lab.config import DATA_PROCESSED_DIR

BRIEFING_PATH = DATA_PROCESSED_DIR / "briefing.md"


def _ceiling(row) -> str:
    """El techo, o "—" cuando no es comparable con el xP de esa fila.

    `xp_ceiling` sale de la distribución del motor propio (`xp_model`),
    mientras `xp_next` es `points_per_game × disponibilidad × fixture`.
    Son dos escalas distintas, así que hay filas donde el percentil 90
    queda **por debajo** del promedio — matemáticamente imposible, y
    directamente publicable si nadie lo mira. Pasó: un chat externo
    revisó el briefing y lo marcó, con razón.

    Mientras las dos escalas no se unifiquen, la fila se publica sin
    techo en vez de con un número que se contradice con el de al lado.
    Hoy afecta a 6 de los 45 jugadores con xP > 4 (eran 37 de 75 cuando
    el xP venía de `ep_next`).
    """
    return "—" if row.xp_ceiling < row.xp_next else f"{row.xp_ceiling}"


def _format_squad_table(starters: pd.DataFrame, bench: pd.DataFrame) -> str:
    lines = [
        "| Rol | Jugador | Equipo | Pos | Precio | xP | Techo | P(haul) | xP 4GW | Próximo rival | Balón parado |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for team, is_starter in ((starters, True), (bench, False)):
        for p in team.itertuples():
            if is_starter:
                role = "**Capitán**" if p.is_captain else ("Vice" if p.is_vice_captain else "Titular")
            else:
                role = f"Banco {int(p.bench_order)}"
            venue = "casa" if p.next_is_home else "fuera"
            set_pieces = p.set_piece_duties if p.set_piece_duties else "—"
            lines.append(
                f"| {role} | {p.web_name} | {p.team_name} | {p.position} | £{p.now_cost}m | "
                f"{p.xp_next} | {_ceiling(p)} | {p.haul_probability:.0%} | {p.xp_horizon} | "
                f"{p.next_opponent} ({venue}) | {set_pieces} |"
            )
    return "\n".join(lines)


def _squad_from_export(squads: pd.DataFrame, squad_type: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    team = squads[squads["squad_type"] == squad_type]
    starters = team[team["role"] == "Titular"].sort_values("xp_next", ascending=False)
    bench = team[team["role"] == "Banco"].sort_values("bench_order")
    return starters, bench


def _transfer_section(squads: pd.DataFrame, proposed_log: list[str]) -> list[str]:
    """Las transferencias: la propuesta de hoy y, si ya se ejecutó, la
    aplicada.

    Ni `my_team.csv` ni el CSV de equipos distinguen a un jugador que
    entró esta semana de uno que lleva meses — solo muestran el plantel
    resultante. Sin esta sección, la transferencia solo existía en la
    salida de terminal de `run_squad.py`, que se pierde.
    """
    state = _load_base_state()
    lines: list[str] = []

    base = set(squads[squads["squad_type"] == "Base"]["web_name"])
    projected = set(squads[squads["squad_type"] == "Base proyectado"]["web_name"])
    outgoing, incoming = sorted(base - projected), sorted(projected - base)

    if outgoing or incoming:
        lines += [
            "",
            "## Transferencia propuesta para esta fecha",
            "",
            "Todavía **no está aplicada**: la decisión definitiva se toma en las últimas "
            "horas antes del deadline, cuando ya se conocen las lesiones. Esta es la "
            "propuesta con los datos de hoy, publicada para poder preparar contenido con "
            "anticipación — puede cambiar si aparece una lesión.",
            "",
            *[f"- {line}" for line in proposed_log],
            "",
            f"Sale: {', '.join(outgoing)} · Entra: {', '.join(incoming)}",
            "",
            "El equipo con el cambio ya aplicado está en `squad_recommendations.csv` "
            "bajo `squad_type = \"Base proyectado\"`.",
            "",
            "**Es el mejor cambio de a uno, no el mejor plan posible.** El modelo "
            "evalúa reemplazos dentro de una misma posición y nunca financia un "
            "puesto vendiendo en otro (\"bajo el arquero suplente para subir un "
            "defensor\"), así que esa alternativa no fue descartada: no se evaluó. "
            "Al escribir, no lo presentes como el movimiento óptimo de la fecha.",
        ]

    perdidas = state.get("gameweeks_missed") or []
    if perdidas:
        lines += [
            "",
            "## ⚠ Fechas que pasaron sin decisión del modelo",
            "",
            f"GW{', GW'.join(str(g) for g in perdidas)}. Ninguna corrida del Action cayó "
            "dentro de la ventana de 3h previa al deadline, así que el modelo nunca "
            "decidió y no había nada que replicar. La transferencia libre de esas fechas "
            "no se pierde: queda acumulada y el modelo la cuenta.",
            "",
            "El cron de GitHub Actions es *best effort* y se retrasa bajo carga — medido, "
            "corre cada 11h en promedio y hasta 26h en el peor caso, no cada 3h como dice "
            "la configuración. Si ves que falta una decisión y el deadline se acerca, se "
            "puede disparar a mano desde la pestaña Actions del repo (`workflow_dispatch`).",
        ]

    applied = state.get("last_transfers")
    if applied:
        gameweek = state.get("last_transfer_gameweek", state.get("last_evaluated_gameweek"))
        lines += [
            "",
            f"## Movimientos ya ejecutados en GW{gameweek}",
            "",
            *[f"- {line}" for line in applied],
            "",
            f"Transferencias libres disponibles tras esa fecha: {state.get('banked_free_transfers', 0)}.",
        ]
        # Un hit es lo más contable de una fecha: el modelo pagó puntos
        # ciertos por una proyección. Sin el neto y la regla, la línea de
        # arriba dice "HIT -4" y deja al lector sin saber si fue sensato.
        hits = [line for line in applied if "HIT" in line]
        if hits:
            ganancia = sum(
                float(line.split("+")[1].split(" ")[0])
                for line in hits if "+" in line
            )
            lines += [
                "",
                f"**Por qué pagó {4 * len(hits)} puntos.** El modelo solo acepta un hit "
                f"si el cambio gana más de {HIT_COST} + {HIT_UNCERTAINTY_MARGIN} puntos "
                f"proyectados en {HORIZON_GAMEWEEKS} fechas: pagar puntos ciertos por una "
                f"proyección exige margen, no empate técnico. "
                f"Acá proyecta +{ganancia:.2f}, así que el neto es "
                f"**{ganancia - 4 * len(hits):+.2f}**.",
            ]
    return lines


def _chips_section(players: pd.DataFrame) -> list[str]:
    """Qué dice el modelo sobre jugar el Wildcard, y por qué.

    Existe porque hasta ahora el sistema no podía recomendar un chip, y
    peor: el `squad_type = "Wildcard"` del CSV se leía como si lo
    recomendara. Ese equipo es un techo teórico que vacía el banco a
    propósito y aparece igual tenga o no sentido jugarlo — comparar
    contra él infla la ganancia enormemente. Hoy, por ejemplo, su XI
    proyecta ~29 xP más que el Base, mientras la comparación honesta
    —contra el Base evolucionando con transferencias normales— da ~10.
    """
    from gameweek_lab.chips import (
        best_one_week_chip, chip_available, evaluate_one_week_chips,
        evaluate_wildcard, season_half,
    )
    from gameweek_lab.transfer_advisor import _current_gameweek
    from gameweek_lab.build_dataset import get_deadline_for_gameweek
    from datetime import datetime, timezone

    current_gw = _current_gameweek(players)
    half = season_half(current_gw)
    lines = [
        "",
        "## Chips",
        "",
        f"Set **{half}** (hay dos, uno por mitad de temporada; el que no se usa se "
        "pierde). El modelo decide los cuatro y los marca al jugarlos — acá solo hay "
        "que replicarlos en la app.",
        "",
        "| Chip | Ganancia | Umbral | ¿Jugar? | Qué aplicar |",
        "|---|---|---|---|---|",
    ]

    # Con el deadline vencido la fecha está cerrada en FPL: un chip ya no
    # se puede activar. Sin esta guarda el briefing seguía publicando
    # "SÍ" durante los días que la fecha tarda en terminar — con GW16
    # cerrado hacía 17h seguía pidiendo Triple Captain. Es la misma
    # guarda que `preview_base_transfers` ya tenía; a los chips les
    # faltaba.
    deadline = get_deadline_for_gameweek(current_gw)
    if deadline is not None and datetime.now(timezone.utc) > deadline:
        horas = (datetime.now(timezone.utc) - deadline).total_seconds() / 3600
        return lines[:4] + [
            "",
            f"**GW{current_gw} ya está cerrado** (el deadline pasó hace {horas:.0f}h), "
            "así que no hay ningún chip que activar. Los chips de la fecha siguiente "
            f"se evalúan cuando se abra GW{current_gw + 1}.",
            "",
            f"Sin usar del set {half}: "
            + (", ".join(
                chip.replace("_", " ").title()
                for chip in ("wildcard", "triple_captain", "bench_boost", "free_hit")
                if chip_available(chip, current_gw)
              ) or "ninguno") + ".",
        ]
    # FPL permite UN chip por fecha. La tabla marca "SÍ" en el que el
    # modelo juega y nada más; los que superan su umbral pero no fueron
    # elegidos se publican como "espera", nunca como una segunda
    # recomendación. En GW16 esta tabla pidió Bench Boost y Triple
    # Captain a la vez porque leía `recommend` de cada chip por separado,
    # sin pasar por el desempate que ya existía en `chips.py`.
    evaluaciones = evaluate_one_week_chips(players)
    elegido = best_one_week_chip(evaluaciones)
    token_elegido = elegido["chip"] if elegido else None
    for c in evaluaciones:
        nombre = c["chip"].replace("_", " ").title()
        if c["chip"] == token_elegido:
            marca = "**SÍ**"
        elif c["recommend"]:
            marca = "espera"
        else:
            marca = "no"
        detalle = c["detail"]
        if marca == "espera":
            detalle = (
                f"Supera su umbral, pero solo se juega un chip por fecha y esta "
                f"fecha va {token_elegido.replace('_', ' ').title()}. Sigue disponible."
            )
        lines.append(
            f"| {nombre} | {c['gain']:+.2f} | {c['threshold']} | {marca} | {detalle} |"
        )
    for chip in ("triple_captain", "bench_boost", "free_hit"):
        if not chip_available(chip, current_gw):
            lines.append(f"| {chip.replace('_',' ').title()} | — | — | ya usado | — |")

    # Si un chip de una fecha califica, hay que publicar QUE aplicar. Para
    # el Free Hit eso son 15 jugadores: la tabla de arriba solo cabe cinco
    # nombres, y recomendar el chip sin el plantel deja la decisión a
    # medias — fue lo primero que se notó al usarlo.
    for c in evaluaciones:
        # Solo el chip ELEGIDO publica su plantel. Antes bastaba con que
        # el Free Hit superara su umbral, así que si el elegido era otro
        # igual se imprimían 15 jugadores que no había que fichar.
        if c["chip"] != token_elegido or c["starters"] is None:
            continue
        titulares, banco = c["starters"], c["bench"]
        costo = titulares["now_cost"].sum() + banco["now_cost"].sum()
        lines += [
            "",
            "### El equipo del Free Hit",
            "",
            "**Vale solo para esta fecha: en la siguiente el plantel vuelve al que "
            "tenés hoy**, así que no hay que preocuparse por el banco ni por el precio "
            "de reventa. Por eso gasta lo mínimo en los suplentes.",
            "",
            "| Rol | Pos | Jugador | Equipo | Precio | xP | Rival |",
            "|---|---|---|---|---|---|---|",
        ]
        for rol, equipo in (("Titular", titulares.sort_values("xp_next", ascending=False)),
                            ("Banco", banco)):
            for pl in equipo.itertuples():
                lines.append(
                    f"| {rol} | {pl.position} | {pl.web_name} | {pl.team_name} | "
                    f"£{pl.now_cost}m | {pl.xp_next} | {pl.next_opponent} |"
                )
        capitan = titulares.nlargest(1, "xp_next").iloc[0]
        lines += [
            "",
            f"Costo total £{costo:.1f}m. Capitán: **{capitan.web_name}** "
            f"({capitan.xp_next} xP vs {capitan.next_opponent}).",
            "",
            "En la app: activar Free Hit **antes** de hacer los cambios, y después armar "
            "estos 15. Sin Free Hit activo, los cambios se cobrarían como transferencias "
            "normales.",
        ]

    lines += [
        "",
        "Los tres de arriba valen por **una sola fecha**, **solo se puede jugar uno por fecha** y **no cambian el plantel**: se "
        "activan en la app y nada más. Free Hit es la excepción parcial — rehace el "
        "equipo por esa fecha y vuelve atrás a la siguiente, así que el modelo tampoco "
        "toca `my_team.csv`; **la transferencia libre de esa fecha se pierde**, no se "
        "acumula, igual que con el Wildcard.",
    ]

    if not chip_available("wildcard", current_gw):
        lines += [
            "",
            f"**Wildcard del set {half}: ya jugado.** El de la otra mitad sigue intacto.",
        ]
        return lines

    r = evaluate_wildcard(players)
    lines += [""]
    veredicto = (
        "**SÍ conviene jugarlo**" if r["recommend"]
        else "**todavía no conviene jugarlo**"
    )
    lines += [
        "### Wildcard",
        "",
        f"Con los datos de hoy, {veredicto}.",
        "",
        f"| | xP en {HORIZON_GAMEWEEKS} fechas |",
        "|---|---|",
        f"| Seguir con el Base, haciendo transferencias normales | {r['base_points']} |",
        f"| Jugar el Wildcard ahora | {r['wildcard_points']} |",
        f"| **Ganancia** | **{r['gain']:+.2f}** |",
        f"| Umbral exigido en GW{r['gameweek']} | {r['threshold']} |",
        "",
        "La comparación es contra el Base **evolucionando**, no contra el Base de hoy: "
        "sin el chip igual harías transferencias, y acreditarle al Wildcard lo que esas "
        "transferencias consiguen gratis lo haría ver mucho mejor de lo que es. Los hits "
        "que el Base pagaría en el camino se le descuentan a él (−4 cada uno). El "
        "Wildcard se mide como plantel fijo, sin transferencias posteriores, así que la "
        "ganancia está subestimada a propósito.",
        "",
        f"Presupuesto usado para armarlo: £{r['budget']}m — el valor de venta real de tus "
        "15, no los £100m del arranque.",
        "",
        f"Este es el Wildcard del **set {r['season_half']}** (hay dos, uno por mitad de "
        f"temporada). Faltan **{r['gameweeks_to_expiry']} fechas** para que venza, en "
        f"GW{r['expiry_gameweek']}. El umbral baja en rampa en las últimas 4 fechas del "
        "set: un chip sin usar no se acumula, se pierde, así que cerca del cierre "
        "conviene bajar el estándar de \"momento perfecto\".",
        "",
        "**Ojo al escribir sobre esto:** el horizonte a 4 fechas lo calcula el motor "
        "propio, que la calibración mide como el peor predictor de la tabla. Esta "
        "recomendación descansa sobre la parte más débil del sistema y todavía no tiene "
        "medición propia — la primera llega a mediados de noviembre.",
    ]
    if r["recommend"]:
        squad = r["wildcard_squad"].sort_values(
            ["position", "xp_horizon"], ascending=[True, False]
        )
        lines += [
            "",
            "**El plantel a armar** (esto es lo que el modelo va a aplicar sobre "
            "`my_team.csv` en la ventana del deadline, y lo que tenés que copiar en la "
            "app). Al jugarse el chip, el plan de transferencias de más arriba **queda "
            "sin efecto**: el Wildcard rehace los 15.",
            "",
            "| Pos | Jugador | Equipo | Precio | xP | xP 4GW |",
            "|---|---|---|---|---|---|",
        ]
        for pl in squad.itertuples():
            lines.append(
                f"| {pl.position} | {pl.web_name} | {pl.team_name} | £{pl.now_cost}m | "
                f"{pl.xp_next} | {pl.xp_horizon} |"
            )
        lines.append("")
        lines.append(f"Costo total: £{squad['now_cost'].sum():.1f}m de £{r['budget']}m disponibles.")

    if r["base_log"]:
        lines += ["", "Lo que el Base haría sin el chip:", ""]
        lines += [f"- {line}" for line in r["base_log"]]
    return lines


def _last_gameweek_review() -> list[str]:
    """Repaso de la última fecha cerrada: qué tan bien le pegó el modelo.

    Sale del historial de calibración, que ya cruza predicción contra
    puntos reales. Es material propio para contenido — nadie más publica
    el error de su propio modelo — y obliga a que los posts de repaso
    salgan de datos medidos y no de impresiones.
    """
    history = _load_history()
    complete = history.dropna(subset=["actual_points"])
    if complete.empty:
        return []

    last_gw = int(complete["gameweek"].max())
    gw_data = complete[complete["gameweek"] == last_gw].copy()
    gw_data["error"] = gw_data["actual_points"] - gw_data["xp_predicted"]

    lines = [
        "",
        f"## Repaso de GW{last_gw} (fecha cerrada)",
        "",
        f"Sesgo del modelo: {gw_data['error'].mean():+.2f} pts por jugador "
        f"({'subestimó' if gw_data['error'].mean() > 0 else 'sobrestimó'} en promedio). "
        f"Error absoluto medio: {gw_data['error'].abs().mean():.2f} pts.",
        "",
        "Sesgo por posición (positivo = el modelo se quedó corto):",
        "",
        "| Posición | Sesgo | Jugadores |",
        "|---|---|---|",
    ]
    for position, row in gw_data.groupby("position")["error"].agg(["mean", "count"]).iterrows():
        lines.append(f"| {position} | {row['mean']:+.2f} | {int(row['count'])} |")

    best = gw_data.nlargest(5, "actual_points")
    lines += [
        "",
        f"Mejores puntajes reales de GW{last_gw}:",
        "",
        "| Jugador | Equipo | Pos | Puntos reales | xP previsto |",
        "|---|---|---|---|---|",
    ]
    for p in best.itertuples():
        lines.append(
            f"| {p.web_name} | {p.team_name} | {p.position} | "
            f"{int(p.actual_points)} | {p.xp_predicted} |"
        )

    # El puntaje del propio plantel es lo que se publica en Instagram, y
    # hasta ahora había que sumarlo a mano desde `xp_calibration.csv`,
    # con el riesgo de hacerlo sobre la alineación recomendada de HOY en
    # vez de la que se puso esa fecha. Ver gameweek_lab/lineups.py.
    from gameweek_lab.lineups import SOURCE_REAL, lineup_points

    modelo = lineup_points(last_gw)
    real = lineup_points(last_gw, SOURCE_REAL)
    if modelo:
        lines += ["", f"### Puntaje del equipo en GW{last_gw}", ""]
        if real and real["total"] != modelo["total"]:
            lines += [
                f"- **Tu alineación: {real['total']} puntos** "
                f"(capitán {real['captain']}, {real['captain_points']} por la cinta)",
                f"- La que recomendaba el modelo: {modelo['total']} puntos "
                f"(capitán {modelo['captain']})",
                f"- **Diferencia: {real['total'] - modelo['total']:+d}**",
                "",
                "Esta es la única medición que responde si hacerle caso al modelo da más "
                "puntos. La calibración mide si ordena bien a los jugadores, que es otra "
                "pregunta.",
            ]
        else:
            lines += [
                f"- **{modelo['total']} puntos**, con {modelo['captain']} de capitán "
                f"({modelo['captain_points']} por la cinta).",
            ]
        subs = (real or modelo)["auto_subs"]
        if subs:
            lines.append(
                "- Auto-suplencias que aplicó FPL: "
                + ", ".join(f"{sale} → {entra}" for sale, entra in subs)
            )

    lines += [
        "",
        "**Ojo al usar esto:** el modelo no estima bonus points, así que "
        "subestimar es su sesgo esperado — sobre todo en mediocampistas y "
        "defensores, que son quienes más bonus reciben. Con pocas fechas "
        "acumuladas todavía es un vistazo, no una tendencia.",
    ]
    return lines


def build_briefing(players: pd.DataFrame, squads: pd.DataFrame) -> str:
    """Arma el briefing. `squads` es el DataFrame que produce
    `export_squads_for_tableau` — se reusa en vez de recalcular los
    equipos, para que el briefing no pueda contradecir al CSV.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    gameweek = int(players["next_gameweek"].dropna().mode().iloc[0])

    base_starters, base_bench = _squad_from_export(squads, "Base")
    wildcard_starters, wildcard_bench = _squad_from_export(squads, "Wildcard")

    captains = captaincy_picks(players, top_n=8)
    differentials = top_differentials(players, top_n=8)
    # top_differentials no trae techo/haul; se cruzan acá para no
    # duplicar la lógica de filtrado que ya vive en analysis.py.
    #
    # Se cruza por `id`, NUNCA por `web_name`: el dataset tiene 18 nombres
    # repetidos. Cruzando por nombre, Diego Gómez (MID del Brighton, 6.08
    # de xP) salía dos veces en la tabla de diferenciales, y la segunda
    # fila mostraba su xP con el techo y el haul de Joe Gomez (DEF del
    # Liverpool). No era un duplicado cosmético: era una fila con datos de
    # dos jugadores distintos.
    differentials = differentials.merge(
        players[["id", "xp_ceiling", "haul_probability", "start_rate", "set_piece_duties"]],
        on="id", how="left",
    )

    sections = [
        f"# The Gameweek Lab — Briefing GW{gameweek}",
        "",
        f"Generado automáticamente: {now}. Fuente única para redactar posts — "
        "ya viene filtrado y no hace falta leer los CSVs completos.",
        "",
        "## Equipo Base",
        "",
        "El equipo real, el que se sostiene fecha a fecha con transferencias normales.",
        "",
        _format_squad_table(base_starters, base_bench),
        "",
        "## Equipo Wildcard",
        "",
        "Ejercicio teórico: el mejor equipo posible si se pudiera rearmar todo hoy desde cero. "
        "Gasta lo mínimo en el banco a propósito, así que no es sostenible — sirve de comparación.",
        "",
        _format_squad_table(wildcard_starters, wildcard_bench),
        "",
        "## Mejores opciones de capitanía",
        "",
        "| Jugador | Equipo | Pos | xP | Techo | P(haul) | Propiedad | Rival |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in captains.itertuples():
        sections.append(
            f"| {c.web_name} | {c.team_name} | {c.position} | {c.xp_next} | {_ceiling(c)} | "
            f"{c.haul_probability:.0%} | {c.selected_by_percent}% | {c.next_opponent} |"
        )

    sections += [
        "",
        "## Diferenciales (propiedad ≤ 10%)",
        "",
        "| Jugador | Equipo | Pos | Precio | Propiedad | xP | Techo | P(haul) | Rival |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in differentials.itertuples():
        sections.append(
            f"| {d.web_name} | {d.team_name} | {d.position} | £{d.now_cost}m | "
            f"{d.selected_by_percent}% | {d.xp_next} | {_ceiling(d)} | "
            f"{d.haul_probability:.0%} | {d.next_opponent} |"
        )

    _, _, proposed_log = preview_base_transfers(players)
    sections += _transfer_section(squads, proposed_log)
    sections += _chips_section(players)
    sections += _last_gameweek_review()

    sections += [
        "",
        "## Cómo leer estos números",
        "",
        "- **xP**: puntos esperados del próximo gameweek: `points_per_game × "
        "disponibilidad × dificultad del rival`. Este texto decía que era `ep_next`, "
        "la estimación de FPL; lo fue por unas horas en GW6 y se reemplazó el mismo "
        "día, al descubrir que `ep_next` **es `form`** —coincide exacto en el 93.6% "
        "de los jugadores— y por lo tanto se degenera tras un parate y no mira el "
        "calendario. `points_per_game` es la misma familia de señal pero promediada "
        "sobre toda la temporada. Incluye bonus points, que el motor propio no "
        "modela. **Cuidado:** la disponibilidad sale de `starts` y de las lesiones "
        "reportadas, que FPL llena tarde — chequear la columna de estado antes de "
        "recomendar a un jugador en duda. El motor propio sigue disponible como "
        "`xp_model` en `players_scored.csv`, para comparar.",
        "- **Techo**: percentil 90 — \"en su 10% de mejores partidos saca al menos esto\". "
        "**Sale de un modelo distinto al del xP** (la distribución del motor propio, "
        "`xp_model`), así que los dos no están en la misma escala: sirve para comparar "
        "techos entre jugadores, nunca para restarlo del xP. Cuando la incoherencia es "
        "visible —percentil 90 por debajo del promedio, que es imposible— la celda sale "
        "como \"—\" en vez de publicar un número que se contradice con el de al lado.",
        "- **Para capitanía, ordená por xP y nada más.** La cinta duplica los puntos de "
        "un jugador, así que maximizar puntos totales es exactamente duplicar el mayor "
        "valor esperado: el techo y el P(haul) **no** entran en esa decisión. Importarían "
        "solo si el objetivo fuera escalar en el rank de una liga, aceptando menos puntos "
        "a cambio de más varianza.",
        "- **P(haul)**: probabilidad de hacer 10+ puntos. **Usar el orden, no el "
        "número.** Medido contra GW2, el ranking entre jugadores es correcto pero "
        "el nivel absoluto está subestimado 2-3 veces: sin bonus points en el "
        "cálculo, cuesta más llegar al umbral de 10. Sirve para decir \"X tiene más "
        "chances de explotar que Y\", no para publicar \"X tiene 14% de probabilidad\".",
        f"- **xP 4GW**: puntos esperados acumulados en las próximas {HORIZON_GAMEWEEKS} fechas.",
        "- **Balón parado**: quién patea penales/tiros libres/córners. Es contexto: "
        "el xP **no** lo suma aparte, porque el xG de FPL ya incluye los penales ejecutados.",
        "",
        f"Todos los jugadores listados superan los {MIN_MINUTES_FOR_RANKING} minutos de "
        "**evidencia acumulada** (los de esta temporada más los de la anterior). Ojo con "
        "el matiz al escribir: al arrancar la temporada casi todos esos minutos son del "
        "año pasado — hoy nadie lleva más de "
        f"{int(players['minutes'].max())} minutos jugados en esta temporada, así que "
        "**no** se puede afirmar que alguien \"superó los 900 minutos\".",
        "",
        "Es un filtro deliberado: con muestra chica las tasas por 90 minutos son ruido "
        "(hay jugadores con 1 minuto jugado y el \"mejor xG90 de la liga\"). Esos jugadores "
        "están excluidos de las tablas de arriba, pero **siguen apareciendo en "
        "`players_scored.csv`** con métricas irreales. Regla operativa: rankear siempre "
        "por `xp_next` o `xp_horizon`, nunca por las columnas per-90 del CSV crudo.",
        "",
        "El modelo no estima bonus points (BPS) ni puntos por atajadas, así que "
        "subestima levemente a delanteros y arqueros.",
        "",
    ]
    return "\n".join(sections)


def save_briefing(players: pd.DataFrame, squads: pd.DataFrame) -> str:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    briefing = build_briefing(players, squads)
    BRIEFING_PATH.write_text(briefing, encoding="utf-8")
    print(f"Guardado {BRIEFING_PATH} ({len(briefing) / 1024:.1f} KB)")
    return briefing
