"""Alineaciones por fecha, y cuántos puntos hicieron de verdad.

Por qué existe: el XI, el capitán y el orden del banco se recalculaban en
cada corrida y **no se guardaban en ninguna parte**. Para saber a quién
había recomendado capitanear en GW14 hubo que ir a buscar el briefing al
historial de git — funcionó por suerte, porque si ninguna corrida hubiera
caído dentro de la ventana no habría quedado registro.

Y faltaba la medición que más importa del proyecto: **si hacerle caso al
modelo da más puntos**. Llevábamos cuatro meses midiendo si ordena bien a
los jugadores (`calibration.py`) y nada midiendo eso. Acá se guardan dos
alineaciones por fecha —la que recomendó el modelo y la que se puso de
verdad, cuando difieren— y se comparan contra los puntos reales.

El conteo aplica las reglas de FPL, no una suma simple: la cinta duplica,
y un titular que jugó 0 minutos lo reemplaza el primer suplente válido
(ver `_first_valid_sub` en squad_builder). Sin las auto-suplencias el
total no coincide con el que muestra la app.
"""

import pandas as pd

from gameweek_lab.build_dataset import get_deadline_for_gameweek
from gameweek_lab.config import DATA_PROCESSED_DIR
from gameweek_lab.squad_builder import _first_valid_sub

LINEUPS_PATH = DATA_PROCESSED_DIR / "lineups.csv"
LINEUP_COLUMNS = [
    "gameweek", "source", "player_id", "web_name", "position",
    "role", "bench_order", "is_captain", "is_vice",
]
# "modelo" es lo que recomendó; "real" lo que se puso en la app cuando no
# se replicó. Si no hay fila "real" para una fecha, se asume que se
# replicó la del modelo.
SOURCE_MODEL = "modelo"
SOURCE_REAL = "real"


def _load_lineups() -> pd.DataFrame:
    if LINEUPS_PATH.exists():
        return pd.read_csv(LINEUPS_PATH)
    return pd.DataFrame(columns=LINEUP_COLUMNS)


def _save_lineups(lineups: pd.DataFrame) -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    lineups.to_csv(LINEUPS_PATH, index=False)


def _rows(gameweek: int, source: str, starters: pd.DataFrame, bench: pd.DataFrame):
    captain = starters.nlargest(1, "xp_next")["id"].iloc[0] if "xp_next" in starters else None
    vice = (
        starters.nlargest(2, "xp_next")["id"].iloc[1]
        if "xp_next" in starters and len(starters) > 1
        else None
    )
    out = []
    for frame, role in ((starters, "Titular"), (bench, "Banco")):
        for order, row in enumerate(frame.itertuples(), start=1):
            out.append({
                "gameweek": gameweek,
                "source": source,
                "player_id": row.id,
                "web_name": row.web_name,
                "position": row.position,
                "role": role,
                "bench_order": order if role == "Banco" else 0,
                "is_captain": bool(row.id == captain),
                "is_vice": bool(row.id == vice),
            })
    return out


def record_model_lineup(gameweek: int, starters: pd.DataFrame, bench: pd.DataFrame) -> str:
    """Graba la alineación recomendada, refrescándola en cada corrida
    hasta que pase el deadline. Mismo criterio que `snapshot_predictions`:
    lo que importa conservar es la última recomendación **previa** al
    deadline, que es la que se iba a replicar.
    """
    lineups = _load_lineups()
    ya = (lineups["gameweek"] == gameweek) & (lineups["source"] == SOURCE_MODEL)

    if ya.any():
        deadline = get_deadline_for_gameweek(gameweek)
        if deadline is not None:
            from datetime import datetime, timezone

            if datetime.now(timezone.utc) > deadline:
                return f"GW{gameweek}: el deadline pasó — la alineación queda como estaba."
        lineups = lineups[~ya]

    nuevas = pd.DataFrame(_rows(gameweek, SOURCE_MODEL, starters, bench))
    _save_lineups(pd.concat([lineups, nuevas], ignore_index=True))
    return f"GW{gameweek}: alineación del modelo grabada ({len(nuevas)} jugadores)."


def set_real_lineup(
    gameweek: int, bench_names: list[str], captain: str, vice: str, squad: pd.DataFrame
) -> str:
    """Graba la alineación que se puso de verdad, cuando difiere de la
    recomendada. Los 4 del banco y la cinta definen el resto: el XI es
    todo lo que no está en el banco.
    """
    faltan = [n for n in [*bench_names, captain, vice] if n not in set(squad["web_name"])]
    if faltan:
        raise ValueError(f"No están en el plantel: {', '.join(faltan)}")
    if len(bench_names) != 4:
        raise ValueError(f"El banco son 4 jugadores, recibí {len(bench_names)}.")

    bench = squad[squad["web_name"].isin(bench_names)].copy()
    # Se respeta el orden en que vinieron, que es el que importa para las
    # auto-suplencias.
    bench["__orden"] = bench["web_name"].map({n: i for i, n in enumerate(bench_names)})
    bench = bench.sort_values("__orden").drop(columns="__orden")
    starters = squad[~squad["web_name"].isin(bench_names)].copy()

    ids = dict(zip(squad["web_name"], squad["id"]))
    filas = _rows(gameweek, SOURCE_REAL, starters.assign(xp_next=0), bench.assign(xp_next=0))
    for fila in filas:
        fila["is_captain"] = fila["player_id"] == ids[captain]
        fila["is_vice"] = fila["player_id"] == ids[vice]

    lineups = _load_lineups()
    ya = (lineups["gameweek"] == gameweek) & (lineups["source"] == SOURCE_REAL)
    _save_lineups(pd.concat([lineups[~ya], pd.DataFrame(filas)], ignore_index=True))
    return f"GW{gameweek}: alineación real grabada (capitán {captain}, banco {', '.join(bench_names)})."


def _live_results(gameweek: int):
    """Puntos y minutos de **todos** los jugadores en esa fecha.

    Sale del endpoint de la fecha y no del historial de calibración, que
    solo graba a los jugadores con `status == "a"` al momento del
    snapshot. Un jugador del plantel que estuviera con bandera no figura
    ahí, y usar ese historial daba un total silenciosamente incompleto —
    pasó al validar GW13: faltaba un titular y el total salía 32 cuando
    no era.

    Se lee del JSON crudo ya descargado si está; si no, se baja. Solo
    devuelve algo si la fecha tiene resultados: una fecha en curso da
    puntos parciales, así que se exige que todos sus partidos hayan
    terminado.
    """
    import json

    from gameweek_lab.calibration import _completed_gameweeks
    from gameweek_lab.config import DATA_RAW_DIR

    if gameweek not in _completed_gameweeks():
        return None, None

    cache = DATA_RAW_DIR / f"event-{gameweek}-live.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
    else:
        from gameweek_lab.fetch import fetch_event_live

        data = fetch_event_live(gameweek)

    elementos = data.get("elements") or []
    if not elementos:
        return None, None
    return (
        {e["id"]: e["stats"]["total_points"] for e in elementos},
        {e["id"]: e["stats"]["minutes"] for e in elementos},
    )


def lineup_points(gameweek: int, source: str = SOURCE_MODEL) -> dict | None:
    """Puntos reales que hizo esa alineación en esa fecha, con las reglas
    de FPL aplicadas: cinta doble y auto-suplencias.

    Devuelve `None` si la fecha no tiene puntos reales cargados todavía o
    si no hay alineación grabada para esa fuente.
    """
    lineups = _load_lineups()
    filas = lineups[(lineups["gameweek"] == gameweek) & (lineups["source"] == source)]
    if filas.empty:
        return None

    puntos, minutos = _live_results(gameweek)
    if puntos is None:
        return None

    titulares = filas[filas["role"] == "Titular"].copy()
    banco = filas[filas["role"] == "Banco"].sort_values("bench_order").copy()
    for frame in (titulares, banco):
        frame["id"] = frame["player_id"]

    # Auto-suplencias: un titular con 0 minutos lo reemplaza el primer
    # suplente válido que SI jugó. Se recorre el banco en orden, igual que
    # FPL, y cada suplente se usa una sola vez.
    usados, entraron, salieron = set(), [], []
    for titular in titulares.itertuples():
        if minutos.get(titular.player_id, 0) and minutos.get(titular.player_id, 0) > 0:
            continue
        disponibles = banco[
            ~banco["player_id"].isin(usados)
            & banco["player_id"].map(lambda i: (minutos.get(i) or 0) > 0)
        ]
        nombre = _first_valid_sub(titular, titulares, disponibles)
        if nombre is None:
            continue
        fila = disponibles[disponibles["web_name"] == nombre].iloc[0]
        usados.add(fila["player_id"])
        entraron.append(nombre)
        salieron.append(titular.web_name)

    jugaron = [t for t in titulares.itertuples() if t.web_name not in salieron]
    total = sum(puntos.get(t.player_id, 0) for t in jugaron)
    total += sum(
        puntos.get(banco[banco["web_name"] == n]["player_id"].iloc[0], 0) for n in entraron
    )

    # La cinta: si el capitán no jugó, la hereda el vice.
    capitan = filas[filas["is_captain"]]
    vice = filas[filas["is_vice"]]
    lleva_cinta = None
    if not capitan.empty:
        cid = capitan["player_id"].iloc[0]
        if (minutos.get(cid) or 0) > 0 or vice.empty:
            lleva_cinta = cid
        else:
            lleva_cinta = vice["player_id"].iloc[0]
    extra = puntos.get(lleva_cinta, 0) if lleva_cinta is not None else 0

    nombre_cinta = filas[filas["player_id"] == lleva_cinta]["web_name"]
    return {
        "gameweek": gameweek,
        "source": source,
        "total": int(total + extra),
        "captain": nombre_cinta.iloc[0] if len(nombre_cinta) else None,
        "captain_points": int(extra),
        "auto_subs": list(zip(salieron, entraron)),
    }
