"""Descarga datos reales: REE solar fotovoltaica + Open-Meteo radiación Madrid.

Uso:
    python descargar_datos.py                 # desde 2023-01-01 hasta el último día disponible
    python descargar_datos.py --hasta 2026-09-27
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "data" / "solar_espana.csv"
INICIO = date(2023, 1, 1)

# Las APIs públicas fallan a veces de forma puntual (503, cortes de red): se
# reintenta hasta 5 veces esperando 2, 4, 8... segundos antes de rendirse.
SESION = requests.Session()
SESION.mount("https://", HTTPAdapter(max_retries=Retry(
    total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"], raise_on_status=False)))


def fetch_ree(start: str, end: str) -> pd.DataFrame:
    url = "https://apidatos.ree.es/es/datos/generacion/estructura-generacion"
    params = {"start_date": f"{start}T00:00", "end_date": f"{end}T23:59", "time_trunc": "day"}
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    r = SESION.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    for item in r.json().get("included", []):
        title = item.get("attributes", {}).get("title", "")
        if "fotovoltaica" in title.lower():
            df = pd.DataFrame(item["attributes"]["values"])
            df["fecha"] = (pd.to_datetime(df["datetime"], utc=True)
                           .dt.tz_convert("Europe/Madrid").dt.tz_localize(None).dt.normalize())
            df["solar_gwh"] = df["value"] / 1000.0  # MWh -> GWh
            return df[["fecha", "solar_gwh"]]
    raise ValueError("No se encontró Solar fotovoltaica en la respuesta de REE")


def fetch_meteo(start: str, end: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 40.4168, "longitude": -3.7038,
        "start_date": start, "end_date": end,
        "daily": "shortwave_radiation_sum,temperature_2m_mean",
        "timezone": "Europe/Madrid",
    }
    r = SESION.get(url, params=params, timeout=60)
    r.raise_for_status()
    j = r.json()["daily"]
    return pd.DataFrame({"fecha": pd.to_datetime(j["time"]),
                         "radiacion_MJm2": j["shortwave_radiation_sum"],
                         "temp_media_Madrid": j["temperature_2m_mean"]})


def tramos_anuales(inicio: date, fin: date):
    """REE limita el tamaño de cada consulta: se pide año a año."""
    for anio in range(inicio.year, fin.year + 1):
        desde = max(inicio, date(anio, 1, 1))
        hasta = min(fin, date(anio, 12, 31))
        yield desde.isoformat(), hasta.isoformat()


def no_retrocede(nuevo: pd.DataFrame, archivo: Path, hasta: date) -> None:
    """Si una API devuelve menos días que los que ya hay guardados (un corte o una
    respuesta incompleta), se para antes de perder datos que ya se tenían. Pedir
    a propósito un `--hasta` anterior sí está permitido."""
    if not archivo.exists():
        return
    antes = pd.read_csv(archivo, parse_dates=["fecha"]).fecha
    limite = min(antes.max(), pd.Timestamp(hasta))
    if nuevo.fecha.min() > antes.min() or nuevo.fecha.max() < limite:
        raise ValueError(f"La descarga cubre del {nuevo.fecha.min().date()} al {nuevo.fecha.max().date()}, "
                         f"menos que lo guardado ({antes.min().date()} a {antes.max().date()})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hasta", type=date.fromisoformat, default=date.today() - timedelta(days=1))
    args = parser.parse_args()

    try:
        solar = pd.concat([fetch_ree(s, e) for s, e in tramos_anuales(INICIO, args.hasta)], ignore_index=True)
        met = fetch_meteo(INICIO.isoformat(), args.hasta.isoformat())
    except requests.RequestException as exc:
        raise SystemExit(f"Error descargando datos: {exc}") from exc

    # El archivo de Open-Meteo va unos días por detrás: los días sin meteo se quedan fuera.
    df = (pd.merge(solar, met, on="fecha", how="inner")
          .dropna().drop_duplicates("fecha").sort_values("fecha"))
    try:
        no_retrocede(df, OUT, args.hasta)
    except ValueError as exc:
        raise SystemExit(f"{exc}. No se sobrescribe {OUT.name}.") from exc
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Guardado {OUT}: {len(df)} días, del {df.fecha.min().date()} al {df.fecha.max().date()}")


if __name__ == "__main__":
    main()
