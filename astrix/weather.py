"""Weather from Open-Meteo: free, no key, and faster and more exact than a web search."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx
from loguru import logger

from astrix.config import settings

_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_places: dict[str, "Place | None"] = {}
_client: httpx.AsyncClient | None = None

# WMO weather interpretation codes, as Open-Meteo reports them.
_CONDITIONS = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 66: "freezing rain", 67: "freezing rain", 71: "light snow",
    73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with heavy hail",
}


@dataclass(frozen=True)
class Place:
    name: str
    region: str
    country: str
    latitude: float
    longitude: float


def condition(code: int | None) -> str:
    return _CONDITIONS.get(int(code), "unsettled weather") if code is not None else "unknown"


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=6)  # reused: skips TLS setup on later calls
    return _client


async def geocode(name: str) -> Place | None:
    key = name.strip().lower()
    if key not in _places:
        response = await _http().get(_GEOCODE_URL, params={"name": name, "count": 1})
        response.raise_for_status()
        rows = response.json().get("results") or []
        _places[key] = (
            Place(rows[0]["name"], rows[0].get("admin1", ""), rows[0].get("country", ""),
                  rows[0]["latitude"], rows[0]["longitude"])
            if rows else None
        )
    return _places[key]


async def forecast(place: Place) -> dict:
    response = await _http().get(_FORECAST_URL, params={
        "latitude": place.latitude,
        "longitude": place.longitude,
        "timezone": "auto",
        "forecast_days": 3,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "precipitation,weather_code,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,"
                 "precipitation_probability_max,weather_code",
    })
    response.raise_for_status()
    return response.json()


def weather_note(place: Place, data: dict) -> str:
    now = data.get("current", {})
    daily = data.get("daily", {})
    where = ", ".join(part for part in (place.name, place.region, place.country) if part)
    lines = [
        f"WEATHER for {where} (Open-Meteo, live). Right now: {condition(now.get('weather_code'))}, "
        f"{now.get('temperature_2m')}°C (feels like {now.get('apparent_temperature')}°C), "
        f"humidity {now.get('relative_humidity_2m')}%, wind {now.get('wind_speed_10m')} km/h, "
        f"precipitation {now.get('precipitation')} mm."
    ]
    for index, label in enumerate(("Today", "Tomorrow", "Day after")):
        try:
            lines.append(
                f"{label}: {condition(daily['weather_code'][index])}, "
                f"{daily['temperature_2m_min'][index]}–{daily['temperature_2m_max'][index]}°C, "
                f"{daily['precipitation_probability_max'][index]}% chance of rain."
            )
        except (KeyError, IndexError, TypeError):
            break
    lines.append("Answer just what was asked, rounding numbers the way people speak.")
    return "\n".join(lines)


async def weather_for(place_name: str) -> str | None:
    """A note for the LLM, or None if the place is unknown or the service is unreachable."""
    name = place_name.strip()
    if not name or name.lower() in {"here", "home", "my city", "current location"}:
        from astrix import user_settings

        name = user_settings.home_city()
    if not name:
        return (
            "WEATHER: the user did not say where, and no home city is set. "
            "Ask which city they mean."
        )
    try:
        place = await geocode(name)
        if place is None:
            return f"WEATHER: no place called '{name}' was found. Ask the user to say it again."
        return weather_note(place, await asyncio.wait_for(forecast(place), timeout=6))
    except Exception as error:
        logger.warning(f"Weather lookup failed for {name!r}: {error}")
        return None
