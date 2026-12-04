import requests
from smolagents import tool


_WEATHER_DESCRIPTIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snowfall",
    73: "moderate snowfall",
    75: "heavy snowfall",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


@tool
def get_current_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: City name, optionally followed by a country, such as "Paris, France".
    """
    city = city.strip()
    if not city:
        raise ValueError("City must not be empty.")

    geocoding_response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=10,
    )
    geocoding_response.raise_for_status()
    locations = geocoding_response.json().get("results", [])
    if not locations:
        return f"No location found for {city!r}."

    location = locations[0]
    weather_response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "precipitation,weather_code,wind_speed_10m"
            ),
            "timezone": "auto",
        },
        timeout=10,
    )
    weather_response.raise_for_status()
    weather_data = weather_response.json()
    current = weather_data["current"]
    units = weather_data["current_units"]
    weather_code = current["weather_code"]
    condition = _WEATHER_DESCRIPTIONS.get(
        weather_code, f"unknown conditions (weather code {weather_code})"
    )
    country = location.get("country")
    location_name = f"{location['name']}, {country}" if country else location["name"]

    return (
        f"Current weather in {location_name} at {current['time']}: {condition}. "
        f"Temperature: {current['temperature_2m']} {units['temperature_2m']}; "
        f"feels like: {current['apparent_temperature']} "
        f"{units['apparent_temperature']}; "
        f"humidity: {current['relative_humidity_2m']}"
        f"{units['relative_humidity_2m']}; "
        f"wind: {current['wind_speed_10m']} {units['wind_speed_10m']}; "
        f"precipitation: {current['precipitation']} {units['precipitation']}."
    )
