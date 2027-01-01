"""Construct a location-specific set of synthetic initial conditions.

Only the GeoNames points and optional airport readings are imported. Settlement
density is a directional proxy, not a road network or observed traffic.
"""

import csv
import gzip
import io
import math
from functools import cache

import numpy as np

import grid_priors
import grid_spec as spec
import places


@cache
def settlements():
    with gzip.open(
        io.BytesIO(places.checked("places.csv.gz", places.PLACE_SHA)),
        "rt",
        encoding="utf-8",
    ) as stream:
        rows = np.array(
            [(float(r[4]), float(r[5]), int(r[6])) for r in csv.reader(stream)]
        )
    rows.setflags(write=False)
    return rows


def geography(place):
    """Project nearby settlement centres to the tangent plane, wrapping longitude."""
    lat, lon, pop = settlements().T
    y, x = np.radians([place.lat, place.lon])
    candidate = np.abs(lat - place.lat) < 0.35
    a, b = np.radians(lat[candidate]), np.radians(lon[candidate]) - x
    east = 6371.0 * np.cos(a) * np.sin(b)
    north = 6371.0 * (np.cos(y) * np.sin(a) - np.sin(y) * np.cos(a) * np.cos(b))
    front = np.sin(a) * np.sin(y) + np.cos(y) * np.cos(a) * np.cos(b) > 0
    within = front & (np.hypot(east, north) <= 35)
    offsets = np.stack([east[within], north[within]], axis=1)
    count = len(offsets)
    if not count:
        return np.zeros(spec.SITES), 0
    dist = np.linalg.norm(offsets, axis=1)
    # Point density near each site, plus the projected direction of outlying towns.
    edge = offsets * np.minimum(1, 5 / np.maximum(1, dist))[:, None]
    amplitude = np.sqrt(pop[candidate][within] / 100000.0) * np.exp(-dist / 15)
    kernel = np.exp(-np.square(spec.XY[:, None] - edge[None, :]).sum(2) / (2 * 1.65**2))
    return 1 - np.exp(-(kernel @ amplitude) / 6), count


def illumination(place, now):
    """Approximate solar elevation, used for simulation only."""
    from datetime import UTC

    utc = now.astimezone(UTC)
    day = utc.timetuple().tm_yday
    declination = math.radians(23.44) * math.sin(2 * math.pi * (day - 81) / 365.25)
    hour = math.radians(15 * (utc.hour + utc.minute / 60 - 12) + place.lon)
    lat = math.radians(place.lat)
    sine = math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(
        declination
    ) * math.cos(hour)
    return float(np.clip((0.15 - sine) / 0.30, 0, 1))


def prepare(place, now, stations, coupling=spec.DEFAULT_COUPLING):
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Time zone required")
    local, clock, city, peak, night, cold = grid_priors.factors(place, now)
    density, count = geography(place)
    darkness = illumination(place, now)
    exposure = np.tile(grid_priors.prior(night, cold), (spec.SITES, 1)) * 0.35
    for report in stations:
        distance = np.linalg.norm(
            spec.XY - [report["east_km"], report["north_km"]], axis=1
        )
        influence = np.exp(-distance / 25 - report["age_min"] / 80)
        exposure += influence[:, None] * grid_priors.from_station(report)
    exposure /= exposure.sum(1, keepdims=True)
    grip = exposure @ [0.0, 0.30, 0.12, 0.70, 1.0, 0.60, 0.30]
    sight = exposure @ [0.0, 0.22, 0.53, 0.10, 0.02, 0.8, 1.0]
    sight += 0.28 * darkness * (1 - sight)
    # The same nearest-neighbour initialization goes to both branches. Only
    # Llama's attention can transmit messages across distant graph edges.
    initial = grid_priors.state(city, peak, night, float(1 - exposure[:, 0].mean()))
    radius = np.linalg.norm(spec.XY, axis=1) / math.sqrt(32)
    mass = grid_priors.walk(initial, 1.5 * radius + 0.65 * density + 0.75 * grip, 0)
    approach = np.sqrt(mass / mass.max())
    inflow = (
        0.09
        + 0.19 * city
        + 0.36 * peak
        + 0.22 * density
        + 0.12 * approach
        - 0.10 * night
        - 0.10 * radius
    )
    queue = 0.09 + 0.47 * inflow + 0.17 * approach + 0.11 * density - 0.08 * radius
    cells = np.column_stack((queue, inflow, grip, sight))
    data = spec.validate(
        {
            "schema": spec.SCHEMA,
            "name": spec.clean_name(place.name),
            "lat": round(place.lat, 5),
            "lon": round(place.lon, 5),
            "at": local.isoformat(timespec="minutes"),
            "coupling": coupling,
            "cells": np.clip(cells, 0, 1).round(6).tolist(),
        }
    )
    return data, {
        "mass": mass.round(9).tolist(),
        "clock": clock,
        "settlements_within_35km": count,
        "index_sha256": places.PLACE_SHA,
        "channel_order": list(spec.CHANNELS),
        "initial_conditions": "SIMULATED",
        "settlements": "IMPORTED",
        "location": "IMPORTED",
        "solar_darkness": darkness,
        "grid_width": spec.SIDE,
        "spacing_km": 1,
        "modes": 16,
        "local_time": data["at"],
        "coupling": coupling,
    }
