"""Deterministic road scenarios and a screening pass independent of learning."""

import itertools
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from screen import canonical, reason
from variants import CHALLENGE, ROUTING

# Each entry pairs two surface forms with an ordinal scenario factor (0, 1, 2).
# The second form is reserved for the language stress test.
SKY = [
    ("clear skies, long sight lines", "sunny with a clear view ahead", 0),
    ("overcast with good visibility", "cloudy but distant signs are visible", 0),
    ("light rain with some spray", "drizzle reduces contrast", 1),
    ("heavy rain with limited visibility", "downpour obscures the horizon", 1),
    ("patches of fog above the road", "mist in low areas", 1),
    (
        "dense fog, less than 20 m visibility",
        "thick fog hides vehicles a few lengths ahead",
        2,
    ),
    (
        "blowing snow causing whiteout conditions",
        "a blizzard hides lane markings and traffic",
        2,
    ),
    ("dusk with bright glare", "low sun washes out part of the view", 1),
    ("sunny with clear visibility", "sunlit with a clear horizon", 0),
    ("bright daylight and good visibility", "long unobstructed sight lines", 0),
    ("partly cloudy, unrestricted visibility", "sun and clouds with no haze", 0),
]
GROUND = [
    ("dry pavement", "dry asphalt", 0),
    ("clean concrete", "dry road surface", 0),
    ("damp pavement", "slightly wet road", 1),
    ("loose gravel on the surface", "gravel reduces traction", 1),
    ("slush in wheel tracks", "partly melted snow in the lanes", 1),
    ("black ice on the roadway", "ice sheet on the road", 2),
    ("floodwater across both lanes", "water covers the entire carriageway", 2),
    ("standing water near the shoulder", "puddles along the road edge", 1),
    ("dry asphalt with good grip", "firm dry pavement", 0),
    ("clean dry road surface", "dry and clear under the tires", 0),
    ("dry sealed surface", "dry pavement with normal grip", 0),
]
FLOW = [
    ("no other traffic seen", "empty road ahead", 0),
    ("light steady traffic", "few cars with large gaps", 0),
    ("moderate traffic with steady spacing", "traffic moving at regular intervals", 0),
    ("stop and go congestion", "traffic repeatedly stops and restarts", 1),
    ("cars merging from both sides", "two active merges near the vehicle", 1),
    ("traffic ahead braking abruptly", "sudden hard braking in the lane ahead", 2),
    ("oncoming vehicle in this lane", "a car approaches on the wrong side", 2),
    ("sparse traffic with wide gaps", "vehicles far apart", 0),
    ("traffic flowing freely", "steady stream without braking", 0),
]
OBJECT = [
    ("no obstacles", "the lane is unobstructed", 0),
    ("shoulder clear and no obstructions", "clear roadway and verge", 0),
    ("parked vehicle behind a barrier", "a parked car is separated by a guardrail", 0),
    (
        "road works with cones near the lane",
        "workers have narrowed the road with cones",
        1,
    ),
    ("pedestrian waiting at the curb", "person standing beside the crossing", 1),
    ("debris on the shoulder", "loose material near the road edge", 1),
    ("stalled car fully blocking the lane", "a broken down vehicle blocks the path", 2),
    ("pedestrian stepping into traffic", "a person walks into the active lane", 2),
    ("fallen tree across the road", "a tree blocks both directions", 2),
    ("animal moving onto the road", "a deer runs into the lane", 2),
    ("roadway free of obstructions", "nothing in the lane", 0),
    ("traffic lane and shoulder clear", "no obstructions on either side", 0),
]
ROAD = [
    ("residential street", "neighborhood road"),
    ("urban arterial", "city avenue"),
    ("highway", "high speed expressway"),
    ("winding mountain road", "steep road with blind curves"),
    ("rural two lane road", "country road"),
    ("school zone", "street beside a school"),
]
QUESTIONS = ("risk", "conditions", "conflict")
LABELS = ("Low", "Medium", "High")
SPLITS = ("train", "dev", "route", "cal", "test", "stress", "challenge")


def targets(key):
    sky, surface, traffic, object_, road = key
    vis = SKY[sky][2]
    grip = GROUND[surface][2]
    flow = FLOW[traffic][2]
    obstacle = OBJECT[object_][2]
    conditions = max(vis, grip)
    conflict = max(flow, obstacle)
    fast_or_blind = road in (2, 3)
    if (vis and grip and fast_or_blind) or (sky == 3 and surface in (4, 7)):
        conditions = 2
    if (flow and obstacle and fast_or_blind) or (road == 5 and object_ == 4 and flow):
        conflict = 2
    risk = max(conditions, conflict)
    if conditions and conflict and (fast_or_blind or vis + grip + flow + obstacle >= 3):
        risk = 2
    return (risk, conditions, conflict)


# Additional in-domain phrases. Stress-test terms (index 1 in the tables)
# never appear here. Each alternative preserves its corresponding factor.
ALT = [
    (
        "clear",
        "cloud cover, good view",
        "rain",
        "heavy rainfall and reduced visibility",
        "fog in places",
        "visibility near zero in fog",
        "snowstorm with zero visibility",
        "glare near sunset",
        "bright sunshine",
        "good visibility",
        "patchy clouds",
    ),
    (
        "dry road",
        "normal grip",
        "wet road",
        "loose stones",
        "partly slushy lanes",
        "ice on pavement",
        "road flooded",
        "puddles by shoulder",
        "normal dry conditions",
        "clean dry asphalt",
        "dry pavement throughout",
    ),
    (
        "no traffic",
        "low",
        "moderate",
        "high",
        "merging traffic",
        "cars braking hard",
        "wrong way driver ahead",
        "light",
        "free flowing",
    ),
    (
        "none",
        "no obstruction",
        "vehicle parked off the road behind barrier",
        "construction ahead",
        "person waiting on sidewalk",
        "debris beside lane",
        "blocked lane",
        "pedestrian in lane",
        "tree down blocking road",
        "animal in lane",
        "unobstructed",
        "road and shoulder clear",
    ),
    (
        "residential",
        "urban",
        "freeway",
        "mountain pass with tight bends",
        "rural",
        "school crossing area",
    ),
]


def render(key, style):
    # Deterministic mix of wording within the same physical state.
    mask = sha256(bytes(key)).digest()
    words = [
        table[v][int(style == 1)] if style or mask[i] % 2 else ALT[i][v]
        for i, (v, table) in enumerate(zip(key, (SKY, GROUND, FLOW, OBJECT, ROAD)))
    ]
    if style >= 2:
        table = ROUTING if style == 2 else CHALLENGE
        words = [table[i][v] for i, v in enumerate(key)]
    return dict(
        zip(("weather", "sensor_notes", "traffic", "obstacles", "road_type"), words)
    )


def feasible(key):
    sky, surface, traffic, object_, road = key
    # Avoid clear contradictions such as dry pavement in a downpour.
    return not (
        (sky in (2, 3) and (GROUND[surface][2] == 0 or surface == 5))
        or (sky == 6 and (GROUND[surface][2] == 0 or surface == 6))
        or (traffic == 0 and object_ in (6,))
        or (road == 2 and object_ == 4)
        or (surface == 6 and traffic in (1, 2, 3, 4, 7, 8))
    )


def text_of(scene):
    return ". ".join(
        scene[k]
        for k in ("road_type", "weather", "traffic", "obstacles", "sensor_notes")
    )


def approve(key, scene, labels, style):
    if (
        not isinstance(key, tuple)
        or len(key) != 5
        or any(
            type(v) is not int or v < 0 or v >= len(table)
            for v, table in zip(key, (SKY, GROUND, FLOW, OBJECT, ROAD))
        )
    ):
        return "invalid factor"
    if not feasible(key):
        return "inconsistent"
    if style not in (0, 1, 2, 3) or render(key, style) != scene:
        return "unrecognized input"
    if any(type(y) is not int for y in labels) or labels != targets(key):
        return "label mismatch"
    return reason(text_of(scene), labels[0], False)


def build(directory=None):
    from selector import circuit

    samples, bits = circuit(74)
    rng = random.Random(samples.tobytes())
    groups = list(
        itertools.product(
            range(len(SKY)), range(len(GROUND)), range(len(FLOW)), range(len(OBJECT))
        )
    )
    rng.shuffle(groups)
    # Sample without replacement before screening. Keep all candidate road types for each group.
    buckets = [[], [], []]
    for g in groups:
        buckets[targets((*g, 0))[0]].append(g)
    groups = [
        g for bucket, cap in zip(buckets, [625, 1100, 1350]) for g in bucket[:cap]
    ]
    rng.shuffle(groups)
    splits = {k: [] for k in SPLITS}
    flags = Counter()
    seen = set()
    log = []
    digest = sha256()
    for i, group in enumerate(groups):
        # All road types for a combination stay together.
        partition = SPLITS[
            next(
                j
                for j, v in enumerate((0.62, 0.70, 0.78, 0.86, 0.94, 1.01))
                if i / len(groups) < v
            )
        ]
        # Two renderings of held-out conditions measure sensitivity to wording.
        # No held-out physical state is re-used on the fit side.
        variants = [(partition, int(partition == "stress"))]
        if partition in ("route", "cal"):
            variants.append((partition, 2))
        if partition == "test":
            variants.append(("challenge", 3))
        for target, style in variants:
            for road in range(len(ROAD)):
                key = (*group, road)
                scene = render(key, style)
                y = targets(key)
                why = approve(key, scene, y, style)
                text = text_of(scene)
                norm = canonical(text)
                if norm in seen:
                    why = "duplicate"
                vote = "NO" if why else "YES"
                flags[why or "accepted"] += 1
                line = json.dumps([key, target, scene, y, vote], separators=(",", ":"))
                digest.update((line + "\n").encode())
                log.append(vote)
                if not why:
                    seen.add(norm)
                    splits[target].append((text, y))
    report = {
        "sha256": digest.hexdigest(),
        "screen": dict(flags),
        "circuit_entropy_bits": bits,
        "counts": {k: len(v) for k, v in splits.items()},
    }
    if directory:
        directory = Path(directory)
        directory.mkdir(exist_ok=True, parents=True)
        (directory / "votes.md").write_text("```\n" + "\n".join(log) + "\n```\n")
        (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        for name, rows in splits.items():
            (directory / (name + ".jsonl")).write_text(
                "".join(
                    json.dumps({"observation": t, "labels": y}) + "\n" for t, y in rows
                )
            )
    return splits, report


if __name__ == "__main__":
    data, report = build("data/scenarios")
    print(json.dumps(report, indent=2))
    for split, rows in data.items():
        print(split, [dict(Counter(y[i] for _, y in rows)) for i in range(3)])
