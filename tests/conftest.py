import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture(scope="session")
def website():
    """The Setúbal website's streets, in the shape load_place() returns, plus the results it publishes."""
    raw = json.loads(gzip.decompress((Path(__file__).parent / "setubal_website.json.gz").read_bytes()))
    names = {}
    place = {"modes": ("walk", "bike")}
    for mode in place["modes"]:
        x, y, h, level = np.array(raw["nodes"][mode], float).T
        rows = []
        for a, b, m, kind, limit, wider, flags, street, width, mid in raw["edges"][mode]:
            line = np.array([[x[a], y[a]], *np.reshape(mid, (-1, 2)), [x[b], y[b]]], float)
            rows.append([a, b, m, kind, limit, wider / 10, flags, None if street < 0 else names.setdefault(street, f"street {street}"), np.nan if width is None else width, line])
        people = np.zeros(len(x))
        for node, n in raw["residents"][mode]:
            people[node] = n
        place[mode] = {"mode": mode, "x": x, "y": y, "height": h / 10, "to_light": np.where(level == 0, 0, np.inf), "to_marked": np.where(level <= 1, 0, np.inf), "edges": rows, "people": people, "people_around": people}
    place["schools"] = pd.DataFrame([{"school": f"{n} [{i}]", "x": sx, "y": sy, "near": "", "walk_ends": np.array(w), "bike_ends": np.array(b)} for i, (n, sx, sy, w, b) in enumerate(raw["schools"])])
    place["city"] = shapely.box(-1e6, -1e6, 1e6, 1e6)
    return place, raw
