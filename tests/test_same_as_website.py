"""The Python rules must give the numbers the Setúbal website publishes, from the same streets."""

import numpy as np
import pytest

import school_routes as sr

# The website rounds 8.2915 km/h to 8.2912; use exactly its number so that only the method is compared
RULES = sr.Rules(percentile=100 * sr.NormalDist().cdf(1.0364))


@pytest.mark.parametrize("mode,limits", [("walk", (10, 20)), ("bike", (15, 30))])
def test_every_school(website, mode, limits):
    place, raw = website
    table = sr.summary(sr.Network(place[mode], RULES), place["schools"], place[mode]["people"], limits)
    for k, limit in enumerate(limits):
        near = np.array([r[mode]["reach"][k] for r in raw["summary"]])
        safe = np.array([r[mode]["covered"][k] for r in raw["summary"]])
        assert np.abs(table[f"near_{limit}"] - near).max() <= 1
        assert np.abs(table[f"safe_{limit}"] - safe).max() <= 1


def test_works_around_each_school(website):
    # One school needs exactly 300 m. JavaScript's decimals add up to a hair more, so the website left that option out.
    works = sr.Works(first=299.99)
    place, raw = website
    schools = list(place["schools"].itertuples())
    for p in raw["plans"]:
        plan = sr.school_plan(place, RULES, works, schools[p["school"]], place["walk"]["people"])
        got = [plan[k] for k in ("near", "now", "with_first", "first_metres", "with_second", "second_metres", "only_main")]
        want = [p[k] for k in ("near", "before", "first", "first_metres", "second", "second_metres", "big")]
        assert np.abs(np.subtract(got, want)).max() <= 1.5, plan["school"]
