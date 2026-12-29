"""Checks that need no downloads."""

import numpy as np
import pytest
import shapely

import route_maps as maps
import school_routes as sr


@pytest.mark.parametrize("tag,limit", [("50", 50), ("30 mph", 48), ("20 mph", 32), (["70", "50"], 50), ("PT:urban", None), (np.nan, None)])
def test_speed_limits(tag, limit):
    got = sr.posted_limit(tag)
    assert got == limit if limit else np.isnan(got)


def test_alphabetical_order_ignores_accents_and_reads_numbers():
    assert sorted(["Zona", "Escola n.º 10", "Évora", "Escola n.º 2"], key=sr.sort_key) == ["Escola n.º 2", "Escola n.º 10", "Évora", "Zona"]


def test_stricter_rules_never_help(website):
    place, _ = website
    people = place["walk"]["people"]
    total = lambda rules: sr.summary(sr.Network(place["walk"], rules), place["schools"], people, (10,)).safe_10.sum()
    usual = total(sr.Rules())
    assert total(sr.Rules(percentile=50)) > usual
    assert total(sr.Rules(safe_small=45)) > usual
    assert total(sr.Rules(need_lights=False)) >= usual
    assert total(sr.Rules(pavements_clear=True)) >= usual


def test_safe_area_has_no_loose_pieces(website):
    place, _ = website
    net = sr.Network(place["walk"])
    for school in list(place["schools"].itertuples())[::3]:
        (short, long), links, doors = sr.safe_area(net, school.walk_ends, (10, 20))
        assert short.difference(long).area < 1
        if long.is_empty:
            continue
        ways_in = shapely.union_all([shapely.LineString([(net.x[n], net.y[n]), (school.x, school.y)]) for n in doors])
        assert len(shapely.get_parts(shapely.union_all([long.buffer(1), links.buffer(1), ways_in.buffer(1)]))) == 1, school.school


def test_works_are_joined_to_the_school(website):
    place, _ = website
    for school in list(place["schools"].itertuples())[::5]:
        plan = sr.school_plan(place, sr.Rules(), sr.Works(), school, place["walk"]["people"])
        if not plan:
            continue
        net, chosen = plan["net"], plan["first"] | plan["second"] | plan["joins"]
        shapes = [net.line(i) if k == "e" else shapely.Point(net.x[i], net.y[i]) for k, i in chosen]
        ways_in = [shapely.LineString([(net.x[n], net.y[n]), (school.x, school.y)]) for n in plan["doors"]]
        assert len(shapely.get_parts(shapely.union_all([s.buffer(2) for s in shapes + ways_in]))) <= 1, school.school
        assert plan["first_metres"] <= 300 and plan["second_metres"] <= 1000


def test_routes_and_their_explanations(website):
    place, _ = website
    seen, rng = set(), np.random.default_rng(1)
    for mode in ("walk", "bike"):
        net = sr.Network(place[mode])
        for school in list(place["schools"].itertuples())[::6]:
            near = np.flatnonzero((np.hypot(net.x - school.x, net.y - school.y) < 1200) & (np.diff(net.first) > 0))
            for home in rng.choice(near, 6):
                plan = net.plan(int(home), getattr(school, f"{mode}_ends"), 5)
                seen.add(plan["verdict"])
                if plan["verdict"] == "unreachable":
                    continue
                assert plan["route"]["minutes"] >= plan["quickest"]["minutes"] - 1e-9
                assert plan["verdict"] == "safe" or plan["hazards"]
                for h in plan["hazards"]:
                    text = sr.describe_part(net, sr.part_of_street(net, h["edge"]), crossing=h.get("level"))
                    assert "nan" not in text and "None" not in text
    assert {"safe", "none"} <= seen


def test_every_map_draws(website):
    place, _ = website
    place = {**place, "crs": "EPSG:32629"}
    net, school = sr.Network(place["walk"]), next(s for s in place["schools"].itertuples() if "Afonso Costa" in s.school)
    plan = sr.school_plan(place, sr.Rules(), sr.Works(), school, place["walk"]["people"])
    home = int(net.nearest(school.x + 600, school.y + 300))
    pages = [maps.works_map(place, plan, school, sr.Works()), maps.area_map(place, net, school, (10, 20))[0], maps.route_map(place, net, net.plan(home, school.walk_ends, 5), school, sr.Works())]
    for page in pages:
        assert "nan" not in page.get_root().render().lower().split("<body>")[1][:20000]
    assert b"FeatureCollection" in maps.works_file(place, [plan])
