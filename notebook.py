# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "folium>=0.17", "geopandas>=1.0", "marimo>=0.26", "matplotlib", "numba>=0.61", "numpy",
#     "osmnx>=2.0", "pandas", "rasterio>=1.4", "scipy", "shapely>=2.0",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Safer ways to school")

with app.setup(hide_code=True):
    import io
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import osmnx as ox
    import pandas as pd

    import route_maps as maps
    import school_routes as sr

    ox.settings.cache_folder = str(Path(__file__).parent / "cache")

    def stack(*items):
        """One under the other, leaving out what does not apply."""
        return mo.vstack([i for i in items if i is not None])

    def show(folium_map, height=540):
        return mo.iframe(folium_map.get_root().render(), height=f"{height}px")

    def table(data, **options):
        return mo.ui.table(data, selection=None, show_data_types=False, show_column_summaries=False, **options)


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Safer ways to school, anywhere

    Choose a city, or only some of its parishes. This notebook then answers three questions:

    1. **How many people near each school have a safe and direct route?**
    2. **What is the best route from a street to a school**, and what is dangerous on it?
    3. **Which streets should change first**, starting with small and cheap tests?

    It uses open data and the same rules as the Setúbal website. You can change every rule in part 2.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1. Choose a place
    """)
    return


@app.cell(hide_code=True)
def _():
    args = mo.cli_args()
    place_form = mo.ui.text(value=args.get("place") or "Setúbal, Portugal", label="City, town or municipality, with its country", full_width=True).form(submit_button_label="Find this place")
    place_form
    return args, place_form


@app.cell(hide_code=True)
def _(args, place_form):
    try:
        boundary = sr.find_place(place_form.value or args.get("place") or "Setúbal, Portugal")
        parts = sr.parts_of(boundary)
        _problem = None
    except ValueError as _error:
        _problem = mo.callout(mo.md(str(_error)), kind="warn")
    mo.stop(_problem is not None, _problem)

    WHOLE = "The whole place"
    _levels = {
        f"{len(_g)} smaller areas, such as {_g.name.iloc[0]} (map level {_level})": _level
        for _level, _g in sorted(parts.groupby("level"), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 99)
    }
    _wanted = [a.strip() for a in (args.get("areas") or "").split(";") if a.strip()]
    _start = next((label for label, level in _levels.items() if _wanted and set(_wanted) <= set(parts.name[parts.level == level])), WHOLE)
    level_picker = mo.ui.dropdown({WHOLE: None, **_levels}, value=_start, label="How much of it?")
    mo.vstack([mo.md(f"Found: **{boundary.display_name.iloc[0]}**"), level_picker])
    return boundary, level_picker, parts


@app.cell(hide_code=True)
def _(args, level_picker, parts):
    _names = list(parts.name[parts.level == level_picker.value]) if level_picker.value else []
    _wanted = [a.strip() for a in (args.get("areas") or "").split(";")]
    part_picker = mo.ui.multiselect(_names, value=[n for n in _wanted if n in _names], label="Parishes, districts or neighbourhoods (one or more)", full_width=True)
    part_picker if _names else None
    return (part_picker,)


@app.cell(hide_code=True)
def _(boundary, level_picker, part_picker, parts):
    mo.stop(level_picker.value is not None and not part_picker.value, mo.md("Choose at least one area from the list."))
    if level_picker.value:
        _chosen = parts[(parts.level == level_picker.value) & parts.name.isin(part_picker.value)]
        area, area_name = _chosen.geometry.union_all(), ", ".join(part_picker.value)
    else:
        area, area_name = boundary.geometry.iloc[0], boundary.display_name.iloc[0].split(",")[0]
    country = boundary.country.iloc[0]
    km2 = boundary.set_geometry([area]).to_crs(boundary.estimate_utm_crs()).area.iloc[0] / 1e6
    mo.vstack([mo.md(f"**{area_name}**, {km2:,.0f} km²"), show(maps.outline_map(area), 360)])
    return area, area_name, country, km2


@app.cell(hide_code=True)
def _(args, country, km2):
    _town, _outside, _motorway, _living = sr.LEGAL.get(country, sr.LEGAL["Portugal"])
    options = mo.ui.dictionary({
        "modes": mo.ui.multiselect({"On foot": "walk", "By bike": "bike"}, value=["On foot"] if args.get("modes") == "walk" else ["On foot", "By bike"], label="Ways to travel"),
        "tags": mo.ui.multiselect({"Schools": "school", "Kindergartens": "kindergarten", "Colleges": "college", "Universities": "university"}, value=["Schools"], label="Kinds of school"),
        "skip": mo.ui.text(placeholder="Academia, Centro", label="Leave out schools with these words in the name (separate with commas)", full_width=True),
        "own": mo.ui.file(filetypes=[".csv"], kind="button", label="Use my own list of schools (CSV with name, lat, lon)"),
        "town": mo.ui.number(10, 150, value=_town, label="General speed limit in town (km/h)"),
        "outside": mo.ui.number(10, 150, value=_outside, label="General speed limit outside towns (km/h)"),
        "motorway": mo.ui.number(10, 150, value=_motorway, label="General speed limit on motorways (km/h)"),
        "living": mo.ui.number(5, 50, value=_living, label="Limit on shared, living streets (km/h)"),
        "server": mo.ui.dropdown(sr.SERVERS, value="Main server", label="Download streets from"),
    })
    run_button = mo.ui.run_button(label="Calculate", kind="success")
    _o = options.elements
    stack(
        mo.hstack([_o["modes"], _o["tags"]], justify="start"),
        mo.accordion({
            "Speed limits where the map has none": mo.vstack([
                mo.md("These are the usual limits for this country. Please check them." if country in sr.LEGAL else f"**We have no limits for {country}, so these are Portugal's. Please correct them.**"),
                _o["town"], _o["outside"], _o["motorway"], _o["living"],
            ]),
            "Which schools, and the download server": mo.vstack([_o["skip"], _o["own"], _o["server"]]),
        }),
        mo.callout(mo.md(f"This area has {km2:,.0f} km². The download may be slow or fail. Try some of its parishes first."), kind="warn") if km2 > 400 else None,
        run_button,
        mo.md("The first time, a place has to be downloaded, which can take a few minutes. After that it is kept on your computer."),
    )
    return options, run_button


@app.cell(hide_code=True)
def _(area, args, options, run_button):
    mo.stop(not (run_button.value or args.get("run") is not None), mo.callout(mo.md("Press **Calculate** to see the results. Press it again after changing anything in part 1."), kind="info"))
    mo.stop(not options.value["modes"] or not options.value["tags"], mo.callout(mo.md("Choose at least one way to travel and one kind of school."), kind="warn"))
    _v, _problem = options.value, None
    sr.use_server(_v["server"])
    try:
        _own = None
        if _v["own"]:
            _own = pd.read_csv(io.BytesIO(_v["own"][0].contents))
            if not {"name", "lat", "lon"} <= set(_own):
                raise ValueError("Your list of schools needs three columns: name, lat and lon.")
        with mo.status.spinner(title="Preparing this place", remove_on_exit=True) as _spinner:
            place = sr.load_place(area, (_v["town"], _v["outside"], _v["motorway"], _v["living"]), [m for m in ("walk", "bike") if m in _v["modes"]], _v["tags"], _own, [w.strip() for w in _v["skip"].split(",") if w.strip()], lambda text: _spinner.update(subtitle=text))
    except ValueError as _error:
        _problem = mo.callout(mo.md(str(_error)), kind="warn")
    mo.stop(_problem is not None, _problem)
    _first = place[place["modes"][0]]
    mo.callout(mo.md(f"Ready: **{len(place['schools'])} schools** and about **{_first['people'].sum():,.0f} residents** in this area. Compare the residents with an official number: a large difference means the population map is poor here."), kind="success")
    return (place,)


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2. Choose the rules

    The starting values are the ones on the Setúbal website. Results below change as soon as you move something, without downloading again.

    Nobody measured car speeds here. We **estimate** them from the speed limit, the kind of street and its width.
    """)
    return


@app.cell(hide_code=True)
def _():
    rule_inputs = mo.ui.dictionary({
        "small_typical": mo.ui.slider(15, 45, value=32, show_value=True, label="Typical car speed on small streets in town (km/h)"),
        "within_limit": mo.ui.slider(0.3, 0.95, step=0.01, value=0.76, show_value=True, label="Share of drivers within the limit on main streets"),
        "spread": mo.ui.slider(4, 14, value=8, show_value=True, label="How much speeds vary on one street (km/h)"),
        "width_effect": mo.ui.slider(0, 6, value=3, show_value=True, label="Faster on streets 10 m wider than usual (km/h)"),
        "percentile": mo.ui.slider(50, 95, step=5, value=85, show_value=True, label="Judge a street by the speed that this many cars in 100 do not exceed"),
        "safe_small": mo.ui.slider(15, 50, value=35, show_value=True, label="Small streets are safe up to (km/h)"),
        "safe_main": mo.ui.slider(15, 50, value=31, show_value=True, label="Main streets are safe up to (km/h)"),
        "safe_crossing": mo.ui.slider(15, 50, value=33, show_value=True, label="Main streets can be crossed without help up to (km/h)"),
        "need_lights": mo.ui.switch(value=True, label="Faster streets need traffic lights to cross (off: a marked crossing is enough)"),
        "crossing_near": mo.ui.slider(10, 60, step=5, value=30, show_value=True, label="A crossing this close counts (m)"),
        "pavements_clear": mo.ui.switch(value=False, label="Pavements on small streets are free of parked cars"),
        "excused": mo.ui.slider(5, 50, step=5, value=25, show_value=True, label="Metres allowed on a fast street, to get across it or leave home"),
        "max_detour": mo.ui.slider(0, 0.5, step=0.05, value=0.10, show_value=True, label="A safe route may take longer than the quickest by less than (0.1 = 10%)"),
        "min_people": mo.ui.slider(0, 1000, step=50, value=200, show_value=True, label="No percentage for schools with fewer people nearby than"),
        "walk_kmh": mo.ui.slider(3, 6, step=0.25, value=4.5, show_value=True, label="Walking speed on the flat (km/h)"),
        "bike_kmh": mo.ui.slider(8, 20, value=15, show_value=True, label="Cycling speed on the flat (km/h)"),
    })
    time_inputs = mo.ui.dictionary({
        "walk": mo.ui.range_slider(5, 25, value=[10, 20], show_value=True, label="Two walking times to compare (minutes)"),
        "bike": mo.ui.range_slider(5, 40, step=5, value=[15, 30], show_value=True, label="Two cycling times to compare (minutes)"),
        "around": mo.ui.switch(value=False, label="Also count people living just outside the area (useful for a single parish)"),
    })
    _r, _t = rule_inputs.elements, time_inputs.elements
    _show = lambda *names: mo.vstack([_r[n] for n in names])
    mo.accordion({
        "Car speeds": _show("percentile", "small_typical", "within_limit", "spread", "width_effect"),
        "What counts as safe": _show("safe_small", "safe_main", "safe_crossing", "need_lights", "crossing_near", "pavements_clear", "excused"),
        "Trips": mo.vstack([_t["walk"], _t["bike"], _r["max_detour"], _r["walk_kmh"], _r["bike_kmh"]]),
        "Who counts": mo.vstack([_t["around"], _r["min_people"]]),
    }, multiple=True)
    return rule_inputs, time_inputs


@app.cell(hide_code=True)
def _(place, rule_inputs, time_inputs):
    rules = sr.Rules(**rule_inputs.value)
    nets = {m: sr.Network(place[m], rules) for m in place["modes"]}
    people = {m: place[m]["people_around" if time_inputs.value["around"] else "people"] for m in nets}
    limits = {m: sorted({int(v) for v in time_inputs.value[m]}) for m in nets}
    limits = {m: v if len(v) == 2 else [v[0], v[0] + 5] for m, v in limits.items()}
    HOW = {"walk": "on foot", "bike": "by bike"}
    mo.md(f"""
    With these rules, a small street in town counts as **{rules.small_typical + rules.above:.0f} km/h** at the usual width, and a main street with a limit of 50 as **{50 - rules.gap + rules.above:.0f} km/h**.
    """)
    return HOW, limits, nets, people, rules


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3. Which schools have safe routes?

    A route counts if it is safe **there and back** and direct. Direct means it takes less than 10% longer than the quickest one (you can change this in part 2), because people rarely take a detour to be safe.
    We do not know where pupils live, so every resident stands in for a possible pupil.
    """)
    return


@app.cell(hide_code=True)
def _(HOW, limits, nets, people, place):
    tables = {m: sr.summary(net, place["schools"], people[m], limits[m]) for m, net in nets.items()}

    def _headline(mode):
        lines = []
        for limit in limits[mode]:
            share = tables[mode][f"share_{limit}"].dropna()
            near, safe = tables[mode][f"near_{limit}"].sum(), tables[mode][f"safe_{limit}"].sum()
            if share.empty or not near:
                lines.append(f"- **Up to {limit} minutes {HOW[mode]}:** no school has enough people nearby.")
                continue
            lines.append(f"- **Up to {limit} minutes {HOW[mode]}:** {(share >= 0.5).sum()} of {len(share)} schools have a safe route for at least half of the people nearby. Across all schools, {safe / near:.0%} of the people nearby have one.")
        return "\n".join(lines)

    mo.md("\n".join(_headline(m) for m in nets))
    return (tables,)


@app.cell(hide_code=True)
def _(HOW, limits, nets, place, tables):
    schools_table = pd.DataFrame({"School": place["schools"].school})
    for _m in nets:
        for _l in limits[_m]:
            schools_table[f"People within {_l} min {HOW[_m]}"] = tables[_m][f"near_{_l}"].round().astype(int)
            schools_table[f"Of those, with a safe route ({_l} min {HOW[_m]})"] = tables[_m][f"share_{_l}"]
    _percent = {c: "{:.0%}".format for c in schools_table.columns if c.startswith("Of those")}
    mo.vstack([
        table(schools_table, page_size=15, format_mapping={c: (lambda v, f=f: "too few people" if pd.isna(v) else f(v)) for c, f in _percent.items()}, show_download=True),
        mo.md("Schools are in alphabetical order. Click a column title to sort by it."),
    ])
    return


@app.cell(hide_code=True)
def _(HOW, limits, nets, place, tables):
    _m = next(iter(nets))
    _l = limits[_m][0]
    mo.vstack([
        mo.md(f"**People with a safe route to each school, up to {_l} minutes {HOW[_m]}.** Click a school for its numbers."),
        mo.Html(maps.legend((maps.SAFE, "solid", "Half or more"), ("#6d9be6", "solid", "10% to 49%"), ("#c3d5f3", "solid", "Under 10%"), ("#9aa3b0", "solid", "Too few people nearby"))),
        show(maps.schools_map(place, tables[_m], _l, HOW[_m])),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 4. Look at one school
    """)
    return


@app.cell(hide_code=True)
def _(limits, nets, place, tables):
    _m = next(iter(nets))
    _busiest = place["schools"].school.iloc[int(tables[_m][f"near_{limits[_m][0]}"].argmax())]
    school_picker = mo.ui.dropdown(list(place["schools"].school), value=_busiest, label="School", searchable=True, full_width=True)
    mode_picker = mo.ui.radio({{"walk": "On foot", "bike": "By bike"}[m]: m for m in nets}, value={"walk": "On foot", "bike": "By bike"}[_m], inline=True, label="Travelling")
    mo.vstack([school_picker, mode_picker])
    return mode_picker, school_picker


@app.cell(hide_code=True)
def _(HOW, limits, mode_picker, nets, place, school_picker):
    school = next(s for s in place["schools"].itertuples() if s.school == school_picker.value)
    _mode = mode_picker.value
    _short, _long = limits[_mode]
    _map, _any = maps.area_map(place, nets[_mode], school, limits[_mode])
    mo.vstack([
        mo.md(f"### Where a safe route starts, {HOW[_mode]}"),
        mo.md("From the coloured streets there is a safe and direct route to this school and back." if _any else "**No street near this school has a safe and direct route there and back.**"),
        mo.Html(maps.legend((maps.SAFE, "solid", f"Up to {_short} minutes"), (maps.SAFE_LONG, "solid", f"Up to {_long} minutes"), (maps.INK, "dotted", "Where the routes reach the school grounds"))),
        show(_map),
    ])
    return (school,)


@app.cell(hide_code=True)
def _(place):
    start_picker = mo.ui.dropdown(place["starts"], label="Starting street", searchable=True, full_width=True, allow_select_none=True)
    start_point = mo.ui.text(label="Or exact coordinates (latitude, longitude)", placeholder="38.5244, -8.8882")
    extra_minutes = mo.ui.slider(0, 15, value=5, show_value=True, label="Extra minutes you would accept for a fully safe route")
    mo.vstack([
        mo.md("### A route to this school\n\nThe route is calculated on your computer. Only the map background is loaded from the internet. A street starts from its middle."),
        start_picker, start_point, extra_minutes,
    ])
    return extra_minutes, start_picker, start_point


@app.cell(hide_code=True)
def _(extra_minutes, mode_picker, nets, place, school, start_picker, start_point, works):
    import geopandas as _gpd

    _net, _xy, _message = nets[mode_picker.value], start_picker.value, None
    if start_point.value.strip():
        try:
            _lat, _lon = (float(v) for v in start_point.value.split(","))
            _p = _gpd.GeoSeries(_gpd.points_from_xy([_lon], [_lat]), crs=4326).to_crs(place["crs"]).iloc[0]
            _xy = (_p.x, _p.y)
        except ValueError:
            _message = "Write the coordinates as latitude, longitude. For example: 38.5244, -8.8882"
    mo.stop(_message or not _xy, mo.md(_message or "Choose a starting street to see the route."))
    _home = _net.nearest(*_xy)
    mo.stop(((_net.x[_home] - _xy[0]) ** 2 + (_net.y[_home] - _xy[1]) ** 2) ** 0.5 > 500, mo.md("That point is more than 500 m from any street we loaded. Choose one inside the area."))
    _plan = _net.plan(_home, getattr(school, f"{_net.mode}_ends"), extra_minutes.value)
    mo.stop(_plan["verdict"] == "unreachable", mo.md("There is no way to reach this school from there on the streets we loaded."))

    _route, _minutes = _plan["route"], lambda r: f"{max(round(r['minutes']), 1)} min"
    _longer = _route["minutes"] - _plan["quickest"]["minutes"]
    if _plan["verdict"] == "safe":
        _text = f"### There is a safe route: {_minutes(_route)}\n\n" + ("It is also the quickest." if _longer < 0.05 else f"It takes {'less than a minute' if _longer < 1 else f'{_longer:.0f} min'} longer than the quickest route.")
    else:
        _why = f"A safe route exists, but it takes {_minutes(_plan['safe'])}, more than the extra time you chose." if _plan["verdict"] == "far" else "There is no safe route from here."
        _count = len(_plan["hazards"])
        _text = f"### {_why}\n\nThis is the least dangerous route that is not a real detour: **{_minutes(_route)}**, with {_count} dangerous {'place' if _count == 1 else 'places'}. Click the red parts, or read them below."

    _cards = {}
    for _i, _h in enumerate(_plan["hazards"], 1):
        _level = _h["level"] if _h["type"] == "crossing" else None
        _title = f"{_i}. {'Crossing ' if _level is not None else ''}{_net.name(_h['edge'])}" + (f" ({_h['metres']:.0f} m)" if _level is None else "")
        _cards[_title] = mo.Html(sr.describe_part(_net, sr.part_of_street(_net, _h["edge"]), works, crossing=_level))
    stack(
        mo.md(_text),
        mo.Html(maps.legend((maps.SAFE, "solid", "Route"), (maps.DANGER, "solid", "Dangerous part or crossing"), ("#6b7687", "dashed", "Quickest route, if different"))),
        show(maps.route_map(place, _net, _plan, school, works)),
        mo.accordion(_cards) if _cards else None,
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 5. What to change first

    A family only gains a safe route when **every** dangerous part between home and school is fixed. So the works grow outwards from each school,
    each time choosing the streets that give most people a fully safe route per metre. Each street goes through three phases:
    **test** with cones, **improve** with paint and planters, and only then **build**.
    """)
    return


@app.cell(hide_code=True)
def _():
    works_inputs = mo.ui.dictionary({
        "minutes": mo.ui.slider(5, 20, value=10, show_value=True, label="Look at people up to this many minutes away on foot"),
        "first": mo.ui.slider(100, 1000, step=50, value=300, show_value=True, label="First step: metres of street per school"),
        "second": mo.ui.slider(200, 3000, step=100, value=1000, show_value=True, label="First and second step together: metres of street per school"),
        "crossing_as": mo.ui.slider(10, 100, step=10, value=30, show_value=True, label="Changing one crossing counts as this many metres"),
        "up_to": mo.ui.slider(40, 80, step=5, value=60, show_value=True, label="Faster roads need a separate path, not paint (km/h)"),
    })
    mo.accordion({"How much can change": mo.vstack(list(works_inputs.elements.values()))})
    return (works_inputs,)


@app.cell(hide_code=True)
def _(works_inputs):
    works = sr.Works(**{**works_inputs.value, "second": max(works_inputs.value["first"], works_inputs.value["second"])})
    return (works,)


@app.cell(hide_code=True)
def _(nets, people, place, rules, works):
    mo.stop("walk" not in nets, mo.md("This part is only for walking. Add **On foot** in part 1."))
    plans = []
    for _school in mo.status.progress_bar(list(place["schools"].itertuples()), title="Planning works around each school", remove_on_exit=True):
        _plan = sr.school_plan(place, rules, works, _school, people["walk"])
        if _plan:
            plans.append(_plan)
    mo.stop(not plans, mo.md("No school has enough people nearby. Lower the minimum in part 2, under **Who counts**."))
    _total = lambda k: sum(p[k] for p in plans) / sum(p["near"] for p in plans)
    mo.md(f"""
    Of every 100 people up to {works.minutes} minutes from a school on foot, this many have a safe and direct route:

    | Now, without changes | After the first step | After the second step | If only main streets change |
    |---|---|---|---|
    | {100 * _total("now"):.0f} | {100 * _total("with_first"):.0f} | {100 * _total("with_second"):.0f} | {100 * _total("only_main"):.0f} |

    This assumes that the works bring speeds down to the safe level. **Measure speeds before and after** to find out.
    """)
    return (plans,)


@app.cell(hide_code=True)
def _(plans):
    works_table = pd.DataFrame([{
        "School": p["school"], "People nearby": round(p["near"]), "Have a safe route now": p["now"] / p["near"], "Would have one after the first step": p["with_first"] / p["near"],
        "People who gain a safe route": round(p["with_first"] - p["now"]), "Metres of street to change first": round(p["first_metres"]),
        "Streets to change first": ", ".join(sorted({p["net"].name(e if k == "e" else p["net"].fast_street[e]) for k, e in p["first"]}, key=sr.sort_key)),
    } for p in plans]).sort_values("People who gain a safe route", ascending=False).reset_index(drop=True)
    _percent = {c: "{:.0%}".format for c in ("Have a safe route now", "Would have one after the first step")}
    mo.vstack([mo.md("### Schools where the first step helps most people"), table(works_table, page_size=10, format_mapping=_percent, wrapped_columns=["Streets to change first"])])
    return (works_table,)


@app.cell(hide_code=True)
def _(plans):
    _streets, _crossings = sr.busiest(plans, "e"), sr.busiest(plans, "n")
    _show = lambda t: table(t.assign(People=t.People.round().astype(int)).drop(columns=["ids", "level"]).head(10))
    _now = _crossings.level.map({1: "Marked crossing, no traffic lights", 2: "No crossing on the map"})
    mo.vstack([
        mo.md("### Main streets on most routes to school\n\nThese need larger works, so prepare them early. **People** is how many use the street on their quickest walk to a school."),
        _show(_streets),
        mo.md("### Crossings on most routes to school"),
        _show(_crossings.assign(**{"What is there now": _now})),
    ])
    return


@app.cell(hide_code=True)
def _(plans, works_table):
    plan_picker = mo.ui.dropdown(sorted((p["school"] for p in plans), key=sr.sort_key), value=works_table.School.iloc[0], label="School", searchable=True, full_width=True)
    mo.vstack([mo.md("### The plan for one school"), plan_picker])
    return (plan_picker,)


@app.cell(hide_code=True)
def _(place, plan_picker, plans, works):
    _plan = next(p for p in plans if p["school"] == plan_picker.value)
    _school = next(s for s in place["schools"].itertuples() if s.school == _plan["school"])
    _of = lambda k: f"**{_plan[k] / _plan['near']:.0%}**"
    mo.vstack([
        mo.md(f"People up to {works.minutes} minutes away with a safe route: {_of('now')} now, {_of('with_first')} after the first step ({_plan['first_metres']:.0f} m) and {_of('with_second')} after the second ({_plan['second_metres']:.0f} m in total)."),
        mo.md("**Click any coloured line or dot** to see what to change in that part of the street."),
        mo.Html(maps.legend((maps.SAFE, "solid", "First step"), (maps.SAFE, "dotted", "Second step"), (maps.DANGER, "solid", "Main streets: prepare larger works"), (maps.SAFE, "solid 2px", "Thin line: connects the changes, no works needed"), (maps.INK, "dotted", "Way into the school"))),
        show(maps.works_map(place, _plan, _school, works)),
    ])
    return


@app.cell(hide_code=True)
def _(area_name, place, plans, works_table):
    _file = "".join(c if c.isalnum() else "-" for c in area_name)[:40]
    mo.hstack([
        mo.download(works_table.to_csv(index=False).encode("utf-8-sig"), f"{_file}-schools.csv", label="Schools and first steps (CSV)"),
        mo.download(lambda: maps.works_file(place, plans), f"{_file}-works.geojson", label="All suggested works (GeoJSON, for QGIS)"),
    ], justify="start")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 6. Before you use these results

    - **Speeds are estimates.** They come from limits, street types and widths. The starting values rely on studies from Portugal and the UK, so adjust them for other countries.
    - **The map may be incomplete.** Missing crossings, traffic lights or limits on OpenStreetMap change the results. Check the most important ones on site, and add what is missing.
    - **The population is modelled**, not counted. Residents stand in for pupils, and a person near two schools counts for both.
    - **There is no crash data.** We measure how dangerous a street looks, not where people were hurt.
    - **Suggestions are a starting point** for a site visit, not a design. Bus routes, emergency access and who manages each road must be checked.

    **Sources.** Streets, schools and buildings: © OpenStreetMap contributors (ODbL). Terrain: Copernicus GLO-30. Population: Meta and CIESIN.
    Street design: [Global Street Design Guide](https://globaldesigningcities.org/publication/global-street-design-guide/) and
    [Designing Streets for Kids](https://globaldesigningcities.org/publication/designing-streets-for-kids/) (GDCI).
    Risk of death by speed: [Hussain et al. 2019](https://pubmed.ncbi.nlm.nih.gov/31176144/).
    """)
    return


if __name__ == "__main__":
    app.run()
