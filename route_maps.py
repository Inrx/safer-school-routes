"""Folium maps for the notebook. Every coloured street can be clicked."""

import folium
import geopandas as gpd
import numpy as np
import shapely

import school_routes as sr

SAFE, SAFE_LONG, DANGER, INK, SECOND = "#2563c9", "#9dbdf0", "#c62f3b", "#1b2536", "#7a4fc4"


def legend(*items):
    """A line of coloured samples: (colour, style, text)."""
    sample = lambda c, s: f"<span style='display:inline-block;width:22px;border-top:{s if '2px' in s else s + ' 4px'} {c};vertical-align:middle;margin-right:6px'></span>"
    return "<div style='font:14px sans-serif;margin:4px 0'>" + "".join(f"<span style='margin-right:18px'>{sample(c, s)}{t}</span>" for c, s, t in items) + "</div>"


class Map:
    def __init__(self, place):
        self.crs, self.shapes = place["crs"], []
        self.map = folium.Map(tiles="OpenStreetMap")

    def lonlat(self, shapes):
        return gpd.GeoSeries(list(shapes), crs=self.crs).to_crs(4326)

    def add(self, shape, popup=None, focus=True, **style):
        if shape is None or shape.is_empty:
            return
        if focus:
            self.shapes.append(shape)
        layer = folium.GeoJson(self.lonlat([shape]).__geo_interface__, style_function=lambda _: style, highlight_function=(lambda _: {"weight": style.get("weight", 3) + 5, "color": INK}) if popup else None)
        if popup:
            layer.add_child(folium.Popup(popup, max_width=380))
        layer.add_to(self.map)

    def dot(self, x, y, popup=None, tooltip=None, color=SAFE, radius=8, focus=True):
        point = shapely.Point(x, y)
        if focus:
            self.shapes.append(point)
        at = self.lonlat([point]).iloc[0]
        folium.CircleMarker((at.y, at.x), radius=radius, color="white", weight=2, fill=True, fill_color=color, fill_opacity=1, popup=folium.Popup(popup, max_width=380) if popup else None, tooltip=tooltip).add_to(self.map)

    def school(self, school):
        self.shapes.append(shapely.Point(school.x, school.y))
        at = self.lonlat([shapely.Point(school.x, school.y)]).iloc[0]
        folium.Marker((at.y, at.x), tooltip=school.school, icon=folium.Icon(color="black", icon="graduation-cap", prefix="fa")).add_to(self.map)

    def show(self):
        if self.shapes:
            west, south, east, north = self.lonlat(self.shapes).total_bounds
            self.map.fit_bounds([[south, west], [north, east]], padding=(20, 20))
        return self.map


def outline_map(place_shape):
    """The chosen area, before anything is downloaded."""
    west, south, east, north = place_shape.bounds
    m = folium.Map(tiles="OpenStreetMap")
    folium.GeoJson(gpd.GeoSeries([place_shape], crs=4326).__geo_interface__, style_function=lambda _: {"color": SAFE, "weight": 3, "fillOpacity": 0.12}).add_to(m)
    m.fit_bounds([[south, west], [north, east]])
    return m


def schools_map(place, table, limit, how):
    m = Map(place)
    shades = [(0.5, SAFE), (0.1, "#6d9be6"), (-1, "#c3d5f3")]
    for school, row in zip(place["schools"].itertuples(), table.itertuples()):
        share, near = getattr(row, f"share_{limit}"), getattr(row, f"near_{limit}")
        color = "#9aa3b0" if np.isnan(share) else next(c for low, c in shades if share >= low)
        text = "too few people nearby for a percentage" if np.isnan(share) else f"{share:.0%} of {near:,.0f} people within {limit} minutes {how} have a safe route"
        m.dot(school.x, school.y, f"<b>{sr.escape(school.school)}</b><br>{text}", sr.escape(school.school), color, 9)
    return m.show()


def area_map(place, net, school, limits):
    ends = getattr(school, f"{net.mode}_ends")
    areas, links, doors = sr.safe_area(net, ends, sorted(limits))
    m = Map(place)
    for area, color in ((areas[1], SAFE_LONG), (areas[0], SAFE)):
        m.add(area, color=color, weight=1, fillColor=color, fillOpacity=0.5)
    m.add(links, color=SAFE, weight=3)
    for n in doors:
        m.add(shapely.LineString([(net.x[n], net.y[n]), (school.x, school.y)]), color=INK, weight=2, dashArray="2 6")
    m.school(school)
    return m.show(), any(not a.is_empty for a in areas)


def route_map(place, net, plan, school, works):
    route, m = plan["route"], Map(place)
    if plan["quickest"]["steps"] != route["steps"]:
        m.add(shapely.union_all([net.line(s["edge"]) for s in plan["quickest"]["steps"]]), color="#6b7687", weight=4, dashArray="4 7")
    m.add(shapely.union_all([net.line(s["edge"]) for s in route["steps"]]), color=SAFE, weight=6)
    for number, h in enumerate(plan["hazards"], 1):
        crossing = h["level"] if h["type"] == "crossing" else None
        part = sr.part_of_street(net, h["edge"])
        text = sr.describe_part(net, part, works, crossing=crossing)
        if crossing is None:
            m.add(shapely.union_all([net.line(e) for e in h["edges"]]), text, color=DANGER, weight=7)
        else:
            m.dot(net.x[h["nodes"][0]], net.y[h["nodes"][0]], text, f"Danger {number}", DANGER, 10)
    m.dot(net.x[route["from"]], net.y[route["from"]], tooltip="Start", color=INK, radius=8)
    m.school(school)
    return m.show()


def works_map(place, plan, school, works):
    """The works around one school, joined to it, with suggestions for each part of a street."""
    net, m = plan["net"], Map(place)
    passing = plan["passing"]
    if plan["joins"]:
        m.add(shapely.union_all([net.line(e) for _, e in plan["joins"]]), "<div style='font:13px sans-serif'><b>No works needed here</b><br>It only shows how the changes connect to the school.</div>", color=SAFE, weight=2)
    for n in plan["doors"]:
        m.add(shapely.LineString([(net.x[n], net.y[n]), (school.x, school.y)]), color=INK, weight=2, dashArray="2 6")
    groups = ((plan["main"], DANGER, None, "Main street: prepare larger works.", False), (plan["second"], SAFE, "3 8", "Second step.", True), (plan["first"], SAFE, None, "First step.", True))
    for ids, color, dash, heading, focus in groups:
        for kind, e in sorted(ids):
            if kind == "e":
                text = sr.describe_part(net, sr.part_of_street(net, e), works, passing.get((kind, e), 0), heading=heading)
                m.add(net.line(e), text, focus=focus, color=color, weight=6, **({"dashArray": dash} if dash else {}))
    for kind, n in sorted(plan["first"] | plan["second"]):
        if kind == "n":
            text = sr.describe_part(net, sr.part_of_street(net, int(net.fast_street[n])), works, passing.get((kind, n), 0), crossing=int(net.cross[n]))
            m.dot(net.x[n], net.y[n], text, "Crossing")
    m.school(school)
    return m.show()


def works_file(place, plans):
    """All suggested works as GeoJSON, for QGIS or any other map program."""
    rows = []
    for plan in plans:
        net = plan["net"]
        for step, ids in (("first", plan["first"]), ("second", plan["second"]), ("main street", plan["main"])):
            for kind, i in sorted(ids):
                e = i if kind == "e" else int(net.fast_street[i])
                rows.append({"school": plan["school"], "step": step, "type": "street" if kind == "e" else "crossing", "street": net.name(e), "estimated_kmh": round(float(net.speed[e]), 1), "limit_kmh": float(net.limit[e]),
                             "people": round(float(plan["passing"].get((kind, i), 0))), "geometry": net.line(e) if kind == "e" else shapely.Point(net.x[i], net.y[i])})
    if not rows:
        return b'{"type":"FeatureCollection","features":[]}'
    return gpd.GeoDataFrame(rows, crs=place["crs"]).to_crs(4326).to_json().encode()
