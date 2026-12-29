"""Safer ways to school, for any place on OpenStreetMap.

Two stages, so that changing a rule never downloads anything again:

    place = load_place(area, legal=LEGAL["Portugal"])      # slow: streets, heights, people, buildings
    net = Network(place["walk"], Rules(p_small=35))        # quick: speeds and safety rules

The rules are the same as on the Setúbal website, and tests/ checks that both give the same numbers.
"""

from __future__ import annotations

import functools
import heapq
import math
import re
import time
from dataclasses import dataclass
from html import escape
from statistics import NormalDist

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import rasterio
import requests
import shapely
from numba import njit
from rasterio.merge import merge
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

NO_CARS, SMALL_TOWN, SMALL_RURAL, MAIN, ACROSS, BESIDE_MAIN = range(6)
FORWARD, BACK, TRACK, STEPS, SERVICE, BESIDE = 1, 2, 4, 8, 16, 32
MAIN_ROADS = ["motorway", "trunk", "primary", "secondary", "tertiary"]
SMALL_ROADS = ["unclassified", "residential", "living_street"]
MARGIN = {"walk": 1500, "bike": 3000}  # metres of streets kept around the area
STEP = 2.5  # metres per state while getting across a fast street

# General speed limits (km/h) used only where the map has none: in town, outside towns, motorway, living street
LEGAL = {
    "Portugal": (50, 90, 120, 20),
    "Spain": (50, 90, 120, 20),
    "France": (50, 80, 130, 20),
    "Italy": (50, 90, 130, 20),
    "Germany": (50, 100, 130, 10),
    "Netherlands": (50, 80, 100, 15),
    "United Kingdom": (48, 97, 113, 20),
}


@dataclass(frozen=True)
class Rules:
    """Every choice that is not a measurement. Speeds in km/h, distances in metres."""

    small_typical: float = 32  # ASSUMED typical speed on small streets in town
    within_limit: float = 0.76  # share of drivers within the limit on main streets (measured in Portugal, urban, 2025)
    spread: float = 8  # ASSUMED spread of speeds on one street
    percentile: float = 85  # judge a street by the speed that this many drivers in 100 do not exceed
    width_effect: float = 3  # ASSUMED km/h faster per 10 m wider than usual
    safe_small: float = 35
    safe_main: float = 31
    safe_crossing: float = 33  # above this, crossing a main street needs protection
    crossing_near: float = 30  # a crossing or traffic light this close counts
    need_lights: bool = True  # False: a marked crossing is enough
    pavements_clear: bool = False  # True: pavements along small streets are free of parked cars
    excused: float = 25  # metres on a fast street that count as getting across it, or as leaving home
    max_detour: float = 0.10  # a safe route counts only if it takes less than this much longer
    min_people: int = 200  # no percentage below this
    walk_kmh: float = 4.5
    bike_kmh: float = 15

    @property
    def gap(self):
        return NormalDist().inv_cdf(self.within_limit) * self.spread

    @property
    def above(self):
        return NormalDist().inv_cdf(self.percentile / 100) * self.spread


SERVERS = {"Main server": "https://overpass-api.de/api", "Second server": "https://overpass.private.coffee/api"}


# OSMnx ties itself to one address of the server, and fails if that one is down. Without this, the connection tries them all.
if hasattr(ox._http, "_config_dns"):
    ox._http._config_dns = lambda url: None


def use_server(url):
    """Choose where streets come from. OSMnx asks a server how long to wait, and only understands the main one's answer."""
    ox.settings.overpass_url = url
    ox.settings.overpass_rate_limit = url == SERVERS["Main server"]


# ---------------------------------------------------------------- choosing a place


def find_place(query):
    """The outline of a place, by name. One row, with its full name and country."""
    try:
        found = ox.geocode_to_gdf(query)
    except Exception as error:
        raise ValueError(f"OpenStreetMap has no area called “{query}”. Try adding the country, for example “Évora, Portugal”.") from error
    return found.assign(country=found.display_name.str.split(", ").str[-1])


def parts_of(boundary):
    """Smaller areas inside a place. None, with no error, if the server does not answer: the whole place still works."""
    try:
        return _parts_of(boundary)
    except (requests.exceptions.RequestException, ox._errors.ResponseStatusCodeError):
        return gpd.GeoDataFrame({"name": [], "level": [], "km2": []}, geometry=[], crs=4326)


def _parts_of(boundary):
    """Smaller administrative areas inside a place (parishes, districts, boroughs), with their OpenStreetMap level."""
    outline = boundary.geometry.iloc[0]
    empty = gpd.GeoDataFrame({"name": [], "level": [], "km2": []}, geometry=[], crs=4326)
    try:
        found = ox.features_from_polygon(outline, tags={"boundary": "administrative"}).reset_index()
    except ox._errors.InsufficientResponseError:
        return empty
    found = found[found.geom_type.isin(["Polygon", "MultiPolygon"])]
    if "admin_level" not in found or "name" not in found:
        return empty
    found = found[found.name.notna() & found.admin_level.notna()]
    crs = boundary.estimate_utm_crs()
    whole, shapes = boundary.to_crs(crs).geometry.iloc[0], found.geometry.to_crs(crs).make_valid()
    size = shapes.area
    inside = shapes.intersection(whole).area >= 0.9 * size
    keep = inside & (size < 0.98 * whole.area)
    parts = gpd.GeoDataFrame({"name": found.name[keep], "level": found.admin_level[keep].astype(str), "km2": (size[keep] / 1e6).round(1)}, geometry=found.geometry[keep], crs=4326)
    return parts.drop_duplicates(["name", "level"]).sort_values("name", key=lambda s: s.map(sort_key)).reset_index(drop=True)


def sort_key(text):
    """Alphabetical order that ignores accents and capitals, and puts “n.º 2” before “n.º 10”."""
    import unicodedata

    plain = "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c)).lower()
    return re.sub(r"\d+", lambda m: m[0].zfill(6), plain)


# ---------------------------------------------------------------- open data


def _heights(box):
    """Copernicus GLO-30 heights for a box of longitudes and latitudes. Tiles that are all sea do not exist."""
    west, south, east, north = box
    sources = []
    for lat in range(math.floor(south), math.floor(north) + 1):
        for lon in range(math.floor(west), math.floor(east) + 1):
            tile = f"Copernicus_DSM_COG_10_{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00_DEM"
            try:
                sources.append(rasterio.open(f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif"))
            except rasterio.errors.RasterioIOError as error:
                if "404" not in str(error) and "does not exist" not in str(error):
                    raise
    if not sources:
        raise ValueError("There is no terrain data for this place.")
    grid, transform = merge(sources, bounds=tuple(box))
    for s in sources:
        s.close()
    smooth = gaussian_filter(grid[0].astype(float), sigma=1)

    def at(lon, lat):
        col, row = ~transform * (np.asarray(lon, float), np.asarray(lat, float))
        return map_coordinates(smooth, [row - 0.5, col - 0.5], order=1, mode="nearest")

    return at


def _population(box, crs):
    """Meta and CIESIN 30 m population map."""
    url = "https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt"
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(url) as source:
        window = from_bounds(*box, source.transform).round_offsets().round_lengths()
        people = np.nan_to_num(source.read(1, window=window).astype(float)).clip(0)
        rows, cols = np.nonzero(people)
        x, y = source.window_transform(window) * (cols + 0.5, rows + 0.5)
    if not len(rows):
        raise ValueError("The population map has nobody here. It does not cover every country, so this place cannot be calculated.")
    return gpd.GeoDataFrame({"people": people[rows, cols]}, geometry=gpd.points_from_xy(x, y), crs=4326).to_crs(crs)


def _features(polygon, tags, crs):
    """Map features, or an empty table if there are none."""
    try:
        return ox.features_from_polygon(polygon, tags=tags).reset_index().to_crs(crs)
    except ox._errors.InsufficientResponseError:
        return gpd.GeoDataFrame({c: [] for c in ("highway", "crossing", "name")}, geometry=[], crs=crs)


def _as_list(value):
    return value if isinstance(value, list) else [value]


def road_type(highway):
    kinds = [str(h).replace("_link", "") for h in _as_list(highway)]
    return next((k for k in MAIN_ROADS + SMALL_ROADS if k in kinds), "no cars")


def posted_limit(maxspeed):
    """km/h from a map tag such as "50", "30 mph" or a list of them. The lowest counts."""
    found = []
    for value in _as_list(maxspeed):
        m = re.fullmatch(r"\s*(\d+)\s*(mph|km/h|kmh)?\s*", str(value))
        if m:
            found.append(round(int(m[1]) * (1.609 if m[2] == "mph" else 1)))
    return min(found) if found else np.nan


def _network_table(graph, height_at, population, legal):
    nodes = ox.graph_to_gdfs(graph, edges=False)
    lonlat = nodes.geometry.to_crs(4326)
    nodes = pd.DataFrame({"x": nodes.geometry.x, "y": nodes.geometry.y, "height": height_at(lonlat.x, lonlat.y)})
    edges = ox.graph_to_gdfs(graph, nodes=False).reset_index()
    for column in ("name", "maxspeed"):
        if column not in edges:
            edges[column] = np.nan
    position = pd.Series(range(len(nodes)), index=nodes.index)
    edges["i"], edges["j"] = edges["u"].map(position), edges["v"].map(position)
    edges["road"] = edges["highway"].map(road_type)
    edges["main"], edges["small"] = edges.road.isin(MAIN_ROADS), edges.road.isin(SMALL_ROADS)
    edges["is_path"] = edges.road == "no cars"
    edges["street"] = edges["name"].map(lambda n: sorted(_as_list(n), key=str)[0])
    edges["tagged_limit"] = edges["maxspeed"].map(posted_limit)
    # Limit: the mapped one, else the one mapped elsewhere on the same main street, else the general legal limit
    same_street = edges.tagged_limit.where(edges.main).groupby(edges.street).transform("median").where(edges.main)
    middle = edges.geometry.interpolate(0.5, normalized=True)
    homes = cKDTree(np.c_[population.geometry.x, population.geometry.y])
    people = population.people.to_numpy()
    edges["built_up"] = np.array([people[c].sum() for c in homes.query_ball_point(np.c_[middle.x, middle.y], 300, workers=-1)]) >= 100
    town, country, motorway, living = legal
    default = np.select([edges.road == "motorway", edges.road == "living_street", edges.main & ~edges.built_up], [motorway, living, country], town)
    edges["limit"] = edges.tagged_limit.fillna(same_street).fillna(pd.Series(default, index=edges.index))
    return nodes, edges


def _measure_width(edges, buildings, step=15, reach=80, nearby=250):
    """Median distance between buildings, from all measurements on the same street within `nearby` metres."""
    width = np.full(len(edges), np.nan)
    streets = np.flatnonzero(edges.main | edges.small)
    if not len(buildings) or not len(streets):
        return width
    tree = shapely.STRtree(buildings)

    def gap(x, y, dx, dy):
        start = shapely.points(x, y)
        look = shapely.linestrings(np.stack([np.c_[x, y], np.c_[x + dx * reach, y + dy * reach]], axis=1))
        point, building = tree.query(look, predicate="intersects")
        nearest = np.full(len(x), np.inf)
        np.minimum.at(nearest, point, shapely.distance(start[point], shapely.intersection(look[point], buildings[building])))
        return nearest

    lines = edges.geometry.to_numpy()[streets]
    length = shapely.length(lines)
    stops = np.maximum((length / step).round().astype(int), 1)
    line = np.repeat(np.arange(len(lines)), stops)
    along = (np.arange(len(line)) - np.repeat(stops.cumsum() - stops, stops) + 0.5) / stops[line] * length[line]

    def position(metres):
        p = shapely.line_interpolate_point(lines[line], metres.clip(0, length[line]))
        return shapely.get_x(p), shapely.get_y(p)

    (x, y), (x0, y0), (x1, y1) = position(along), position(along - 2), position(along + 2)
    size = np.hypot(x1 - x0, y1 - y0).clip(1e-6)
    side_x, side_y = -(y1 - y0) / size, (x1 - x0) / size
    left, right = gap(x, y, side_x, side_y), gap(x, y, -side_x, -side_y)
    name = edges.street.iloc[streets].reset_index(drop=True)
    name = name.where(name.notna(), "unnamed " + name.index.astype(str))  # unnamed pieces only use their own measurements
    samples = pd.DataFrame({"name": name.to_numpy()[line], "x": x, "y": y, "width": left + right})
    samples = samples[np.isfinite(samples.width) & (left > 0.5) & (right > 0.5)]
    measured = {s: g[["x", "y", "width"]].to_numpy() for s, g in samples.groupby("name")}
    middle = shapely.get_coordinates(shapely.line_interpolate_point(lines, 0.5, normalized=True))
    for street, rows in name.groupby(name).groups.items():
        if street in measured:
            found = measured[street]
            for row, close in zip(rows, cKDTree(found[:, :2]).query_ball_point(middle[rows], nearby)):
                if len(close) >= 3:
                    width[streets[row]] = np.median(found[close, 2])
    return width


def _add_street_beside(edges, metres=12):
    """A path along a main street gets that street's traffic: its walkers are still next to those cars."""
    columns = ["road", "main", "street", "limit", "tagged_limit", "open_width"]
    main = edges.loc[edges.main & (edges.road != "motorway"), columns + ["geometry"]]
    paths = edges.loc[edges.is_path, ["geometry"]].copy()
    if main.empty or paths.empty:
        return edges
    paths["geometry"] = paths.interpolate(0.5, normalized=True)
    beside = paths.sjoin_nearest(main, max_distance=metres)
    beside = beside[~beside.index.duplicated()]
    edges.loc[beside.index, columns] = beside[columns]
    return edges


def _direction(line, at):
    a, b = (shapely.line_interpolate_point(line, np.clip(at + d, 0, shapely.length(line))) for d in (-5, 5))
    return np.degrees(np.arctan2(shapely.get_y(b) - shapely.get_y(a), shapely.get_x(b) - shapely.get_x(a)))


def _goes_across(edges):
    """Paths next to a main street that cut across it: crossings, not sidewalks."""
    lines, across = edges.geometry.to_numpy(), np.zeros(len(edges), bool)
    road = np.flatnonzero(edges.main & (edges.road != "motorway") & ~edges.is_path)
    paths = np.flatnonzero(edges.main & edges.is_path)
    if not len(road) or not len(paths):
        return across
    middle = shapely.line_interpolate_point(lines[paths], 0.5, normalized=True)
    near = lines[road][shapely.STRtree(lines[road]).nearest(middle)]
    a, b = shapely.get_point(lines[paths], 0), shapely.get_point(lines[paths], -1)
    path = np.degrees(np.arctan2(shapely.get_y(b) - shapely.get_y(a), shapely.get_x(b) - shapely.get_x(a)))
    angle = np.abs(_direction(near, shapely.line_locate_point(near, middle)) - path) % 180
    across[paths] = (np.minimum(angle, 180 - angle) > 45) & (edges["length"].to_numpy()[paths] <= 60)
    return across


def _beside_small(edges, metres=12):
    """Pavements drawn as their own line along a small street: (their rows, the rows of the streets they follow)."""
    lines, highway = edges.geometry.to_numpy(), edges.highway.astype(str)
    street = np.flatnonzero(edges.small)
    path = np.flatnonzero((edges.road == "no cars") & ~highway.str.contains("steps|service|pedestrian"))
    if not len(street) or not len(path):
        return np.array([], int), np.array([], int)
    middle = shapely.line_interpolate_point(lines[path], 0.5, normalized=True)
    p, s = shapely.STRtree(lines[street]).query(middle, predicate="dwithin", distance=metres)
    path, street, middle = path[p], street[s], middle[p]
    at = shapely.line_locate_point(lines[street], middle)
    angle = np.abs(_direction(lines[street], at) - _direction(lines[path], shapely.length(lines[path]) / 2)) % 180
    pairs = pd.DataFrame({"path": path, "street": street, "away": shapely.distance(lines[street], middle)})
    pairs = pairs[np.minimum(angle, 180 - angle) <= 45].sort_values("away").drop_duplicates("path")
    return pairs.path.to_numpy(), pairs.street.to_numpy()


def _compact(mode, nodes, edges, crossings, area, usual):
    """Nodes and undirected street pieces, as small arrays. Same steps as the website's build_data.py."""
    keep = shapely.within(shapely.points(nodes.x, nodes.y), area.buffer(MARGIN[mode]))
    new_id = np.where(keep, np.cumsum(keep) - 1, -1)
    kind = np.select([edges.road == "no cars", edges.small & edges.built_up, edges.small, edges.main & ~edges.is_path], [NO_CARS, SMALL_TOWN, SMALL_RURAL, MAIN], BESIDE_MAIN)
    highway, beside = edges.highway.astype(str), np.zeros(len(edges), bool)
    if mode == "walk":
        kind = np.where(_goes_across(edges), ACROSS, kind)
        pavement, along = _beside_small(edges)
        kind[pavement], beside[pavement] = kind[along], True
        for column in ("limit", "open_width", "street"):
            edges.iloc[pavement, edges.columns.get_loc(column)] = edges[column].to_numpy()[along]
    wider = (edges.open_width - np.where(edges.main, usual["main"], usual["small"])).clip(-15, 15).fillna(0)
    tags = [c for c in ("cycleway", "cycleway:both", "cycleway:left", "cycleway:right") if c in edges]
    track = edges[tags].astype(str).apply(lambda s: s.str.contains("track|separate")).any(axis=1) if tags else np.zeros(len(edges), bool)
    flags = np.asarray(track) * TRACK + highway.str.contains("steps") * STEPS + highway.str.contains("service") * SERVICE + beside * BESIDE
    table = pd.DataFrame({"i": edges.i, "j": edges.j, "m": edges["length"].round(1), "kind": kind, "limit": edges.limit.round(), "wider": wider.round(1), "flags": flags.astype(int), "street": edges.street, "width": edges.open_width.round(), "line": edges.geometry})
    table = table[(new_id[table.i] >= 0) & (new_id[table.j] >= 0) & (table.i != table.j)]
    seen, rows = {}, []
    for r in table.itertuples(index=False):
        a, b, way = min(r.i, r.j), max(r.i, r.j), FORWARD if r.i < r.j else BACK
        key = (a, b, round(r.m), r.kind, r.limit, r.street if isinstance(r.street, str) else "")
        if key in seen and not rows[seen[key]][6] & way:  # the other direction of the same street
            rows[seen[key]][6] |= way
            continue
        points = shapely.get_coordinates(shapely.simplify(r.line, 1.5))
        seen[key] = len(rows)
        rows.append([new_id[a], new_id[b], r.m, r.kind, r.limit, r.wider, r.flags | way, r.street if isinstance(r.street, str) else None, r.width, points if way == FORWARD else points[::-1]])
    kept, away = nodes[keep], {}
    for name, points in (("light", crossings[crossings.signals]), ("marked", crossings)):
        away[name] = cKDTree(np.c_[points.geometry.x, points.geometry.y]).query(kept[["x", "y"]])[0] if len(points) else np.full(len(kept), np.inf)
    return new_id, {"mode": mode, "x": kept.x.to_numpy(), "y": kept.y.to_numpy(), "height": kept.height.to_numpy(), "to_light": away["light"], "to_marked": away["marked"], "edges": rows}


def _friendly(work):
    """Turn a refused or failed download into a message people can act on."""

    @functools.wraps(work)
    def run(*args, **kwargs):
        for wait in (10, 20):  # the public server often refuses for a moment. Finished pieces are kept, so this continues
            try:
                return work(*args, **kwargs)
            except (requests.exceptions.RequestException, ox._errors.ResponseStatusCodeError):
                time.sleep(wait)
        try:
            return work(*args, **kwargs)
        except (requests.exceptions.RequestException, ox._errors.ResponseStatusCodeError) as error:
            raise ValueError("The OpenStreetMap download server did not answer. Wait a few minutes and try again, or choose the second server under “Which schools, and the download server”.") from error

    return run


@_friendly
def load_place(area, legal=LEGAL["Portugal"], modes=("walk", "bike"), school_tags=("school",), own_schools=None, skip=(), say=lambda text: None):
    """Download and prepare one area (a shapely shape in longitudes and latitudes). The slow stage."""
    outline = gpd.GeoSeries([area], crs=4326)
    crs = outline.estimate_utm_crs()
    city = outline.to_crs(crs).iloc[0]
    margin = max(MARGIN[m] for m in modes)

    def around(metres):
        return gpd.GeoSeries([city.buffer(metres)], crs=crs).to_crs(4326).iloc[0]

    ox.settings.useful_tags_way = sorted(set(ox.settings.useful_tags_way) | {"cycleway", "cycleway:both", "cycleway:left", "cycleway:right"})
    say("Schools")
    grounds = _schools(area, city, crs, school_tags, own_schools, skip)
    say("Terrain and people")
    box = gpd.GeoSeries([around(margin + 300)]).buffer(0.01).total_bounds
    height_at, population = _heights(box), _population(box, crs)
    say("Buildings, to measure street widths")
    buildings = _features(around(margin), {"building": True}, crs)
    buildings = buildings.geometry[buildings.geom_type.isin(["Polygon", "MultiPolygon"])].to_numpy()
    crossings = _features(around(1500), {"highway": ["crossing", "traffic_signals"]}, crs)
    crossings["geometry"] = crossings.representative_point()
    kind = crossings["crossing"] if "crossing" in crossings else pd.Series(None, index=crossings.index)
    crossings["signals"] = (crossings["highway"] == "traffic_signals") | (kind == "traffic_signals")
    gates = _features(area, {"entrance": True, "barrier": ["gate", "entrance", "swing_gate"]}, crs)
    gates = gates.geometry[gates.geom_type == "Point"].to_numpy()

    place = {"crs": crs, "city": city, "area": area, "modes": tuple(modes), "population": population}
    usual, arrivals = None, {}
    for mode in modes:
        say({"walk": "Walking streets", "bike": "Cycling streets"}[mode])
        graph = ox.project_graph(ox.graph_from_polygon(around(MARGIN[mode]), network_type=mode), to_crs=crs)
        nodes, edges = _network_table(graph, height_at, population, legal)
        edges["open_width"] = _measure_width(edges, buildings)
        if usual is None:  # the usual width of main and small streets in this town
            town = edges[edges.built_up & edges.open_width.notna()]
            usual = {k: town.open_width[town[k]].median() for k in ("main", "small")}
        if mode == "walk":
            edges = _add_street_beside(edges)
        new_id, data = _compact(mode, nodes, edges, crossings, city, usual)
        homes = cKDTree(np.c_[data["x"], data["y"]]).query(np.c_[population.geometry.x, population.geometry.y])
        inside, near = population.within(city).to_numpy(), homes[0] <= 500
        for name, mask in (("people", inside & near), ("people_around", near)):
            data[name] = np.bincount(homes[1][mask], weights=population.people.to_numpy()[mask], minlength=len(data["x"]))
        arrivals[mode] = [_arrival(data, shape, gates) for shape in grounds.geometry]
        place[mode] = data
    first = place[modes[0]]
    place["usual_width"], place["schools"] = usual, _label_schools(grounds, first, arrivals)
    place["starts"] = _starts(first, city)
    return place


def _schools(area, city, crs, tags, own, skip=()):
    if own is not None:
        found = gpd.GeoDataFrame({"name": own["name"]}, geometry=gpd.points_from_xy(own["lon"], own["lat"]), crs=4326).to_crs(crs)
    else:
        found = _features(area, {"amenity": list(tags)}, crs)
    if "name" not in found:
        found["name"] = None
    found = found[found.representative_point().within(city)].reset_index(drop=True)
    for word in skip:
        found = found[~found["name"].fillna("").map(sort_key).str.contains(sort_key(word), regex=False)]
    found = found.reset_index(drop=True)
    if found.empty:
        raise ValueError("There are no schools here. Choose a larger area, other kinds of school, or your own list.")
    return found[["name", "geometry"]]


def _arrival(data, shape, gates):
    """Where a trip ends: the junctions nearest to a mapped gate, else those within 25 m of the grounds, else the nearest."""
    points = shapely.points(data["x"], data["y"])
    at_gate = gates[shapely.distance(gates, shapely.boundary(shape)) < 6] if len(gates) and shape.geom_type != "Point" else []
    if len(at_gate):
        return np.unique([shapely.distance(points, g).argmin() for g in at_gate])
    found = np.flatnonzero(shapely.dwithin(points, shape, 25))
    return found if len(found) else np.array([shapely.distance(points, shapely.point_on_surface(shape)).argmin()])


def _label_schools(grounds, data, arrivals):
    """One clear, different label per school, in alphabetical order."""
    named = [(e[7], e[9][len(e[9]) // 2]) for e in data["edges"] if e[7]]
    tree = cKDTree(np.array([p for _, p in named])) if named else None
    at = grounds.representative_point()
    near = [named[tree.query([p.x, p.y])[1]][0] if tree else "?" for p in at]
    label = [n if isinstance(n, str) else f"Unnamed school near {s}" for n, s in zip(grounds["name"], near)]
    schools = pd.DataFrame({"school": label, "x": at.x, "y": at.y, "near": near, **{f"{m}_ends": a for m, a in arrivals.items()}})
    twice = schools.school.duplicated(keep=False)
    schools.loc[twice, "school"] += " (" + schools.near[twice] + ")"
    again = schools.groupby("school").cumcount()
    schools.loc[again > 0, "school"] += " #" + (again[again > 0] + 1).astype(str)
    return schools.sort_values("school", key=lambda s: s.map(sort_key)).reset_index(drop=True)


def _starts(data, city):
    """Street names to start from. The same name in two towns becomes two entries."""
    rows = [(e[7], *e[9][len(e[9]) // 2]) for e in data["edges"] if e[7]]
    table = pd.DataFrame(rows, columns=["street", "x", "y"])
    table = table[shapely.contains_xy(city, table.x, table.y)]
    out = {}
    for street, group in table.groupby("street"):
        xy = group[["x", "y"]].to_numpy()
        pairs = cKDTree(xy).query_pairs(400, output_type="ndarray")
        part = connected_components(csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy))), directed=False)[1]
        for p in range(part.max() + 1):
            own = xy[part == p]
            middle = own[np.argmin(((own - np.median(own, axis=0)) ** 2).sum(axis=1))]
            out[street if part.max() == 0 else f"{street} (part {p + 1})"] = tuple(middle)
    return dict(sorted(out.items(), key=lambda kv: sort_key(kv[0])))


# ---------------------------------------------------------------- compiled searches

# How a junction was reached: along a main street (0), by a side street or path (1), or part-way through getting across
# a fast street (2 and up, counting metres in steps of 2.5, because the map often cuts one crossing into many pieces).


@njit(cache=True)
def _move(state, node, k, gate, g):
    edge, length, kind, calm, cross, states, walk = g[2], g[4], g[5], g[6], g[7], g[8], g[9]
    e = edge[k]
    side, used = kind[e] != 3, state + int(math.ceil(length[e] / 2.5))
    stub = (not calm[e]) and (gate or (state != 0 and used < states and walk))
    level = cross[node] if side and state != 0 else -1
    if stub and state != 0:
        following = max(state, 2) if gate else used
    else:
        following = 1 if side else 0
    return following, level, bool(calm[e] or stub)


@njit(cache=True)
def _ends(points, reach_m, first, to, edge, length):
    """Street pieces within `reach_m` metres of any of these junctions."""
    found = [0][:0]
    for p in points:
        nodes, metres, at = [p], [0.0], 0
        while at < len(nodes):
            node, here = nodes[at], metres[at]
            at += 1
            for k in range(first[node], first[node + 1]):
                m = here + length[edge[k]]
                if m > reach_m:
                    continue
                if edge[k] not in found:
                    found.append(edge[k])
                known = np.inf
                for q in range(len(nodes)):
                    if nodes[q] == to[k]:
                        known = min(known, metres[q])
                if m < known:
                    nodes.append(to[k])
                    metres.append(m)
    return found


@njit(cache=True)
def _quick(starts, limit, g, back, forward):
    """Minutes from the starts to every junction (forward) or from every junction to them, with the next arc on the way."""
    first, to, minutes = g[0], g[1], g[3]
    into_first, into_from, into_arc = back
    cost, following = np.full(len(first) - 1, np.inf), np.full(len(first) - 1, -1)
    heap = [(0.0, 0)][:0]
    for s in starts:
        cost[s] = 0.0
        heapq.heappush(heap, (0.0, int(s)))
    while heap:
        c, v = heapq.heappop(heap)
        if c > cost[v]:
            continue
        lo, hi = (first[v], first[v + 1]) if forward else (into_first[v], into_first[v + 1])
        for q in range(lo, hi):
            k, t = (q, to[q]) if forward else (into_arc[q], into_from[q])
            d = c + minutes[k]
            if d <= limit and d < cost[t]:
                cost[t], following[t] = d, k
                heapq.heappush(heap, (d, int(t)))
    return cost, following


@njit(cache=True)
def _coverage(school, homes, limit, max_detour, excused, worst_level, g, back):
    """For each home: minutes by the quickest route, by the safe one, and how much longer the safe one takes.

    Always the longer of the two trips, to school and back home.
    """
    first, to, edge, minutes, length, states = g[0], g[1], g[2], g[3], g[4], g[8]
    into_first, into_from, into_arc = back
    n, safe_limit = len(first) - 1, limit * (1 + max_detour)
    at_school = np.zeros(len(length), np.bool_)
    for e in _ends(school, excused, first, to, edge, length):
        at_school[e] = True
    quick_to, _ = _quick(school, limit, g, back, False)
    quick_back, _ = _quick(school, limit, g, back, True)

    safe_to, heap = np.full(n * states, np.inf), [(0.0, 0)][:0]
    for s in school:
        for q in range(states):
            safe_to[s + q * n] = 0.0
            heapq.heappush(heap, (0.0, int(s + q * n)))
    while heap:
        c, t = heapq.heappop(heap)
        if c > safe_to[t]:
            continue
        b = t % n
        want = t // n
        for r in range(into_first[b], into_first[b + 1]):
            a, k = into_from[r], into_arc[r]
            d = c + minutes[k]
            if d > safe_limit:
                continue
            for q in range(states):
                following, level, ok = _move(q, a, k, at_school[edge[k]], g)
                if ok and level <= worst_level and following == want and d < safe_to[a + q * n]:
                    safe_to[a + q * n] = d
                    heapq.heappush(heap, (d, int(a + q * n)))
    safe_back = np.full(n * states, np.inf)
    for s in school:
        safe_back[s] = 0.0
        heapq.heappush(heap, (0.0, int(s)))
    while heap:
        c, s = heapq.heappop(heap)
        if c > safe_back[s]:
            continue
        a = s % n
        for k in range(first[a], first[a + 1]):
            following, level, ok = _move(s // n, a, k, at_school[edge[k]], g)
            d, t = c + minutes[k], to[k] + following * n
            if ok and level <= worst_level and d <= safe_limit and d < safe_back[t]:
                safe_back[t] = d
                heapq.heappush(heap, (d, int(t)))

    quick, safe, detour = np.full(len(homes), np.inf), np.full(len(homes), np.inf), np.full(len(homes), np.inf)
    near, stamp, cost = np.full(len(length), -1), np.full(n * states, -1), np.zeros(n * states)
    for h in range(len(homes)):
        home = homes[h]
        quick[h] = max(quick_to[home], quick_back[home])
        if quick[h] > limit:
            continue
        # The last metres at home are excused too. Those pieces differ per home, so each trip ends with a tiny local search.
        own = _ends(homes[h : h + 1], excused, first, to, edge, length)
        for e in own:
            near[e] = h
        trips = [0.0, 0.0]
        for way in range(2):
            mark = 2 * h + way
            heap = [(0.0, 0)][:0]
            if way == 0:
                stamp[home], cost[home] = mark, 0.0
                heapq.heappush(heap, (0.0, int(home)))
            else:
                around = [int(home)]
                for e in own:
                    around.append(int(g[10][e]))
                    around.append(int(g[11][e]))
                for a in around:
                    for q in range(states):
                        s = a + q * n
                        if safe_back[s] <= safe_limit and stamp[s] != mark:
                            stamp[s], cost[s] = mark, safe_back[s]
                            heapq.heappush(heap, (safe_back[s], int(s)))
            best = np.inf
            while heap:
                c, s = heapq.heappop(heap)
                if c > cost[s]:
                    continue
                a = s % n
                if way == 0:
                    best = min(best, c + safe_to[s])
                elif a == home:
                    best = min(best, c)
                for k in range(first[a], first[a + 1]):
                    if near[edge[k]] != h:
                        continue
                    following, level, ok = _move(s // n, a, k, True, g)
                    t, d = to[k] + following * n, c + minutes[k]
                    if ok and level <= worst_level and d <= safe_limit and (stamp[t] != mark or d < cost[t]):
                        stamp[t], cost[t] = mark, d
                        heapq.heappush(heap, (d, int(t)))
            trips[way] = best
        safe[h] = max(trips[0], trips[1])
        a = 0.0 if trips[0] == quick_to[home] else trips[0] / quick_to[home] - 1
        b = 0.0 if trips[1] == quick_back[home] else trips[1] / quick_back[home] - 1
        detour[h] = max(a, b)
    return quick, safe, detour


@njit(cache=True)
def _search(starts, goals, strict, weight, danger, excused, worst_level, g):
    """Arcs of the cheapest path. With `strict`, only safe moves. `weight` makes danger cost time."""
    first, to, edge, minutes, length, states = g[0], g[1], g[2], g[3], g[4], g[8]
    n = len(first) - 1
    gate, goal = np.zeros(len(length), np.bool_), np.zeros(n, np.bool_)
    for points in (starts, goals):
        for e in _ends(points, excused, first, to, edge, length):
            gate[e] = True
    for t in goals:
        goal[t] = True
    cost, prev, via = np.full(n * states, np.inf), np.full(n * states, -1), np.full(n * states, -1)
    heap = [(0.0, 0)][:0]
    for s in starts:
        cost[s] = 0.0
        heapq.heappush(heap, (0.0, int(s)))
    penalty = (0.0, 150.0, 400.0)
    while heap:
        c, s = heapq.heappop(heap)
        if c > cost[s]:
            continue
        node = s % n
        if goal[node]:
            arcs = [0][:0]
            while prev[s] >= 0:
                arcs.append(via[s])
                s = prev[s]
            return True, int(s % n), arcs[::-1]
        for k in range(first[node], first[node + 1]):
            following, level, ok = _move(s // n, node, k, gate[edge[k]], g)
            if strict and (not ok or level > worst_level):
                continue
            d = c + minutes[k]
            if weight > 0:
                d += weight * (danger[edge[k]] + (penalty[level] if level > worst_level else 0.0))
            t = to[k] + following * n
            if d < cost[t]:
                cost[t], prev[t], via[t] = d, s, k
                heapq.heappush(heap, (d, int(t)))
    return False, -1, [0][:0]


# ---------------------------------------------------------------- the network under a set of rules


def bike_speed(slope, flat_kmh=15, mass_kg=50, rolling=0.008, drag_area=0.45):
    """A child's cycling speed at constant effort. Below 4.5 km/h they get off and push; downhill is capped."""
    drag, flat = 0.5 * 1.2 * drag_area, flat_kmh / 3.6
    power = flat * (mass_kg * 9.81 * rolling + drag * flat**2)
    slopes, speeds = np.linspace(-0.2, 0.2, 161), np.linspace(0.3, 8, 400)
    solved = [np.interp(0, speeds * (mass_kg * 9.81 * (rolling + s) + drag * speeds**2) - power, speeds) for s in slopes]
    return np.clip(np.interp(slope, slopes, solved) * 3.6, 4.5, max(20, flat_kmh))


def death_risk(kmh):
    """Risk that a pedestrian hit at this speed dies (Hussain et al. 2019)."""
    return 1 / (1 + math.exp(-math.log(1.11) * (kmh - 59)))


class Network:
    """One way of travelling, judged by one set of rules. `fixed` streets and crossings count as safe."""

    def __init__(self, data, rules=Rules(), fixed_edges=(), fixed_nodes=()):
        self.data, self.rules, self.mode = data, rules, data["mode"]
        rows = data["edges"]
        column = lambda k, kind: np.array([r[k] for r in rows], kind)
        self.a, self.b, self.length, self.kind = column(0, np.int64), column(1, np.int64), column(2, float), column(3, np.int64)
        self.limit, self.wider, self.flags, self.width = column(4, float), column(5, float), column(6, np.int64), column(8, float)
        self.street, self.lines = [r[7] for r in rows], [r[9] for r in rows]
        self.x, self.y, self.height = data["x"], data["y"], data["height"]
        self.main = (self.kind == MAIN) | (self.kind == BESIDE_MAIN)
        self.n = len(self.x)
        self._speeds()
        self.calm = self.speed <= np.where(self.main, rules.safe_main, rules.safe_small)
        self.calm |= (self.flags & TRACK) > 0
        # Junctions on a main street too fast to cross without help, and what is there: 0 lights, 1 marked, 2 nothing
        self.fast_street = np.full(self.n, -1)
        if self.mode == "walk":
            fast = np.flatnonzero((self.kind == MAIN) & (self.speed > rules.safe_crossing))
            for e in fast[np.argsort(self.speed[fast], kind="stable")]:
                self.fast_street[self.a[e]] = self.fast_street[self.b[e]] = e
        level = np.select([data["to_light"] <= rules.crossing_near, data["to_marked"] <= rules.crossing_near], [0, 1], 2)
        self.cross = np.where(self.fast_street >= 0, level, -1)
        self.worst_level = 0 if rules.need_lights else 1
        self.calm[list(fixed_edges)] = True
        self.cross[list(fixed_nodes)] = -1
        self._arcs()

    def _speeds(self):
        r, no_cars = self.rules, np.isin(self.kind, [NO_CARS, ACROSS])
        if r.pavements_clear:
            no_cars |= (self.flags & BESIDE) > 0
        v = np.where(self.limit > 30, self.limit - r.gap, self.limit)
        v = np.where(self.kind == SMALL_TOWN, np.minimum(v, r.small_typical), v)
        self.speed = np.where(no_cars, 0, np.maximum(v + self.wider / 10 * r.width_effect, 10) + r.above)
        weight = np.where(self.main, math.sqrt(10), 1) * np.exp(0.08 * (np.minimum(self.speed, 60) - 30))
        self.danger = np.where(self.speed > 0, self.length * weight, 0.0)

    def _arcs(self):
        slope = np.clip((self.height[self.b] - self.height[self.a]) / np.maximum(self.length, 30), -0.2, 0.2)
        go, back = np.flatnonzero(self.flags & FORWARD), np.flatnonzero(self.flags & BACK)
        start, end = np.r_[self.a[go], self.b[back]], np.r_[self.b[go], self.a[back]]
        edge, climb = np.r_[go, back], np.r_[slope[go], -slope[back]]
        order = np.argsort(start, kind="stable")
        self.start, self.to, self.edge, self.slope = start[order], end[order], edge[order], climb[order]
        self.first = np.r_[0, np.bincount(start, minlength=self.n).cumsum()]
        m = self.length[self.edge]
        if self.mode == "walk":
            self.minutes = m / (self.rules.walk_kmh * 1000 / 60) * np.exp(3.5 * np.abs(self.slope + 0.05)) / math.exp(0.175)
        else:
            self.minutes = m / 1000 / bike_speed(self.slope, self.rules.bike_kmh) * 60
        into = np.argsort(self.to, kind="stable")
        self._back = (np.r_[0, np.bincount(self.to, minlength=self.n).cumsum()], self.start[into], into)
        states = 2 + max(int(self.rules.excused // STEP), 1)
        self._g = (self.first, self.to, self.edge, self.minutes, self.length, self.kind, self.calm, self.cross, states, self.mode == "walk", self.a, self.b)

    def coverage(self, school, homes, limit):
        return _coverage(np.asarray(school, np.int64), np.asarray(homes, np.int64), float(limit), self.rules.max_detour, float(self.rules.excused), self.worst_level, self._g, self._back)

    def nearest(self, x, y):
        used = np.flatnonzero(np.diff(self.first) > 0)
        return int(used[((self.x[used] - x) ** 2 + (self.y[used] - y) ** 2).argmin()])

    def ends(self, *points):
        return set(_ends(np.asarray(points, np.int64), float(self.rules.excused), self.first, self.to, self.edge, self.length))

    def search(self, starts, goals, strict=False, weight=0.0):
        starts, goals = (np.atleast_1d(np.asarray(p, np.int64)) for p in (starts, goals))
        found, start, arcs = _search(starts, goals, strict, weight, self.danger, float(self.rules.excused), self.worst_level, self._g)
        if not found:
            return None
        end = int(self.to[arcs[-1]]) if arcs else start
        return self.describe(start, arcs, self.ends(start, end) if len(goals) == 1 and len(starts) == 1 else self.ends(*starts, *goals))

    def describe(self, start, arcs, ends):
        steps, crossings, node, state, metres = [], [], start, 0, 0.0
        for k in arcs:
            e = int(self.edge[k])
            following, level, ok = _move.py_func(state, node, k, e in ends, self._g)
            if level >= 0:
                crossings.append({"node": node, "level": int(level), "at": metres, "edge": int(self.fast_street[node])})
            steps.append({"arc": int(k), "edge": e, "from": node, "to": int(self.to[k]), "slope": float(self.slope[k]), "at": metres, "ok": ok})
            metres += self.length[e]
            node, state = int(self.to[k]), following
        minutes = float(sum(self.minutes[s["arc"]] for s in steps))
        return {"from": start, "to": node, "steps": steps, "crossings": crossings, "minutes": minutes, "metres": metres, "danger": float(sum(self.danger[s["edge"]] for s in steps))}

    def risk(self, route):
        return route["danger"] + sum((0, 150, 400)[c["level"]] for c in route["crossings"] if c["level"] > self.worst_level)

    def plan(self, home, school, extra):
        """The best route for a child, given the extra minutes a family accepts for a fully safe one."""
        quickest = self.search(home, school)
        if quickest is None:
            return {"verdict": "unreachable"}
        safe = self.search(home, school, strict=True)
        if safe and safe["minutes"] <= quickest["minutes"] + extra + 1e-9:
            return {"verdict": "safe", "route": safe, "quickest": quickest, "hazards": []}
        route = quickest
        for weight in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1):
            r = self.search(home, school, weight=weight)
            # A real detour is only worth it for a fully safe route
            if r["minutes"] <= quickest["minutes"] + extra and r["minutes"] < quickest["minutes"] * (1 + self.rules.max_detour) and self.risk(r) < self.risk(route) - 1e-6:
                route = r
        route = self._straighten(route, quickest)
        return {"verdict": "far" if safe else "none", "route": route, "quickest": quickest, "safe": safe, "hazards": self.hazards(route)}

    def _along_fast(self, start):
        reach, queue = {start: (0.0, [])}, [start]
        while queue:
            node = queue.pop(0)
            for k in range(self.first[node], self.first[node + 1]):
                m, t = reach[node][0] + self.length[self.edge[k]], int(self.to[k])
                if self.calm[self.edge[k]] or m > 150 or m >= reach.get(t, (np.inf,))[0]:
                    continue
                reach[t] = (m, [*reach[node][1], k])
                queue.append(t)
        return reach

    def _straighten(self, route, quickest):
        """Stay on a fast street where the route only dodges a short piece of it, unless that adds danger or a crossing."""
        crossings = lambda r: self.risk(r) - r["danger"]
        while True:
            steps, last = route["steps"], len(route["steps"])
            on_fast = lambda i: (i > 0 and not steps[i - 1]["ok"]) or (i < last and not steps[i]["ok"])
            nodes, at, options = [route["from"], *(s["to"] for s in steps)], [*(s["at"] for s in steps), route["metres"]], []
            for i in range(last):
                if on_fast(i):
                    reach = self._along_fast(nodes[i])
                    for j in range(i + 2, last + 1):
                        direct = reach.get(nodes[j])
                        if direct and on_fast(j) and at[j] - at[i] >= direct[0] * 1.5:
                            options.append((at[j] - at[i] - direct[0], i, j, direct[1]))
            for _, i, j, arcs in sorted(options, key=lambda o: -o[0]):
                r = self.describe(route["from"], [*(s["arc"] for s in steps[:i]), *arcs, *(s["arc"] for s in steps[j:])], self.ends(route["from"], route["to"]))
                if r["minutes"] < route["minutes"] and crossings(r) <= crossings(route) and r["danger"] <= quickest["danger"]:
                    route = r
                    break
            else:
                return route

    def hazards(self, route):
        """The dangerous parts of a route, merged by street, plus unprotected crossings, in travel order."""
        stretches, spots = {}, []
        for s in route["steps"]:
            if s["ok"]:
                continue
            e = s["edge"]
            h = stretches.setdefault((self.street[e], bool(self.main[e])), {"type": "stretch", "edges": [], "nodes": [], "metres": 0.0, "at": s["at"], "edge": e})
            h["edges"].append(e)
            h["metres"] += self.length[e]
            if self.speed[e] > self.speed[h["edge"]]:
                h["edge"] = e
        for c in route["crossings"]:
            if c["level"] <= self.worst_level:
                continue
            same = next((o for o in reversed(spots) if self.street[o["edge"]] == self.street[c["edge"]] and c["at"] - o["last"] < 50), None)
            if same:  # the other side of a dual carriageway
                same["nodes"].append(c["node"])
                same["last"], same["level"] = c["at"], max(same["level"], c["level"])
            else:
                spots.append({"type": "crossing", "edges": [], "nodes": [c["node"]], "at": c["at"], "last": c["at"], "level": c["level"], "edge": c["edge"]})
        return sorted([*stretches.values(), *spots], key=lambda h: h["at"])

    def name(self, e):
        return self.street[e] or "Unnamed street"

    def line(self, e):
        return shapely.LineString(self.lines[e])


# ---------------------------------------------------------------- all schools


def summary(net, schools, people, limits):
    """People near each school, and how many of them have a safe and direct route, for each time limit."""
    homes = np.flatnonzero(people)
    rows = []
    for school in schools.itertuples():
        quick, _, detour = net.coverage(getattr(school, f"{net.mode}_ends"), homes, max(limits))
        row = {"school": school.school}
        for limit in limits:
            near = quick <= limit
            row[f"near_{limit}"] = float(people[homes][near].sum())
            row[f"safe_{limit}"] = float(people[homes][near & (detour < net.rules.max_detour)].sum())
            row[f"share_{limit}"] = row[f"safe_{limit}"] / row[f"near_{limit}"] if row[f"near_{limit}"] >= max(net.rules.min_people, 1) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def safe_area(net, school, limits):
    """The area with a safe and direct route for each limit (short first), and the routes joining it to the school.

    A separate patch is always joined by a line, so the map never shows a loose piece.
    """
    school = np.asarray(school)
    quick, _, detour = net.coverage(school, np.arange(net.n), max(limits))
    areas, doors, pieces, usable = [], [], [], net.calm & ((net.flags & (FORWARD | BACK)) > 0)
    for limit in limits:
        inside = (quick <= limit) & (detour < net.rules.max_detour)
        streets = [net.line(e) for e in np.flatnonzero(inside[net.a] & inside[net.b] & usable)]
        areas.append(shapely.union_all([shapely.buffer(g, 25) for g in [*streets, *shapely.points(net.x[inside], net.y[inside])]]))
    painted = areas[-1]
    patches = [p for p in shapely.get_parts(painted) if p.area > 0]
    at_school = shapely.points(net.x[school], net.y[school])
    inside = np.flatnonzero((quick <= max(limits)) & (detour < net.rules.max_detour))
    for patch in patches:
        touching = school[shapely.intersects(patch, at_school)]
        if len(touching):
            doors.append(int(touching[0]))
            continue
        members = inside[shapely.contains_xy(patch, net.x[inside], net.y[inside])]
        if not len(members):
            continue
        for route in (net.search([members[0]], school, strict=True), net.search(school, [members[0]], strict=True)):
            if route:
                pieces += [net.line(s["edge"]) for s in route["steps"]]
                doors.append(route["to"] if route["to"] in school else route["from"])
    links = shapely.difference(shapely.union_all(pieces), painted) if pieces else shapely.LineString()
    return areas, links, sorted(set(doors))


# ---------------------------------------------------------------- what to change first


@dataclass(frozen=True)
class Works:
    """How much can be done, and how far it reaches."""

    minutes: int = 10
    first: int = 300  # metres of street in the first step
    second: int = 1000  # metres in the first and second step together
    crossing_as: int = 30  # ASSUMED: one crossing counts like this many metres
    up_to: int = 60  # ASSUMED: faster roads need a separate path, not paint and humps


def school_plan(place, rules, works, school, people):
    """Works that grow outwards from one school, choosing what gives most people a fully fixed route per metre."""
    net = Network(place["walk"], rules)
    ends, homes = np.asarray(school.walk_ends), np.flatnonzero(people)
    cost, following = _quick(ends, float(works.minutes), net._g, net._back, False)
    homes = homes[cost[homes] <= works.minutes]
    crowd = people[homes]
    quick, _, detour = net.coverage(ends, homes, works.minutes)
    near = float(crowd[quick <= works.minutes].sum())
    if near < max(rules.min_people, 1):
        return None

    def covered(ids):
        fixed = Network(place["walk"], rules, [i for t, i in ids if t == "e"], [i for t, i in ids if t == "n"]) if ids else net
        q, _, d = fixed.coverage(ends, homes, works.minutes)
        return float(crowd[(q <= works.minutes) & (d < rules.max_detour)].sum())

    size = lambda id: net.length[id[1]] if id[0] == "e" else works.crossing_as
    is_main = lambda id: id[0] == "n" or net.main[id[1]]
    speed = lambda id: net.speed[id[1] if id[0] == "e" else net.fast_street[id[1]]]
    small = lambda id: speed(id) <= works.up_to and (id[0] == "n" or not net.main[id[1]])

    at_school, routes, passing = net.ends(*ends), [], {}
    for home, p, q in zip(homes, crowd, quick):
        arcs, v = [], home
        while following[v] >= 0:
            arcs.append(following[v])
            v = net.to[following[v]]
        route = net.describe(int(home), arcs, at_school | net.ends(home))
        ids = [("e", s["edge"]) for s in route["steps"] if not s["ok"]]
        ids += dict.fromkeys(("n", c["node"]) for c in route["crossings"] if c["level"] > net.worst_level)
        if ids:
            routes.append((ids, float(p), route))
            if q <= works.minutes:
                for id in {("e", s["edge"]) for s in route["steps"]} | set(ids):
                    passing[id] = passing.get(id, 0) + p

    # Homes sharing the same dangerous pieces are one row. A home counts once every one of its pieces is fixed.
    pieces = {id: k for k, id in enumerate(dict.fromkeys(i for ids, _, _ in routes for i in ids))}
    sizes = np.array([size(id) for id in pieces])
    needs = np.zeros((len(routes), len(pieces)), np.float32)
    for r, (ids, _, _) in enumerate(routes):
        needs[r, [pieces[i] for i in ids]] = 1
    weight, allowed = np.array([p for _, p, _ in routes]), np.array([small(id) for id in pieces], bool)

    def grow(done, budget):
        done = done.copy()
        while len(needs):
            left = needs * ~done
            open_ = np.flatnonzero((left.sum(axis=1) > 0) & (left[:, ~allowed].sum(axis=1) == 0))
            if not len(open_):
                break
            rows, first, group = np.unique(left[open_], axis=0, return_index=True, return_inverse=True)
            order = np.argsort(first)
            crowd_of = np.bincount(group.ravel(), weights=weight[open_])
            price = rows @ sizes
            gain = ((rows @ (1 - rows).T) == 0).T @ crowd_of  # everyone whose pieces are all among these
            rate = np.where(done @ sizes + price <= budget, gain / price, -1)
            best = order[rate[order].argmax()]
            if rate[best] < 0:
                break
            done |= rows[best] > 0
        return done

    names = np.array(list(pieces) + [None], object)[:-1]
    one = grow(np.zeros(len(pieces), bool), works.first)
    two = grow(one, works.second)
    first, second = ({names[k] for k in np.flatnonzero(d)} for d in (one, two))
    joins, doors = set(), set()
    for ids, _, route in routes:
        if set(ids) <= second:
            start = next(k for k, s in enumerate(route["steps"]) if ("e", s["edge"]) in second or ("n", s["from"]) in second)
            joins |= {("e", s["edge"]) for s in route["steps"][start:]} - second
            doors.add(route["to"])
    big = [id for id in pieces if is_main(id)]
    return {"school": school.school, "net": net, "near": near, "now": covered([]), "first": first, "second": second - first, "main": [i for i in big if i[0] == "e"], "crossings": [i for i in big if i[0] == "n"],
            "joins": joins, "doors": doors, "with_first": covered(first), "with_second": covered(second), "only_main": covered(big), "passing": passing,
            "first_metres": float(sum(size(i) for i in first if i[0] == "e")), "second_metres": float(sum(size(i) for i in second if i[0] == "e")),
            "homes": {id: [int(h["from"]) for ids, _, h in routes if id in ids] for id in big}, "people": people}


def busiest(plans, kind, works=Works()):
    """Main streets ("e") or unprotected crossings ("n") used by most people across all schools. Each home counts once."""
    found = {}
    for plan in plans:
        net = plan["net"]
        for id, homes in plan["homes"].items():
            if id[0] != kind:
                continue
            e = id[1] if kind == "e" else net.fast_street[id[1]]
            if net.street[e] is None:
                continue
            key = net.street[e]
            if kind == "n":  # crossings of one street within 60 m of each other are one place
                x, y = net.x[id[1]], net.y[id[1]]
                key = next((k for k in found if k[0] == key and math.hypot(k[1] - x, k[2] - y) <= 60), (key, x, y))
            o = found.setdefault(key, {"street": net.street[e], "homes": set(), "schools": set(), "speed": 0, "ids": set(), "level": 0})
            o["homes"].update(homes)
            o["schools"].add(plan["school"])
            o["ids"].add(id[1])
            o["speed"] = max(o["speed"], net.speed[e])
            if kind == "n":
                o["level"] = max(o["level"], int(net.cross[id[1]]))
    people = plans[0]["people"] if plans else []
    rows = [{"Street": o["street"], "People": float(sum(people[h] for h in o["homes"])), "Schools": len(o["schools"]), "Estimated car speed (km/h)": round(float(o["speed"])), "ids": o["ids"], "level": o["level"]} for o in found.values()]
    return pd.DataFrame(rows, columns=["Street", "People", "Schools", "Estimated car speed (km/h)", "ids", "level"]).sort_values("People", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- one part of one street


def part_of_street(net, edge, around=100):
    """What is known about about 200 m of one street, centred on one piece of it."""
    at = net.line(edge).interpolate(0.5, normalized=True)
    if not hasattr(net, "_tree"):
        net._shapes = np.array([net.line(e) for e in range(len(net.a))], object)
        net._tree = shapely.STRtree(net._shapes)
    near = net._tree.query(at, predicate="dwithin", distance=around)
    near = [int(e) for e in near if net.street[e] == net.street[edge] and net.main[e] == net.main[edge] and net.kind[e] not in (NO_CARS, ACROSS)]
    if net.street[edge] is None:  # streets with no name are only the same street if they touch
        joined, nodes, grew = {edge}, {net.a[edge], net.b[edge]}, True
        while grew:
            grew = False
            for e in near:
                if e not in joined and (net.a[e] in nodes or net.b[e] in nodes):
                    joined.add(e)
                    nodes |= {net.a[e], net.b[e]}
                    grew = True
        near = sorted(joined)
    near = near or [edge]
    metres, width = net.length[near], net.width[near]
    known, long = np.isfinite(width), metres >= 15
    steep = np.abs(net.height[net.a[near]] - net.height[net.b[near]]) / metres.clip(1)
    levels, spots = [], []
    for e in near:
        if net.kind[e] == MAIN:
            for n in (net.a[e], net.b[e]):
                if math.hypot(net.x[n] - at.x, net.y[n] - at.y) > around:
                    continue
                levels.append(int(net.cross[n]))
                if net.cross[n] == 1 and all(math.hypot(net.x[n] - x, net.y[n] - y) > 60 for x, y in spots):
                    spots.append((net.x[n], net.y[n]))
    return {"name": net.name(edge), "main": bool(net.main[edge]), "speed": round(float(net.speed[near].max())), "limit": round(float(net.limit[near].max())), "steep": float(steep[long].max()) if long.any() else 0.0,
            "width": float(np.average(width[known], weights=metres[known])) if known.any() else None, "marked": len(spots), "lights": 0 in levels}


def suggestions(part, rules, works=Works(), crossing=None):
    """What to test, improve and build here. `crossing` is 1 (marked) or 2 (nothing mapped) for a crossing.

    From the Global Street Design Guide, Designing Streets for Kids and How to Implement Street Transformations (GDCI).
    """
    steep, humps = part["steep"] > 0.08, "Speed cushions, which let buses pass."
    if steep:
        humps = "Narrowings and anti-slip surface. It is too steep for humps."
    if crossing is not None:
        test = ["Measure speeds for a week.", "Count where people cross, to choose the place." if crossing == 2 else "Mark an island in the middle and tighter corners with cones.", "Remove parking within 6 to 8 m."]
        improve = ["Mark a crossing with a temporary island, only once cars slow down or with traffic lights." if crossing == 2 else "Make the island with modular kerbs, at least 1.8 m deep.", "Extend the pavement with paint and posts, for a shorter crossing."]
        build = ["Traffic lights. It is too steep for a raised crossing." if steep else ("A raised crossing" if crossing == 2 else "Raise the crossing") + " with traffic lights.", "Replace paint and posts with a permanent island and kerbs."]
        goal = f"{rules.safe_crossing:.0f} km/h or less, or traffic lights"
    elif part["speed"] > works.up_to:
        test = ["Measure speeds, and count people walking and cycling.", "Do not rely on cones or paint to protect children beside these cars."]
        improve = ["Narrow the entrance to the built-up area with paint, signs and islands, so cars slow down before it.", "Review the speed limit with whoever manages the road."]
        build = ["A path separated from the cars, for walking and cycling.", "Traffic lights wherever that path crosses the road."]
        goal = None
    elif part["main"]:
        crossing_text = "Remove parking within 6 to 8 m of the crossings and mark an island with cones." if part["marked"] else None if part["lights"] else "Count where people cross, to choose the place for a crossing."
        test = ["Measure speeds here for a week.", "Narrow each lane to 3 m with cones (3.3 m with buses) and measure again.", crossing_text]
        improve = ["Fix the 3 m lanes with paint and flexible posts.", "Make the island with modular kerbs, at least 1.8 m deep." if part["marked"] else None, humps]
        build = [f"{'Add traffic lights to' if steep else 'Raise'} the crossings{'' if steep else ' and add traffic lights'}." if part["marked"] else None if part["lights"] else "A crossing with traffic lights, less than 200 m from the next one.", "Replace paint and posts with permanent islands and kerbs."]
        if part["width"] and part["width"] <= 60:
            build.append("Wider pavements and protected bike tracks: judging by the distance between buildings, there may be room." if part["width"] >= 17.4 else "Wider pavements first: there may be no room for bike tracks as well.")
        goal = f"{rules.safe_main:.0f} km/h or less along the street, and {rules.safe_crossing:.0f} km/h or less at crossings without lights"
    else:
        test = ["Measure speeds for a week. If the goal is already met, this street needs no works.", "Mark an S-shaped path for cars with cones and measure again.", "Remove parking within 6 to 8 m of corners."]
        improve = ["Alternate parking from side to side, with planters and posts, to keep the S shape.", "Tighten corners with paint and posts.", humps]
        build = ["Permanent narrowings with a wider pavement." if steep else "Raised crossings at the entrance to the street and at junctions.", "Wider pavements and trees in the space gained."]
        goal = f"{rules.safe_small:.0f} km/h or less"
    return {"Test (hours or days, €)": [t for t in test if t], "Improve (weeks to months, sometimes years, €€)": [t for t in improve if t], "Build (years, to last, €€€€€)": [t for t in build if t]}, goal


def describe_part(net, part, works=Works(), people=None, crossing=None, heading=""):
    """The text shown when a street on the map is clicked."""
    steps, goal = suggestions(part, net.rules, works, crossing)
    facts = [f"Up to <b>{people:,.0f} people</b> pass here on their quickest route to this school." if people is not None and people >= 10 else None,
             f"Cars reach about <b>{part['speed']} km/h</b> (limit: {part['limit']}). This is an estimate, not a measurement.",
             {None: None, 1: "There is a marked crossing, but no traffic lights nearby.", 2: f"No crossing is mapped within {net.rules.crossing_near:.0f} m."}[crossing],
             f"It is steep: about {part['steep']:.0%}." if part["steep"] > 0.08 else None,
             f"Buildings are about {part['width']:.0f} m apart." if part["width"] and part["width"] <= 60 else None]
    items = lambda texts: "<ul style='margin:2px 0 8px;padding-left:18px'>" + "".join(f"<li>{t}</li>" for t in texts if t) + "</ul>"
    title = f"{'Crossing: ' if crossing is not None else ''}{escape(part['name'])}"
    return f"<div style='font:13px sans-serif'><b style='font-size:15px'>{title}</b><br>{heading}{items(facts)}" + "".join(f"<b>{t}</b>{items(a)}" for t, a in steps.items()) + (f"<b>Goal:</b> {net.rules.percentile:.0f} in 100 cars at {goal}." if goal else "") + "</div>"
