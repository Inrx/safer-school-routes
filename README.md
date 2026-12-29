# Safer ways to school, for any city or parish

A [marimo](https://marimo.io) notebook that shows which schools have safe walking and cycling routes, what is dangerous on the others, and which streets to change first.

Type the name of a city, choose all of it or only some of its parishes, and press **Calculate**.

It is the customizable sibling of [a-caminho-da-escola-setubal](https://github.com/Inrx/a-caminho-da-escola-setubal), a website about Setúbal, Portugal. Both use the same rules, and a test checks that they give the same numbers.

## Start

You need [uv](https://docs.astral.sh/uv/).

```bash
uv run marimo run notebook.py
```

To see and change the code as well:

```bash
uv run marimo edit notebook.py
```

You can also choose the place in the command. Separate areas with a semicolon.

```bash
uv run marimo run notebook.py -- --place "Setúbal, Portugal" --areas "Sado" --modes walk --run
```

The first calculation of a place downloads its streets and buildings, which can take a few minutes. They are kept in `cache/`, so the next time is quicker.

## What you can change

| What | Examples |
|---|---|
| Place | Any city, town or municipality, or some of its parishes, districts or neighbourhoods |
| Schools | Schools, kindergartens, colleges, universities, or your own list (CSV with `name`, `lat`, `lon`). Leave some out by name |
| Speed limits | The general limits of the country, used where the map has none |
| Car speeds | The typical speed on small streets, the effect of width, and which percentile to judge by |
| What is safe | Speeds for small streets, main streets and crossings, and whether traffic lights are needed |
| Trips | Walking and cycling times, speeds, and how much longer a safe route may take |
| Who counts | People just outside the area, and the minimum number of people for a percentage |
| Works | Metres of street in the first and second step |

## What you get

- A table and a map of all schools, with the share of people nearby who have a safe route.
- The area around one school from which there is a safe route, for two different times.
- A route from any street to any school, with every danger and what could fix it.
- A plan for each school in phases: test, improve, build. Click any street on the map to see what to change there.
- Files to download: a CSV for spreadsheets and a GeoJSON for QGIS.

## Files

- `notebook.py` is the notebook: choices, tables and maps.
- `school_routes.py` downloads the data and holds all the rules and calculations.
- `route_maps.py` draws the maps.
- `tests/` compares the results with the Setúbal website. Run them with `uv run pytest`.

## Limits

- **Car speeds are estimated, not measured.** The starting values rely on studies from Portugal and the UK.
- General speed limits are filled in for Portugal, Spain, France, Italy, Germany, the Netherlands and the United Kingdom. Check them, and enter your own for other countries.
- The population map does not cover every country. The notebook says so if it finds nobody.
- Results depend on how complete OpenStreetMap is in that place.
- There is no crash data. Suggestions are a starting point for a site visit, not a design.

## Privacy

The place name goes to OpenStreetMap's search, and the area's outline to its download server. Map backgrounds come from OpenStreetMap, which can see which area you look at. The starting street or coordinates of a route are not sent as text to anyone, and are only used on your computer.

## Data and credits

- Streets, schools, buildings and crossings: © OpenStreetMap contributors, under the Open Database License (ODbL).
- Terrain: Copernicus GLO-30.
- Population: Meta and CIESIN high resolution population map.
- Street design: Global Street Design Guide and Designing Streets for Kids (Global Designing Cities Initiative).
