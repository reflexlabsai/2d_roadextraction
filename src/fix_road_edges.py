from pathlib import Path

import fiona

from shapely.geometry import (
    shape,
    mapping,
    MultiLineString
)

from tqdm import tqdm

gpkg = Path("outputs/OrthoB_07/roads.gpkg")

if not gpkg.exists():
    raise FileNotFoundError(gpkg)

layers = fiona.listlayers(gpkg)

print("Available layers:", layers)

if "road_surfaces" not in layers:
    raise RuntimeError("Road surface layer is missing")

records = []

# STEP 1: Read road polygons.

with fiona.open(
    gpkg,
    layer="road_surfaces"
) as src:

    crs_wkt = src.crs_wkt

    for feature in tqdm(src, desc="Reading road polygons"):

        if feature["geometry"] is None:
            continue

        polygon = shape(feature["geometry"])

        if polygon.is_empty:
            continue

        if polygon.geom_type == "Polygon":

            lines = [
                polygon.exterior,
                *polygon.interiors
            ]

        elif polygon.geom_type == "MultiPolygon":

            lines = []

            for poly in polygon.geoms:

                lines.append(poly.exterior)
                lines.extend(poly.interiors)

        else:
            continue

        edge = MultiLineString(lines)

        records.append({
            "geometry": mapping(edge),
            "properties": {
                "road_id": int(
                    feature["properties"]["road_id"]
                ),
                "length_m": float(edge.length)
            }
        })

# IMPORTANT:
# Reading connection is now closed.

print("Road boundaries prepared:", len(records))

if not records:
    raise RuntimeError("No road boundaries generated")

# STEP 2: Remove incomplete road edge layer.

if "road_edges" in fiona.listlayers(gpkg):

    fiona.remove(
        gpkg,
        layer="road_edges",
        driver="GPKG"
    )

# STEP 3: Write road boundaries.

schema = {
    "geometry": "MultiLineString",
    "properties": {
        "road_id": "int",
        "length_m": "float"
    }
}

with fiona.open(
    gpkg,
    mode="w",
    driver="GPKG",
    layer="road_edges",
    schema=schema,
    crs_wkt=crs_wkt
) as dst:

    for start in tqdm(
        range(0, len(records), 500),
        desc="Writing road boundaries"
    ):

        dst.writerecords(
            records[start:start + 500]
        )

print("=" * 50)
print("ROAD EXTRACTION COMPLETED")
print("Total road boundaries:", len(records))
print("Output:", gpkg.resolve())
print("Layers:", fiona.listlayers(gpkg))
print("=" * 50)
