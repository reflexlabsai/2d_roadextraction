import argparse
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
parser.add_argument("--polygon", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--layer", default=None)
args = parser.parse_args()

print("Loading road polygons...")

roads = gpd.read_file(args.polygon, layer=args.layer)

if roads.empty:
    raise RuntimeError("Road polygon dataset is empty")

if roads.crs is None:
    raise RuntimeError("Road polygons have no CRS")

with rasterio.open(args.image) as src:

    if src.crs is None:
        raise RuntimeError("Image has no CRS")

    print("Image CRS:", src.crs)
    print("Polygon CRS:", roads.crs)
    print("Image resolution:", src.res)

    roads = roads.to_crs(src.crs)

    roads = roads[
        roads.geometry.notna() &
        ~roads.geometry.is_empty
    ].copy()

    roads.geometry = roads.geometry.make_valid()

    roads = roads.explode(ignore_index=True)

    roads = roads[
        roads.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        )
    ]

    extent = box(*src.bounds)

    roads = roads[
        roads.geometry.intersects(extent)
    ]

    if roads.empty:
        raise RuntimeError(
            "No road polygons overlap the image"
        )

    print("Overlapping polygons:", len(roads))

    profile = src.profile.copy()

    profile.update(
        driver="GTiff",
        count=1,
        dtype="uint8",
        compress="lzw",
        tiled=True,
        blockxsize=512,
        blockysize=512,
        nodata=None,
        BIGTIFF="IF_SAFER"
    )

    road_pixels = 0

    with rasterio.open(
        args.output, "w", **profile
    ) as dst:

        for _, window in dst.block_windows(1):

            transform = src.window_transform(window)

            bounds = rasterio.windows.bounds(
                window, src.transform
            )

            indices = roads.sindex.query(
                box(*bounds),
                predicate="intersects"
            )

            shapes = [
                (roads.geometry.iloc[i], 1)
                for i in indices
            ]

            height = int(window.height)
            width = int(window.width)

            if shapes:
                mask = rasterize(
                    shapes,
                    out_shape=(height, width),
                    transform=transform,
                    fill=0,
                    dtype="uint8",
                    all_touched=False
                )
            else:
                import numpy as np
                mask = np.zeros(
                    (height, width),
                    dtype="uint8"
                )

            road_pixels += int(mask.sum())

            dst.write(mask, 1, window=window)

    print("Road pixels:", road_pixels)

    if road_pixels == 0:
        raise RuntimeError(
            "Generated mask contains no road pixels"
        )

print("Road mask saved:", args.output)
