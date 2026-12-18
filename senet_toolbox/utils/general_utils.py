import datetime
import importlib.resources as pkg_resources
import json
import math
from pathlib import Path
from typing import List

import pandas as pd

import senet_toolbox.static_data


def load_lut(lut_path: Path = None):
    if lut_path is None:
        # Load the WorldCover10m lookup table from the package data directory
        lut_path = pkg_resources.files(senet_toolbox.static_data).joinpath(
            "WorldCover10m_2020_LUT.csv"
        )
        lut_path = Path(lut_path)

    with lut_path.open("r") as file:
        lut = pd.read_csv(file, sep=";")
    return lut


def dump_area_date_info(date: datetime.date, bbox: List, out_dir: str | Path):
    """Dumps area information to a Json file."""
    # Serialize to a JSON-compatible format

    date_str = (
        None if date is None else date if isinstance(date, str) else date.isoformat()
    )

    data = {
        "date": date_str,
        "bbox": bbox,
    }

    # Save to file
    with open(Path(out_dir) / "params.json", "w") as f:
        json.dump(data, f)


def read_area_date_info(dir: str | Path) -> dict:
    """Reads area information from a Json file."""
    with open(Path(dir) / "params.json", "r") as f:
        data = json.load(f)

    # Parse values
    if data.get("date") is not None:
        date = datetime.date.fromisoformat(data["date"])
    else:
        date = None
    bbox = data["bbox"]
    return date, bbox


def pad_bbox(bbox: List, min_area_km2: float = 2500) -> List:
    """Pad a bbox [west, south, east, north] (degrees) equally on all sides so that it covers
    at least min_area_km2. Returns the bbox unchanged if it is already large enough."""
    earth_radius_km = 6371.0088

    def area_km2(west, south, east, north):
        return (earth_radius_km ** 2 * math.radians(east - west)
                * (math.sin(math.radians(north)) - math.sin(math.radians(south))))

    west, south, east, north = bbox
    if area_km2(west, south, east, north) >= min_area_km2:
        return list(bbox)

    # Padding (km) on each side so that (width + 2 * pad) * (height + 2 * pad) = min_area_km2
    km_per_deg_lat = math.radians(earth_radius_km)
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians((south + north) / 2))
    width = (east - west) * km_per_deg_lon
    height = (north - south) * km_per_deg_lat
    pad = (-(width + height) + math.sqrt((width + height) ** 2 - 4 * (width * height - min_area_km2))) / 4

    # Convert to degrees and grow slightly if needed, since the scale of a degree of longitude
    # varies with latitude
    while True:
        padded = [west - pad / km_per_deg_lon, south - pad / km_per_deg_lat,
                  east + pad / km_per_deg_lon, north + pad / km_per_deg_lat]
        if area_km2(*padded) >= min_area_km2:
            return padded
        pad *= 1.001
