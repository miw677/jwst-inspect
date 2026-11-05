import json
import re
import sys
from pathlib import Path

from observatory.common import atomic_json, fetch_directory
from observatory.inputs import fetch
from observatory.layout import package_root

root = Path(sys.argv[1])
raw = fetch_directory(root, "surfaces")
records = []
page_url = "https://science.nasa.gov/earth/earth-observatory/blue-marble-next-generation/base-map/"
fetch(page_url, raw / "blue_marble_source.html")
links = re.findall(r"href=[\"\']([^\"\']+)", (raw / "blue_marble_source.html").read_text())
urls = list(dict.fromkeys(u for u in links if "3x21600x21600" in u and u.endswith("_geo.tif")))
if len(urls) != 96:
    raise ValueError(f"expected full monthly global tile collection, discovered {len(urls)}")
# Fetch the selected month's full source tiles before the other seasons.
month = json.loads((package_root() / "config/observatory/observatory.json").read_text())["epoch_utc"][5:7]
urls.sort(key=lambda u: (f"2004{month}." not in u, u))
for u, n in [
    ("https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/lroc_color_poles.tif", "moon_color.tif"),
    ("https://svs.gsfc.nasa.gov/vis/a000000/a004700/a004720/ldem_64.tif", "moon_height_km.tif"),
    ("https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_bed_elev_gtif/ETOPO_2022_v1_60s_N90W180_bed.tif", "earth_global_height_m.tif"),
]:
    records.append(fetch(u, raw / n, {"role": "surface source", "license": "NASA/NOAA public science data; retain source credits"}))
    atomic_json(raw / "manifest.json", records)
for url in urls:
    records.append(
        fetch(
            url,
            raw / "earth" / url.rsplit("/", 1)[-1],
            {"role": "Blue Marble monthly land reference, 2004; not daily weather", "license": "NASA Earth Observatory"},
        )
    )
    atomic_json(raw / "manifest.json", records)
