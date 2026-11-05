"""Retain full GSHHG shoreline data and select its full-resolution shape products."""

import argparse
import re
import shutil
import zipfile
from pathlib import Path
from urllib.parse import urljoin

from observatory.layout import package_root

study = package_root()
from observatory.common import atomic_json, fetch_directory, sha256
from observatory.inputs import fetch


def main(root):
    directory = fetch_directory(root, "surfaces") / "shorelines"
    url = "https://www.soest.hawaii.edu/pwessel/gshhg/"
    source = fetch(url, directory / "source.html")
    page = (directory / "source.html").read_text()
    archives = sorted(
        set(
            link.replace("http://", "https://", 1)
            for link in re.findall(r'href=["\']([^"\']*gshhg-shp-[^"\']+\.zip)["\']', page)
            if link.startswith(("https://", "http://"))
        )
    )
    if len(archives) != 1:
        raise ValueError(f"expected one official GSHHG shapefile release, discovered {archives}")
    archive = fetch(
        urljoin(url, archives[0]),
        directory / Path(archives[0]).name,
        {"role": "complete original shoreline archive", "license": "LGPL version 3 or earlier, per retained README", "source_page": source},
    )
    readme = fetch(urljoin(url, "README.TXT"), directory / "README.TXT")
    files = []
    with zipfile.ZipFile(archive["path"]) as packed:
        for member in packed.infolist():
            if member.is_dir():
                continue
            name = Path(member.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("shoreline archive contains unsafe extraction path")
            if not re.search(r"GSHHS_f_L[1-6]\.(?:shp|shx|dbf|prj)$", name.name) and name.suffix.lower() not in (".txt", ".md"):
                continue
            target = directory / "extracted" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                temporary = target.with_name(target.name + ".partial")
                with packed.open(member) as src, temporary.open("wb") as dest:
                    shutil.copyfileobj(src, dest)
                temporary.replace(target)
            if target.stat().st_size != member.file_size:
                raise ValueError("shoreline extraction size mismatch")
            files.append({"path": str(target), "sha256": sha256(target), "bytes": target.stat().st_size, "archive_member": member.filename})
    atomic_json(
        directory / "manifest.json",
        {
            "source": source,
            "archive": archive,
            "readme": readme,
            "files": files,
            "selection": "full-resolution shorelines, all hierarchy levels; complete source archive retained",
            "limitations": "source vintage and registration uncertainty retained; not a daily coastline reconstruction",
        },
    )
    print(f"Shoreline sources ready files={len(files)} manifest={directory}/manifest.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    main(parser.parse_args().attempt)
