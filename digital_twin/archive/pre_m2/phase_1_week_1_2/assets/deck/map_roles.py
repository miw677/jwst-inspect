"""Recover, from the archived Maya authoring scene, the role each source image played in the original shading network. The overlay binds every recovered map to a single shader input; this establishes what the original network actually asked each image to do, which is the evidence for the shading limitation reported for week 2."""
import collections
import hashlib
import json
import os
import re
import time
from pathlib import Path

P1_ROOT = Path(os.environ.get("DT_P1_P1_ROOT", "/data/groups/digital_twin/phase_1_week_1_2"))
MAYA_SCENE = Path(os.environ.get("DT_P1_MAYA_SCENE", "/data/shared/raw/jwst_geometry/model_a/src/James Webb Space Telescope.mb"))
MANIFEST = Path(os.environ.get("DT_P1_RAW_MANIFEST", "/data/shared/raw/jwst_geometry/model_a/manifest.json"))
OUT = Path(os.environ.get("DT_P1_MAP_ROLES_OUT", str(P1_ROOT / "assets" / "deck" / "map_roles.json")))
# Maya binary is an IFF container: node names follow a CREA tag, and a file node's image path follows its own name.
NODE_TAG = os.environ.get("DT_P1_MAYA_NODE_TAG", "CREA").encode()
LOOKBEHIND = int(os.environ.get("DT_P1_MAYA_LOOKBEHIND", "600"))
IMAGE_PATTERN = re.compile(rb"sourceimages/(09_jwst_a_[A-Za-z0-9_]+)\.(iff|hdr)")
NAME_PATTERN = re.compile(rb"[ -~]{4,64}")
# the authoring scene names each file node for the input it drives; these prefixes are the network's own vocabulary
ROLE_TOKENS = json.loads(os.environ.get("DT_P1_MAYA_ROLE_TOKENS", json.dumps({"_bump": "bump", "_refl": "reflection", "_color": "colour"})))


def sha256_file(path, chunk_bytes=1 << 20):
    """Return the sha256 hex digest of a file read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(node):
    """Role of a file node, read from the name the original author gave it."""
    for token, role in ROLE_TOKENS.items():
        if token in node:
            return role
    return "unclassified"


def main():
    assert MAYA_SCENE.is_file(), f"{MAYA_SCENE} is not present; extract the authoring archive first"
    t0 = time.time()
    size = MAYA_SCENE.stat().st_size
    print(f"map_roles: reading {MAYA_SCENE.name}, {size} bytes, last modified {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(MAYA_SCENE.stat().st_mtime))}", flush=True)
    data = MAYA_SCENE.read_bytes()
    print(f"map_roles: loaded in {time.time() - t0:.1f}s, scanning for file-texture references", flush=True)

    roles = collections.defaultdict(collections.Counter)
    nodes = collections.defaultdict(set)
    unresolved = 0
    for match in IMAGE_PATTERN.finditer(data):
        image = match.group(1).decode()
        window = data[max(match.start() - LOOKBEHIND, 0):match.start()]
        cut = window.rfind(NODE_TAG)
        found = NAME_PATTERN.search(window[cut + len(NODE_TAG):]) if cut >= 0 else None
        if not found:
            unresolved += 1
            continue
        node = found.group(0).decode()
        roles[image][classify(node)] += 1
        nodes[image].add(node)

    references = sum(sum(c.values()) for c in roles.values())
    assert references, "no file-texture reference resolved to a node; the scan found nothing to report"
    print(f"map_roles: {references} reference(s) across {len(roles)} image(s), {unresolved} unresolved", flush=True)

    records = []
    for image in sorted(roles):
        counts = dict(roles[image])
        primary = max(counts, key=counts.get)
        records.append({"image": image, "primary_role": primary, "role_counts": counts,
                        "references": sum(counts.values()), "file_nodes": sorted(nodes[image])})
        print(f"map_roles: {image:34s} {primary:12s} {counts}", flush=True)

    by_role = collections.Counter(r["primary_role"] for r in records)
    print(f"map_roles: primary roles {dict(by_role)}", flush=True)

    payload = {
        "purpose": "role each recovered source image played in the archived Maya shading network, read from the file-node names the original author used",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {"path": str(MAYA_SCENE), "bytes": size, "sha256": sha256_file(MAYA_SCENE),
                   "provenance": json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else None},
        "method": {"container": "Maya binary, IFF chunked", "node_tag": NODE_TAG.decode(),
                   "lookbehind_bytes": LOOKBEHIND, "role_tokens": ROLE_TOKENS,
                   "rule": "each file-texture path is attributed to the nearest preceding node name, and the role is read from that name"},
        "totals": {"references_resolved": references, "references_unresolved": unresolved,
                   "images": len(records), "images_by_primary_role": dict(by_role)},
        "images": records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"map_roles: wrote {OUT} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
