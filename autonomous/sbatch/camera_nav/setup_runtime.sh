#!/bin/bash
# Build the per-member runtime root from the read-only kit: verify every kit file against its sha256, copy the
# iteration-2 tree (o2) and the Python extras (pydeps), write the container's python wrapper, and put the detectors
# and landmark catalog where the code expects them (the clone's camera_nav/data, which git ignores).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
echo "kit $CNAV_KIT -> runtime root $CNAV_ROOT, code $CNAV_CODE, work $CNAV_WORK"
[ -r "$CNAV_KIT/SHA256SUMS" ] || { echo "kit not readable at $CNAV_KIT (set CNAV_KIT)"; exit 1; }
echo "verifying $(wc -l < "$CNAV_KIT/SHA256SUMS") kit files"
(cd "$CNAV_KIT" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$CNAV_ROOT/kit/cache" "$CNAV_ROOT/kit/data" "$CNAV_ROOT/kit/logs" "$CNAV_ROOT/runs" "$CNAV_CODE/data"
# The kit copies are read-only, so an earlier copy is made writable before it is replaced (setup can be re-run).
for d in o2 pydeps; do
  for p in "$CNAV_ROOT/$d.partial" "$CNAV_ROOT/$d"; do [ ! -e "$p" ] || chmod -R u+w "$p"; done
  rm -rf "$CNAV_ROOT/$d.partial"; cp -a "$CNAV_KIT/$d" "$CNAV_ROOT/$d.partial"
  rm -rf "$CNAV_ROOT/$d"; mv "$CNAV_ROOT/$d.partial" "$CNAV_ROOT/$d"
done
cp -f "$CNAV_KIT"/data/* "$CNAV_CODE/data/"
cat > "$CNAV_ROOT/isaacpy.sh" <<'WRAP'
#!/bin/bash
# Isaac python with bundled torch + CUDA libs, iteration-2 nvdiffrast, and usd-core.
export PYTHONPATH=/root/o2/native-raster-deps:/root/o2:/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle:/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle:/root/pydeps:/root/v3
exec /isaac-sim/python.sh "$@"
WRAP
chmod +x "$CNAV_ROOT/isaacpy.sh"
mkdir -p "$CNAV_WORK/mission/runs" "$CNAV_WORK/frames" "$CNAV_WORK/out" "$CNAV_WORK/logs"
du -sh --apparent-size "$CNAV_ROOT/o2" "$CNAV_ROOT/pydeps" "$CNAV_CODE/data"
echo "runtime ready"
