"""Enumerate the installed build's RTX settings relevant to render determinism."""
import json
import re

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb  # noqa: E402  (must follow SimulationApp)

settings = carb.settings.get_settings()


def walk(node, prefix):
    out = {}
    if isinstance(node, dict):
        for key, value in node.items():
            out.update(walk(value, f'{prefix}/{key}'))
    else:
        out[prefix] = node
    return out


everything = {}
for root in ('/rtx', '/omni/replicator', '/app/renderer'):
    try:
        everything.update(walk(settings.get(root), root))
    except Exception as exc:  # noqa: BLE001
        everything[f'{root}<error>'] = repr(exc)

pattern = re.compile(
    r'seed|sample|spp|accum|denois|cache|adaptive|temporal|dlss|noise|reset|subframe|'
    r'histogram|exposure|tonemap|firefly|clamp', re.I)
hits = {k: v for k, v in sorted(everything.items()) if pattern.search(k)}

report = {'total_keys': len(everything), 'matched': len(hits), 'settings': hits}
with open('/data/scratch/cseo/probe_rtx_settings.json', 'w') as stream:
    json.dump(report, stream, indent=1, default=str)

print('TOTAL KEYS', len(everything), 'MATCHED', len(hits), flush=True)
for key, value in hits.items():
    print(f'  {key} = {value!r}', flush=True)

app.close()
