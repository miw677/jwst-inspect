"""Share read-only access checks between the web interface, CLI and exports."""
from collections import Counter
import ast
import hashlib
import io
import json
from .config import contained, digest, load_config, reference_status, read_json
from .catalog import load_catalog
from .results import load_reports
from .splits import load_registries
from .mask_mapping import integer_labels, validate_map_schema
from .setup_catalog import load_setup

class Dashboard:
    def __init__(self, config=None, overlay=None):
        self.config = load_config(config, overlay)
        self.families, registries, registry_errors = load_registries(self.config)
        self.items, datasets, catalog_errors = load_catalog(self.config, registries)
        conflicts = []
        ancestry = {}
        for family in self.families:
            for field, value in (family.get('lineage') or {}).items():
                if value is not None:
                    ancestry.setdefault((field, value), set()).add(family['role'])
        if any(len(roles) > 1 for roles in ancestry.values()):
            conflicts.append('Cross-registry causal ancestry appears in multiple roles; bound content is withheld')
        source_roles = {}
        for item in self.items.values():
            source_roles.setdefault(item['source_identity'], set()).add(item['public']['role'])
        duplicate_conflicts = {key for key, roles in source_roles.items() if len(roles) > 1}
        if duplicate_conflicts:
            conflicts.append('Source capture counterparts cross roles; content withheld')
        groups = {}
        for item in self.items.values():
            row = item['public']
            if row.get('flight'):
                groups.setdefault(row['flight'], set()).add(row['role'])
        flights = {flight for flight, roles in groups.items() if len(roles) > 1}
        if flights:
            conflicts.append('Whole-flight membership crosses roles: ' + ', '.join(sorted(flights)))
        for item in self.items.values():
            row = item['public']
            if item['source_identity'] in duplicate_conflicts or row.get('flight') in flights or (conflicts and row.get('registry')):
                row.update(protected=True, slots=[], access_reason='Conflicting split/flight ancestry; content withheld')
                item['assets'] = {}
        reports, metric_errors = load_reports(self.config)
        self.state = {'schema_version': 'g2_dashboard_index_v1', 'config_sha256': self.config['_sha256'],
            'mode': 'read_only', 'references': reference_status(self.config), 'settings': self.config['settings'],
            'policy_trajectory': self.config['policy_trajectory'], 'generation_workspace': self.config.get('generation_workspace', {}), 'datasets': datasets, 'families': self.families,
            'reports': reports, 'errors': registry_errors + catalog_errors + metric_errors + conflicts,
            'setup': load_setup(self.config), 'model_workspace': self.config.get('model_workspace', {}),
            'counts': {'frames': len(self.items), 'roles': dict(Counter(i['public']['role'] for i in self.items.values()))}}

    def summary(self):
        return self.state

    def frames(self, dataset=None, offset=0, limit=50):
        selected = [item['public'] for item in self.items.values() if dataset is None or item['public']['dataset'] == dataset]
        return {'total': len(selected), 'offset': offset, 'items': selected[offset:offset + limit]}

    def image(self, ident, slot, overlay=None):
        item = self.items.get(ident)
        if item is None:
            raise ValueError('Unknown capture')
        if item['public']['protected']:
            raise PermissionError(item['public']['access_reason'])
        assets = item['assets']
        if slot not in assets:
            raise ValueError('Image slot unavailable')
        dataset = next(d for d in self.config['datasets'] if d['id'] == item['public']['dataset'])
        roots = [dataset['root']]
        if slot == 'raster' and item.get('raster_source'):
            roots.append(item['raster_source']['root'])
        path = contained(assets[slot], roots)
        if path != assets[slot]:raise ValueError('Image binding changed since indexing')
        if slot.startswith('prediction_'):
            binding = item['prediction_bindings'][slot]
            if digest(path) != binding['sha256']:raise ValueError('Prediction asset changed')
        content = path.read_bytes()
        source_sha = hashlib.sha256(content).hexdigest()
        if slot == 'raster' and path.suffix == '.npy':
            import numpy as np
            from PIL import Image
            source = item['raster_source']
            contract_path = contained(source['display_contract'], self.config['data_roots'])
            if digest(contract_path) != source['display_contract_sha256']:
                raise ValueError('Raster display contract changed since indexing')
            gain = read_json(contract_path)['gain']
            if not np.isfinite(gain) or gain <= 0:
                raise ValueError('Invalid Raster display gain')
            array = np.load(io.BytesIO(content), allow_pickle=False)
            if array.ndim != 3 or array.shape[-1] != 4 or not np.isfinite(array).all():
                raise ValueError('Invalid Raster HDR buffer')
            rgb = np.maximum(array[..., :3], 0)
            linear = np.clip(np.log1p(rgb) / np.log1p(1 / gain), 0, 1)
            srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
            image = Image.fromarray(np.round(srgb * 255).astype('uint8'), mode='RGB')
            stream = io.BytesIO(); image.save(stream, format='PNG'); content = stream.getvalue()
            source_sha = hashlib.sha256((source_sha + source['display_contract_sha256']).encode()).hexdigest()
        if overlay:
            if overlay not in ('gt', 'prediction_rt', 'prediction_pt', 'prediction_raster') or overlay not in assets:
                raise ValueError('Requested overlay is unavailable')
            if slot not in ('rt', 'pt', 'raster'):
                raise ValueError('Overlay base must be RGB')
            if overlay.startswith('prediction_') and overlay.removeprefix('prediction_') != slot:
                raise ValueError('Prediction renderer does not match RGB')
            if overlay.startswith('prediction_'):
                gt_sha=item['mapping_pin']
                if not gt_sha or gt_sha != dataset.get('prediction_class_mapping_sha256'):
                    raise ValueError('Prediction/GT class-map compatibility unknown or incompatible')
                if digest(assets[overlay]) != item['prediction_bindings'][overlay]['sha256']:
                    raise ValueError('Prediction asset changed')
            from PIL import Image
            base = Image.open(io.BytesIO(content)).convert('RGBA')
            mask_path = contained(assets[overlay], [dataset['root']])
            mask_bytes = mask_path.read_bytes()
            mask = Image.open(io.BytesIO(mask_bytes))
            if mask.size != base.size:
                raise ValueError('Overlay requires same-resolution images')
            alpha = self.config['display']['overlay_alpha']
            mapping_sha = ''
            if mask.mode in ('RGB', 'RGBA'):
                if dataset['format']=='flight':raise ValueError('Native flight GT requires integer component IDs')
                mapping_path = item.get('mapping') if overlay == 'gt' else None
                if not mapping_path:
                    raise ValueError('Colorized mask requires its recorded class-map sidecar')
                mapping_path = contained(mapping_path, [dataset['root']])
                if 'gt_class_mapping_sha256' in dataset or 'gt_class_mapping_sha256_by_frame' in dataset:
                    if not item['mapping_pin'] or digest(mapping_path)!=item['mapping_pin']:
                        raise ValueError('Colorized mask requires matching pinned GT class map')
                mapping = read_json(mapping_path)
                validate_map_schema(mapping,dataset['format'])
                if mapping.get('colorized') is not True:
                    raise ValueError('Mask colorization is not declared by its class map')
                recorded = {ast.literal_eval(key): value for key, value in mapping['classes'].items()}
                mask = mask.convert('RGBA')
                labels = set(mask.getdata())
                if not labels <= set(recorded):
                    raise ValueError('Mask contains colors absent from the recorded class map')
                colors = {label: (*label[:3], round(255 * alpha) if recorded[label].get('contract_id') not in (None, 0) else 0) for label in labels}
                mapping_sha = digest(mapping_path)
            elif mask.mode in ('L', 'I', 'I;16', 'P'):
                mapping_path = item.get('mapping')
                if not mapping_path or not mapping_path.is_file():
                    raise ValueError('Integer mask class-map compatibility unknown; overlay withheld')
                mapping_path = contained(mapping_path,[dataset['root']])
                mapping_sha = digest(mapping_path)
                if item['mapping_pin'] != mapping_sha:
                    raise ValueError('Integer mask requires matching pinned GT class map')
                mapping = read_json(mapping_path)
                allowed = integer_labels(mapping,mapping_path,item['public']['frame'],mask.size,dataset['format'])
                if not allowed or not set(mask.getdata()) <= allowed:
                    raise ValueError('Mask labels absent from pinned class map')
                colors = {}
                for label in set(mask.getdata()):
                    color = hashlib.sha256(str(label).encode()).digest()
                    colors[label] = (*color[:3], round(255 * alpha) if label not in (0, mapping.get('ignore_id')) else 0)
            else:
                raise ValueError('Unsupported mask format')
            tint = Image.new('RGBA', mask.size)
            tint.putdata([colors[label] for label in mask.getdata()])
            rendered = Image.alpha_composite(base, tint).convert('RGB')
            stream = io.BytesIO(); rendered.save(stream, format='PNG'); content = stream.getvalue()
            source_sha = hashlib.sha256((source_sha + hashlib.sha256(mask_bytes).hexdigest() + mapping_sha).encode()).hexdigest()
        return content, source_sha

    def run(self, dataset_id):
        dataset = next((d for d in self.state['datasets'] if d['id'] == dataset_id), None)
        if dataset is None:
            raise ValueError('Unknown run')
        rows = [item['public'] for item in self.items.values() if item['public']['dataset'] == dataset_id]
        families = [f for f in self.families if f['registry'] == dataset.get('registry') and f['family_id'] == dataset.get('family_id')]
        reports = [r for r in self.state['reports'] if r.get('dataset_id') == dataset_id]
        return {'dataset': dataset, 'split_counts': dict(Counter(row['role'] for row in rows)),
            'families': families, 'reports': reports, 'total': len(rows),
            'visible': sum(not row['protected'] for row in rows),
            'report_scope_note': 'Run-level evaluation reports retain their original scoring subset; they are not scores for this individual frame.'}

    def export(self, dataset_id=None):
        rows = [item['public'] for item in self.items.values() if dataset_id is None or item['public']['dataset'] == dataset_id]
        if dataset_id is None:
            return {**self.summary(), 'frames': rows, 'note': 'Read-only metadata and permitted aggregate reports. No new inference or split assignment.'}
        run = self.run(dataset_id)
        return {'schema_version': 'g2_dashboard_run_export_v1', 'mode': 'read_only',
            'config_sha256': self.state['config_sha256'], 'run': run, 'frames': rows,
            'references': self.state['references'], 'note': run['report_scope_note']}

    def export_bytes(self, dataset_id=None):
        return json.dumps(self.export(dataset_id), indent=2, allow_nan=False).encode()
