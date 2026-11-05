"""Serve local evidence review and an opt-in bounded lighting probe."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from .service import Dashboard

STATIC = Path(__file__).parent / 'views'

def make_server(dashboard, host='127.0.0.1', port=0, probe=None, capture=None, flight=None, model=None):
    if host != '127.0.0.1':
        raise ValueError('Bind to 127.0.0.1 and use an SSH tunnel')
    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, kind='application/json', status=200, headers=None):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers(); self.wfile.write(body)

        def owner_allowed(self):
            from .ownership import connection_uid
            if connection_uid(self.client_address, self.server.server_address) != os.getuid():
                self.respond(b'{"error":"Use the dashboard owner SSH account"}', status=403)
                return False
            return True

        def do_GET(self):
            if not self.owner_allowed(): return
            allowed_hosts = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
            if self.headers.get('Host') not in allowed_hosts:
                return self.respond(b'{"error":"Invalid Host"}', status=403)
            parts = urlsplit(self.path); query = parse_qs(parts.query)
            try:
                if parts.path == '/api/summary':
                    result = dict(dashboard.summary())
                    if probe: result['lighting_probe']=probe.public()
                    if capture: result['dataset_capture']=capture.public()
                    if flight: result['flight_capture']=flight.public()
                    if model: result['model_export']=model.public()
                elif parts.path == '/api/flight/status' and flight:
                    result=flight.status()
                elif parts.path == '/api/capture/status' and capture:
                    result=capture.status()
                elif parts.path == '/api/probe/status' and probe:
                    result=probe.status()
                elif parts.path == '/api/probe/image' and probe:
                    return self.respond(probe.image(query.get('id',[''])[0],query.get('slot',[''])[0]),'image/png')
                elif parts.path == '/api/run':
                    result = dashboard.run(query.get('dataset', [''])[0])
                elif parts.path == '/api/frames':
                    offset = int(query.get('offset', ['0'])[0])
                    limit = int(query.get('limit', [str(dashboard.config['display']['page_size'])])[0])
                    if offset < 0 or not 1 <= limit <= dashboard.config['display']['max_page_size']:
                        raise ValueError('Invalid pagination bounds')
                    result = dashboard.frames(query.get('dataset', [None])[0], offset, limit)
                elif parts.path == '/api/image':
                    content, sha = dashboard.image(query.get('id', [''])[0], query.get('slot', [''])[0], query.get('overlay', [None])[0])
                    return self.respond(content, 'image/png', headers={'X-Source-SHA256': sha})
                elif parts.path == '/api/export':
                    return self.respond(dashboard.export_bytes(query.get('dataset', [None])[0]), headers={'Content-Disposition': 'attachment; filename="g2-dashboard-report.json"'})
                elif parts.path == '/user-guide':
                    return self.respond((Path(__file__).resolve().parents[2]/'docs/dashboard/USER_GUIDE.md').read_bytes(),'text/plain; charset=utf-8')
                elif parts.path in ('/', '/app.js', '/style.css'):
                    name = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}[parts.path]
                    kind = {'/': 'text/html; charset=utf-8', '/app.js': 'text/javascript', '/style.css': 'text/css'}[parts.path]
                    return self.respond((STATIC / name).read_bytes(), kind)
                else:
                    return self.respond(b'{"error":"Not found"}', status=404)
                self.respond(json.dumps(result, allow_nan=False).encode())
            except PermissionError as error:
                self.respond(json.dumps({'error': str(error)}).encode(), status=403)
            except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as error:
                self.respond(json.dumps({'error': str(error)}).encode(), status=400)

        def do_POST(self):
            if not self.owner_allowed(): return
            executor=probe if self.path=='/api/probe' else capture if self.path in {'/api/capture','/api/capture/export'} else flight if self.path in {'/api/flight','/api/flight/export'} else model if self.path=='/api/model/export' else None
            if not executor or not executor.enabled:
                return self.respond(b'{"error":"Read-only service"}',status=405)
            expected={f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'}
            if ('http://'+self.headers.get('Host','')) not in expected or self.headers.get('Origin') not in expected or self.headers.get('X-Probe-Token')!=executor.token:
                return self.respond(b'{"error":"Invalid probe origin or token"}',status=403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8192:raise ValueError('Invalid request size')
                if self.headers.get('Content-Type')!='application/json':raise ValueError('Expected JSON')
                data=json.loads(self.rfile.read(size))
                if self.path=='/api/flight/export':
                    from .flight_capture import export
                    return self.respond(export(data,dashboard.config),'application/zip',headers={'Content-Disposition':'attachment; filename="g2-flight-slurm.zip"'})
                if self.path=='/api/model/export':
                    from .model_export import export
                    return self.respond(export(data,dashboard.config),'application/zip',headers={'Content-Disposition':'attachment; filename="g2-model-slurm.zip"'})
                if self.path=='/api/capture/export':
                    from .slurm_export import export_bundle
                    if not isinstance(data,dict) or set(data)-{'request','settings'}:raise ValueError('Invalid export request')
                    return self.respond(export_bundle(data['request'],capture.config,data.get('settings')),'application/zip',headers={'Content-Disposition':'attachment; filename="g2-slurm-capture.zip"'})
                result=executor.submit(data)
                self.respond(json.dumps(result,allow_nan=False).encode(),status=202)
            except (ValueError,KeyError,TypeError,OSError,PermissionError,subprocess.SubprocessError) as error:
                self.respond(json.dumps({'error':str(error)}).encode(),status=400)
    return ThreadingHTTPServer((host, port), Handler)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--overlay', type=Path)
    parser.add_argument('--port', type=int, default=int(os.environ.get('G2_DASHBOARD_PORT', '8092')))
    parser.add_argument('--enable-lighting-probe',action='store_true',help='Allow one bounded scheduler-controlled lighting probe at a time')
    parser.add_argument('--enable-dataset-capture',action='store_true',help='Allow bounded randomized Factory dataset jobs')
    args = parser.parse_args()
    dashboard = Dashboard(args.config, args.overlay)
    from .lighting_probe import LightingProbe
    probe=LightingProbe(dashboard.config['lighting_probe'],enabled=args.enable_lighting_probe) if dashboard.config.get('lighting_probe') else None
    from .capture import DatasetCapture
    capture=DatasetCapture(dashboard.config['dataset_capture'],enabled=args.enable_dataset_capture) if dashboard.config.get('dataset_capture') else None
    from .flight_capture import FlightCapture
    from .model_export import ModelExport
    flight=FlightCapture(dashboard.config,enabled=args.enable_dataset_capture) if dashboard.config.get('flight_capture') else None
    model=ModelExport(dashboard.config)
    model.enabled=False
    server = make_server(dashboard, port=args.port,probe=probe,capture=capture,flight=flight,model=model)
    print(f'Dashboard ready at http://127.0.0.1:{server.server_port}; frames={len(dashboard.items)}; errors={len(dashboard.state["errors"])}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
