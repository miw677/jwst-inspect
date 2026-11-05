"""Instrument verified native capture phases and bounded persistence experiments."""
import ast
import copy
import inspect
import os
from pathlib import Path
import textwrap
import types

from handoff import digest, install, load_json


def instrument(original, trace, groups, *, decode=False, drain=None, deferred=None):
    """Prove that removing timing contexts restores the original function AST."""
    source = Path(inspect.getsourcefile(original)).resolve()
    config = Path(__file__).resolve().parents[2]/'configs/g2_group3_interface_source.json'
    expected = load_json(config)['files']['autonomous/src/jwst_code/interface/group2/group2_capture.py']
    if digest(source) != expected:
        raise ValueError('Capture phase instrumentation requires the reviewed native source')
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    baseline = ast.dump(tree, include_attributes=False)
    function = tree.body[0]
    def timed(statements, label):
        context = ast.parse(f"with _g2_phase_trace.span({label!r}):\n    pass").body[0]
        context.body = statements
        return context
    if decode:
        loop = next(node for node in function.body if isinstance(node, ast.While))
        attempt = loop.body[0]
        if not isinstance(attempt, ast.Try) or not isinstance(attempt.body[0], ast.With):
            raise ValueError('Native PNG validation structure changed')
        attempt.body[0] = timed([attempt.body[0]], 'png_decode_validation')
    for start, stop, label in reversed(groups):
        function.body[start:stop] = [timed(function.body[start:stop], label)]
    class Untime(ast.NodeTransformer):
        def visit_With(self, node):
            node = self.generic_visit(node)
            expression = node.items[0].context_expr
            if isinstance(expression, ast.Call) and ast.unparse(expression.func) == '_g2_phase_trace.span':
                return node.body
            return node
    if ast.dump(Untime().visit(copy.deepcopy(tree)), include_attributes=False) != baseline:
        raise ValueError('Capture instrumentation changed native statements')
    if deferred is not None:
        index = next(index for index, node in enumerate(function.body) if isinstance(node, ast.ImportFrom) and node.module == 'PIL')
        finish = ast.parse('def _g2_finish_png(path, resolution):\n    pass').body[0]
        finish.body = function.body[index:]
        function.body[index:] = [ast.parse('return _g2_defer_png(path, resolution, capture, _g2_finish_png)').body[0]]
        tree.body.append(finish)
    elif drain is not None:
        index = next(index for index, node in enumerate(function.body) if isinstance(node, ast.ImportFrom) and node.module == 'PIL')
        function.body.insert(index, timed([ast.parse('_g2_native_drain()').body[0]], 'native_capture_drain'))
    target = trace.root/(function.name+'.py')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(ast.unparse(ast.fix_missing_locations(tree))+'\n')
    temporary.replace(target)
    namespace = dict(original.__globals__)
    namespace.update(inspect.getclosurevars(original).nonlocals)
    namespace['_g2_phase_trace'] = trace
    namespace['_g2_native_drain'] = drain
    namespace['_g2_defer_png'] = deferred
    exec(compile(target.read_text(), str(target), 'exec'), namespace)
    trace.bindings.append({'stage': 'capture_phase_original', 'method': function.name,
                           'source': str(source), 'sha256': digest(source), 'ast_equivalent_before_defer': True,
                           'png_tail_deferred': deferred is not None})
    return namespace[function.name]


def install_phases(owner, module, trace):
    """Add native setup, completion and PNG validation intervals to the stage trace."""
    from omni.kit.widget.viewport.capture import Capture, RenderCapture
    mode = os.environ.get('G2_NATIVE_PNG_COMPLETION', 'updates')
    if mode not in ('updates', 'drain', 'pair_drain'):
        raise ValueError('Native PNG completion must be updates, drain or pair_drain')
    drain, native_binding = None, None
    if mode in ('drain', 'pair_drain'):
        import omni.kit.renderer_capture as renderer_capture
        api = renderer_capture.acquire_renderer_capture_interface()
        drain = api.wait_async_capture
        source = Path(inspect.getfile(type(api))).resolve()
        native_binding = {'path': str(source), 'sha256': digest(source), 'method': 'wait_async_capture', 'documentation': drain.__doc__}
    deferred = None
    if mode == 'pair_drain':
        from native_png_queue import PairQueue
        queue = PairQueue(owner.factory, trace, drain)
        deferred = queue.enqueue
        queue.attach()
    original = module._write_viewport_png_steps
    module._write_viewport_png_steps = instrument(original, trace,
        [(2, 4, 'capture_request'), (4, 5, 'capture_future_wait'), (6, 8, 'png_persistence_completion')], decode=True, drain=drain, deferred=deferred)
    trace.restores.append((module, '_write_viewport_png_steps', original))
    trace.wrap(module, '_write_viewport_png_steps', 'png_readback_write_decode')
    original = owner.factory._capture_renderer_steps
    traced = instrument(original.__func__, trace,
        [(1, 4, 'renderer_settings'), (4, 6, 'viewport_configuration'), (7, 10, 'render_product_validation')])
    owner.factory._capture_renderer_steps = types.MethodType(traced, owner.factory)
    trace.restores.append((owner.factory, '_capture_renderer_steps', original))
    trace.wrap(owner.factory, '_capture_renderer_steps', 'renderer_capture', detail_parameter='renderer_mode')
    for target, method, stage in ((RenderCapture, 'capture', 'capture_delegate'),
                                  (RenderCapture, 'save_aov_to_file', 'native_file_capture_request'),
                                  (Capture, '_set_completed', 'capture_dispatch_complete')):
        trace.wrap(target, method, stage)
    install(trace.root/'capture-phases.json', {'schema': 'g2_capture_phases_v1', 'implementation_sha256': digest(__file__),
        'completion_mode': mode, 'native_api': native_binding,
        'original_statements_preserved': True, 'png_tail_deferred': mode == 'pair_drain',
        'qualification': 'The SDK future signals dispatch plus completion updates. Pair drain defers only PNG completion tails until both renderer dispatches, retaining the frozen guard and validating both images before publication. Native readback and encoding remain opaque.'})
