#!/usr/bin/env python3
"""Static define-before-use check across the notebook's cells in execution order.

A notebook executes top to bottom in one namespace, so a name read at cell scope must already be bound by an
earlier cell. Function bodies cannot be held to the ordering, because they resolve at call time and the pipeline
legitimately defines helpers before the globals they close over; they are held to something weaker and still
worth having, that a global they read is bound somewhere in the notebook at all. That second pass is what a
`facts.get(...)` inside `step_done` needed: it cost a submission and 26 seconds of GPU time to find at run time.
Every ordering bug either pass catches would otherwise surface partway through a run that has already spent hours.
"""
import ast
import builtins
import json
import symtable
import sys
from pathlib import Path

NB = Path(__file__).resolve().parents[2] / "phase1_weeks1_2.ipynb"

# Names the harness injects or that only ever appear inside a generated script's own namespace.
AMBIENT = {"get_ipython", "In", "Out", "exit", "quit", "display"}

# The notebook variables whose value is a whole Python file written into the run's src/ and executed inside a
# container. They are checked here as well as compiled by apply_rework, which imports this list from here so the
# two cannot name different sets of scripts.
EMBEDDED_SCRIPTS = [
    "PACKAGE_SCRIPT", "LATENCY_PROBE", "CAPTURE_SCRIPT", "SWEEP_SCRIPT",
    "CONTRACT_RULES_SCRIPT", "GEOMETRY_KERNELS_SCRIPT", "RADIOMETRY_SCRIPT", "KIT_APP_SCRIPT",
    "BRDF_PROBE", "PHYSICS_TIER2_SCRIPT",
]


class CellScope(ast.NodeVisitor):
    """Collect the names a cell binds and the names it reads at cell scope, skipping function and class bodies."""

    def __init__(self):
        self.bound, self.read = set(), []
        self._comprehension_depth = 0

    def visit_FunctionDef(self, node):
        self.bound.add(node.name)
        for decorator in node.decorator_list:
            self.visit(decorator)
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(default)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.bound.add(node.name)
        for base in node.bases:
            self.visit(base)

    def visit_Lambda(self, node):
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(default)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.read.append((node.id, node.lineno))
        else:
            self.bound.add(node.id)

    def visit_comprehension(self, node):
        self.visit(node.iter)
        target = CellScope()
        target.visit(node.target)
        self.bound |= target.bound
        for condition in node.ifs:
            self.visit(condition)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.bound.add(node.name)
        self.generic_visit(node)

    def visit_Import(self, node):
        for alias in node.names:
            self.bound.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.bound.add(alias.asname or alias.name)

    def visit_Global(self, node):
        self.bound.update(node.names)


def cell_sources(cells):
    """Every code cell's source with its cell magic stripped, in execution order."""
    out = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.lstrip().startswith("%%"):
            source = source.split("\n", 1)[1] if "\n" in source else ""
        out.append((index, source))
    return out


def unbound_globals(cells):
    """Names a function body reads as a global that nothing in the notebook ever binds.

    Ordering cannot be checked inside a function, but existence can: the notebook is one module, so a global a
    helper reads has to be assigned by some cell, or declared global and assigned by some other helper. Anything
    else is a NameError waiting for the call that reaches it.
    """
    joined, line_of_cell = [], []
    for index, source in cell_sources(cells):
        line_of_cell.append((sum(len(part.split("\n")) for part in joined) + 1, index))
        joined.append(source)
    module = symtable.symtable("\n".join(joined), "<notebook>", "exec")
    bound, referenced = set(), {}

    def walk(table, inside_function):
        for symbol in table.get_symbols():
            # An import binds its name as surely as an assignment does, and symtable reports the two separately.
            binds = symbol.is_assigned() or symbol.is_imported()
            if binds and (table.get_type() == "module" or symbol.is_global()):
                bound.add(symbol.get_name())
            if inside_function and symbol.is_global() and symbol.is_referenced() and not binds:
                referenced.setdefault(symbol.get_name(), table.get_name())
        for child in table.get_children():
            walk(child, inside_function or child.get_type() == "function")

    walk(module, False)
    known = set(dir(builtins)) | AMBIENT | bound
    return sorted((name, where) for name, where in referenced.items() if name not in known)


class FunctionScope(ast.NodeVisitor):
    """Reads and bindings in one function's own scope, with nested function bodies left to their own pass.

    A nested definition's body runs when it is called, so a name it reads may legitimately be bound later in the
    enclosing function; a comprehension or a class body runs where it is written, so a read inside one is a read
    at that line. Only the first kind is skipped.
    """

    def __init__(self):
        self.loads, self.stores, self.augmented, self.declared = {}, {}, {}, set()

    def _load(self, name, lineno):
        self.loads[name] = min(self.loads.get(name, lineno), lineno)

    def _store(self, name, lineno):
        self.stores[name] = min(self.stores.get(name, lineno), lineno)

    def visit_FunctionDef(self, node):
        self._store(node.name, node.lineno)
        for extra in node.decorator_list + node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(extra)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(default)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self._load(node.id, node.lineno)
        else:
            self._store(node.id, node.lineno)

    def visit_AugAssign(self, node):
        # x += 1 reads x before it binds it, so it cannot be the line that makes x safe to read: it is recorded
        # as a read, and separately as an augmented binding, so a counter with no plain initialiser is still found.
        if isinstance(node.target, ast.Name):
            self._load(node.target.id, node.lineno)
            self.augmented[node.target.id] = min(self.augmented.get(node.target.id, node.lineno), node.lineno)
        else:
            self.visit(node.target)
        self.visit(node.value)

    def visit_Global(self, node):
        self.declared.update(node.names)

    def visit_Nonlocal(self, node):
        self.declared.update(node.names)

    def visit_Import(self, node):
        for alias in node.names:
            self._store(alias.asname or alias.name.split(".")[0], node.lineno)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self._store(alias.asname or alias.name, node.lineno)

    def visit_ExceptHandler(self, node):
        if node.name:
            self._store(node.name, node.lineno)
        self.generic_visit(node)


def embedded_sources(cells):
    """Every generated container script, as (label, source), taken from the string literal the notebook assigns.

    These run in a container minutes into a step, so an UnboundLocalError in one of them is the most expensive
    place in the run to find this class of defect and the cheapest place to check for it.
    """
    wanted, found = set(EMBEDDED_SCRIPTS), []
    for _index, source in cell_sources(cells):
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
                continue
            if not isinstance(node.value.value, str):
                continue
            for target in node.targets:
                if getattr(target, "id", None) in wanted:
                    found.append((target.id, node.value.value))
    return found


def local_use_before_assignment(cells):
    """Locals a function reads on an earlier line than the first line that binds them.

    This is the UnboundLocalError class, and it is invisible to both passes above: the name is neither a global
    nor missing from the notebook, it is a local of that function that the body reads before it assigns. One of
    these sat inside a per-file parser, in a loop above the line that unpacked the name from the path, and it
    cost a submission eight minutes in to find, at the first cell that called the parser.
    """
    findings = []
    for index, source in [(f"cell {index}", source) for index, source in cell_sources(cells)] + \
                         [(f"script {label}", source) for label, source in embedded_sources(cells)]:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            scope = FunctionScope()
            for statement in node.body:
                scope.visit(statement)
            arguments = node.args
            parameters = {argument.arg for group in (arguments.posonlyargs, arguments.args, arguments.kwonlyargs)
                          for argument in group}
            for name in (arguments.vararg, arguments.kwarg):
                if name:
                    parameters.add(name.arg)
            for name, load_line in sorted(scope.loads.items()):
                if name in parameters or name in scope.declared:
                    continue
                store_line = scope.stores.get(name, scope.augmented.get(name))
                if store_line is None:
                    continue
                if load_line < store_line or name not in scope.stores:
                    findings.append((index, node.name, name, load_line, store_line))
    return findings


def module_use_before_definition(cells):
    """Names an embedded script reads at module scope on an earlier line than the line that binds them.

    A cell may bind a name anywhere in itself and read it anywhere else, because the pass above checks cells
    against each other rather than line by line; a generated script is one file executed top to bottom, so a
    module-scope read above the definition is a `NameError` on the first run. One of these called the helper
    that applies the declared denoiser state thirteen lines above the `def`, and because the container's Kit
    swallowed the traceback and exited zero, the run learned about it as three requested blocks producing no
    records, an hour and a quarter in.

    Only a read whose name the same file binds later is reported. A name the file never binds is left to the
    container -- these scripts legitimately read what the Kit runtime injects.
    """
    findings = []
    for label, source in embedded_sources(cells):
        scope = FunctionScope()
        for statement in ast.parse(source).body:
            scope.visit(statement)
        for name, load_line in sorted(scope.loads.items()):
            store_line = scope.stores.get(name)
            if store_line is not None and load_line < store_line:
                findings.append((label, name, load_line, store_line))
    return findings


def main(argv):
    nb = Path(argv[0]) if argv else NB
    cells = json.loads(nb.read_text())["cells"]
    known = set(dir(builtins)) | AMBIENT
    problems = []
    for index, source in cell_sources(cells):
        tree = ast.parse(source)
        scope = CellScope()
        for node in tree.body:
            scope.visit(node)
        for name, lineno in scope.read:
            if name not in known and name not in scope.bound:
                problems.append((index, lineno, name))
        known |= scope.bound
    for index, lineno, name in problems:
        print(f"cell {index} line {lineno}: {name} is read at cell scope before any cell binds it")
    free = unbound_globals(cells)
    for name, where in free:
        print(f"function {where}: {name} is read as a global that no cell in the notebook ever binds")
    locals_late = local_use_before_assignment(cells)
    for where, function, name, load_line, store_line in locals_late:
        print(f"{where} function {function}: local {name} is read at line {load_line} and first bound at "
              f"line {store_line}, which is an UnboundLocalError on the first call that reaches it")
    modules_late = module_use_before_definition(cells)
    for label, name, load_line, store_line in modules_late:
        print(f"script {label}: {name} is read at module scope on line {load_line} and first bound on line "
              f"{store_line}, which is a NameError the moment the container runs it")
    print(f"define-before-use check: {len(problems)} ordering problem(s), {len(free)} unbound global(s), "
          f"{len(locals_late)} local(s) read before assignment and {len(modules_late)} script name(s) used "
          f"above their definition, across {sum(1 for c in cells if c['cell_type'] == 'code')} code cells and "
          f"{len(EMBEDDED_SCRIPTS)} generated scripts")
    return 1 if problems or free or locals_late or modules_late else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
