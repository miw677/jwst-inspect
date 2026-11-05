"""Import every discovered test module and record a per-test outcome.

There is no pytest in any environment on this box, so this stands in for a runner. It was
previously a heredoc inside run_tests.sbatch, which meant it could not itself be tested.
It is a module now because its failure modes are the kind that make a green run a lie.

The rule this file exists to enforce: **an outcome is only ever recorded for a test that
was observed to run.** The old version did `bad.get(tid, ("pass", None))`, so absence of
evidence became success, and four situations silently reported passes for tests that never
executed:

  * a setUpClass / setUpModule error, which unittest reports against a synthetic
    `_ErrorHolder` whose id ("setUpClass (mod.Class)") matches no real test id, leaving
    every test in that class looking like a pass;
  * a failed subTest, recorded against "test_x (i=3)", leaving the parent looking like a
    pass;
  * an unexpected success, which was never read at all;
  * any test the runner never reached.

States: pass, fail, skip, error (class/module fixture failure), notrun (enumerated but
never observed to execute). error and notrun both count as failures. notrun is kept
distinct because it means the harness lost track of a test, which is a harness defect and
should read differently from an ordinary assertion failure.

Emits JSON to $JWST_TEST_RESULT so a second interpreter's pass can be merged with this
one. Exits 0 even when tests fail: the merge step decides the run's verdict, because a
failure here may be nothing more than a module that cannot import in this environment.
A non-zero exit therefore means the harness itself could not complete, which the caller
must treat as an execution failure rather than as an absence of failures.
"""
import importlib.util
import json
import os
import sys
import traceback
import unittest

PASS, FAIL, SKIP, ERROR, NOTRUN = "pass", "fail", "skip", "error", "notrun"
FAILING = (FAIL, ERROR, NOTRUN)
# A pass in one interpreter beats a skip in the other. Nothing beats a failure: a test
# that fails where it can run is not excused by skipping where it cannot.
RANK = {SKIP: 0, PASS: 1, NOTRUN: 2, ERROR: 3, FAIL: 4}


class Recorder(unittest.TestResult):
    """Records what actually happened to each test, as it happens.

    unittest's public result object exposes failures/errors/skipped as lists after the
    fact, which is what made the old harness guess. Observing the callbacks instead means
    a test that never starts simply has no entry, and the caller can tell that apart from
    a pass.
    """

    def __init__(self, prefix, stream=None):
        super().__init__()
        self.prefix = prefix
        self.outcomes = {}
        self.detail = {}
        self.fixture_errors = {}
        # Ids the runner actually entered. Kept apart from `outcomes` so that "started but
        # never resolved" stays distinguishable from "passed", without a provisional entry
        # that a later success would have to outrank.
        self.started = set()
        self.stream = stream

    # -- helpers ------------------------------------------------------------
    def _tid(self, test):
        return f"{self.prefix}.{test}"

    def _say(self, msg):
        if self.stream:
            self.stream.write(msg + "\n")

    def _set(self, test, state, why=None, force=False):
        tid = self._tid(test)
        # Never downgrade: a subtest failure followed by the parent's own success must
        # stay a failure.
        if not force and tid in self.outcomes and RANK[state] <= RANK[self.outcomes[tid]]:
            return
        self.outcomes[tid] = state
        if why is not None:
            self.detail[tid] = why

    @staticmethod
    def _last(err):
        try:
            return "".join(traceback.format_exception(*err)).strip().splitlines()[-1]
        except Exception:
            return repr(err)

    # -- unittest callbacks -------------------------------------------------
    def startTest(self, test):
        super().startTest(test)
        self.started.add(self._tid(test))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._set(test, PASS)
        self._say(f"PASS {self._tid(test)}")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._set(test, FAIL, self._last(err), force=True)
        self._say(f"FAIL {self._tid(test)}: {self._last(err)}")

    def addError(self, test, err):
        super().addError(test, err)
        # A class- or module-level fixture failure arrives here wrapped in an _ErrorHolder
        # whose id is "setUpClass (mod.Class)". It is not a test, so it cannot be recorded
        # as one; it is kept separately and the tests it prevented are left unresolved.
        if isinstance(test, getattr(unittest.suite, "_ErrorHolder", ())):
            self.fixture_errors[str(test)] = self._last(err)
            self._say(f"ERROR {self.prefix}.{test}: {self._last(err)}")
            return
        self._set(test, FAIL, self._last(err), force=True)
        self._say(f"FAIL {self._tid(test)}: {self._last(err)}")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self._set(test, SKIP, reason, force=True)
        self._say(f"SKIP {self._tid(test)}: {reason}")

    def addSubTest(self, test, subtest, outcome):
        super().addSubTest(test, subtest, outcome)
        if outcome is None:
            return
        # Attribute the failure to the parent test, which is the id the suite enumerates.
        # unittest will not call addSuccess for a parent with a failed subtest, so without
        # this the parent would stay NOTRUN; recording it as FAIL is both truthful and
        # what a reader expects to see.
        self._set(test, FAIL, f"subtest {subtest}: {self._last(outcome)}", force=True)
        self._say(f"FAIL {self._tid(test)}: subtest {subtest}")

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        # Declared expected and it failed: that is the contract being met.
        self._set(test, PASS, "expected failure", force=True)
        self._say(f"PASS {self._tid(test)} (expected failure)")

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        # A test marked expectedFailure that passed is a failure: either the bug is fixed
        # and the marker is stale, or the test no longer tests what it claims.
        self._set(test, FAIL, "unexpected success: marked expectedFailure but passed",
                  force=True)
        self._say(f"FAIL {self._tid(test)}: unexpected success")


def enumerate_ids(suite, prefix):
    """Test ids in a suite, collected before it runs.

    TestSuite.run() drops its reference to each test as it finishes, so a spent suite
    yields None and every case collapses onto one id.
    """
    for t in suite:
        if isinstance(t, unittest.TestSuite):
            yield from enumerate_ids(t, prefix)
        else:
            yield f"{prefix}.{t}"


def run_module(name, path, outcomes, detail, stream=sys.stdout):
    """Execute one test module, recording an outcome for every test it declares."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Registered before execution, and left registered. unittest resolves setUpModule and
    # tearDownModule through sys.modules[test.__class__.__module__]; without this entry it
    # finds nothing and silently runs neither, so module fixtures were never executed and
    # a module fixture that raises looked exactly like a clean run.
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except unittest.SkipTest as e:
        stream.write(f"SKIP {name}: {e}\n")
        outcomes[name] = SKIP
        detail[name] = str(e)
        return
    except Exception as e:
        stream.write(f"FAIL {name}: import raised {e.__class__.__name__}: {e}\n")
        traceback.print_exc(file=stream)
        outcomes[name] = FAIL
        detail[name] = repr(e)
        return

    skip_exc = getattr(mod, "Skip", None)
    collected = 0

    # Style 1: module-level test_* functions. These are called directly, so there is no
    # way for one to go unobserved.
    for fn in sorted(n for n in dir(mod)
                     if n.startswith("test_") and callable(getattr(mod, n))):
        collected += 1
        tid = f"{name}.{fn}"
        try:
            getattr(mod, fn)()
            stream.write(f"PASS {tid}\n")
            outcomes[tid] = PASS
        except Exception as e:
            if skip_exc is not None and isinstance(e, skip_exc):
                stream.write(f"SKIP {tid}: {e}\n")
                outcomes[tid] = SKIP
                detail[tid] = str(e)
            else:
                stream.write(f"FAIL {tid}: {e.__class__.__name__}: {e}\n")
                traceback.print_exc(file=stream)
                outcomes[tid] = FAIL
                detail[tid] = repr(e)

    # Style 2: unittest.TestCase subclasses.
    suite = unittest.TestLoader().loadTestsFromModule(mod)
    n_cases = suite.countTestCases()
    if n_cases:
        collected += n_cases
        case_ids = list(enumerate_ids(suite, name))
        rec = Recorder(name, stream=stream)
        suite.run(rec)

        # Fixture failures are attributed to every test they prevented from running,
        # rather than being dropped because their id is not a test id.
        for holder, why in rec.fixture_errors.items():
            scope = holder.split("(", 1)[-1].rstrip(")").strip()
            hit = [t for t in case_ids if scope and scope.split(".")[-1] in t]
            for tid in hit or case_ids:
                if rec.outcomes.get(tid, NOTRUN) in (NOTRUN,):
                    rec.outcomes[tid] = ERROR
                    rec.detail[tid] = f"{holder}: {why}"
            outcomes[f"{name}.{holder}"] = ERROR
            detail[f"{name}.{holder}"] = why

        for tid in case_ids:
            state = rec.outcomes.get(tid, NOTRUN)
            outcomes[tid] = state
            if tid in rec.detail:
                detail[tid] = rec.detail[tid]
            elif state == NOTRUN:
                detail[tid] = ("started but never resolved" if tid in rec.started
                               else "enumerated but never observed to run; the harness "
                                    "cannot call this a pass")
        # Anything the recorder saw that the enumeration did not (defensive).
        for tid, state in rec.outcomes.items():
            outcomes.setdefault(tid, state)
            if tid in rec.detail:
                detail.setdefault(tid, rec.detail[tid])

    if collected == 0:
        stream.write(f"FAIL {name}: module contains no runnable tests\n")
        outcomes[name] = FAIL
        detail[name] = "no runnable tests collected"
    else:
        stream.write(f"  -- {name}: {collected} test(s) collected\n")


def discover(src):
    roots = [src, os.path.join(src, "perception"), os.path.join(src, "validation"),
             os.path.join(src, "generation"),
             os.path.join(os.path.dirname(src), "tests")]
    found = {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        sys.path.insert(0, root)
        for fn in sorted(os.listdir(root)):
            if fn.startswith("test_") and fn.endswith(".py"):
                found.setdefault(fn[:-3], os.path.join(root, fn))
    return found, roots


def main(argv):
    src = argv[1]
    only = set(a for a in argv[2].split(",") if a) if len(argv) > 2 else None
    sys.path.insert(0, src)
    found, roots = discover(src)
    if not found:
        print("no test modules discovered under: " + ", ".join(roots))
        return 1
    if only is not None:
        found = {k: v for k, v in found.items() if k in only}
    print("discovered %d test modules: %s\n" % (len(found), ", ".join(sorted(found))))

    outcomes, detail = {}, {}
    for name, path in sorted(found.items()):
        run_module(name, path, outcomes, detail)

    out = os.environ["JWST_TEST_RESULT"]
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"outcomes": outcomes, "detail": detail}, fh, indent=2)
    os.replace(tmp, out)   # atomic: a truncated result file must never look complete
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
