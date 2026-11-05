"""Regression tests for the test harness itself.

Every case here reproduces a way the previous harness reported a passing test that had
not run. They work by writing a synthetic test module to a temporary directory and
invoking the harness against it as a subprocess, so the deliberately-broken fixtures are
never collected by the real suite.

The assertion that matters in all of them is the same: the harness must not say `pass`
for a test it did not observe execute.
"""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "unittest_harness.py")


def run_harness(sources):
    """Write {module_name: source} into a temp dir, run the harness, return its JSON."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in sources.items():
            with open(os.path.join(tmp, name + ".py"), "w") as fh:
                fh.write(textwrap.dedent(body))
        result = os.path.join(tmp, "result.json")
        env = dict(os.environ, JWST_TEST_RESULT=result)
        proc = subprocess.run([sys.executable, HARNESS, tmp], env=env,
                              capture_output=True, text=True)
        if not os.path.isfile(result):
            raise AssertionError(
                f"harness wrote no result file (rc={proc.returncode})\n{proc.stdout}\n{proc.stderr}")
        with open(result) as fh:
            return json.load(fh), proc


class SetUpClassTests(unittest.TestCase):
    """A class fixture that raises must not leave its tests looking like passes."""

    SOURCE = {
        "test_fixture_setupclass": '''
            import unittest

            class Broken(unittest.TestCase):
                @classmethod
                def setUpClass(cls):
                    raise RuntimeError("fixture exploded")

                def test_one(self):
                    pass

                def test_two(self):
                    pass
        '''
    }

    def setUp(self):
        self.data, self.proc = run_harness(self.SOURCE)
        self.outcomes = self.data["outcomes"]

    def test_no_test_in_the_broken_class_is_reported_as_passing(self):
        mine = {k: v for k, v in self.outcomes.items() if "Broken" in k}
        self.assertTrue(mine, f"no outcomes recorded at all: {self.outcomes}")
        self.assertNotIn("pass", mine.values(),
                         f"a test that never ran was reported as passing: {mine}")

    def test_the_setupclass_error_itself_is_preserved(self):
        blob = json.dumps(self.data)
        self.assertIn("fixture exploded", blob,
                      "the setUpClass exception was dropped entirely")

    def test_both_methods_are_accounted_for(self):
        for meth in ("test_one", "test_two"):
            hit = [k for k in self.outcomes if meth in k]
            self.assertTrue(hit, f"{meth} vanished from the report")


class SubTestTests(unittest.TestCase):
    """A failing subTest must fail its parent, not disappear into a non-matching id."""

    SOURCE = {
        "test_fixture_subtest": '''
            import unittest

            class Sub(unittest.TestCase):
                def test_with_subtests(self):
                    for i in range(4):
                        with self.subTest(i=i):
                            if i == 2:
                                self.fail("subtest %d is bad" % i)
        '''
    }

    def setUp(self):
        self.data, _ = run_harness(self.SOURCE)
        self.outcomes = self.data["outcomes"]

    def test_the_parent_test_is_reported_as_failing(self):
        hit = {k: v for k, v in self.outcomes.items() if "test_with_subtests" in k}
        self.assertTrue(hit, f"parent test missing: {self.outcomes}")
        self.assertNotIn("pass", hit.values(),
                         f"a test with a failing subtest was reported as passing: {hit}")

    def test_the_subtest_reason_is_preserved(self):
        self.assertIn("subtest 2 is bad", json.dumps(self.data))


class UnexpectedSuccessTests(unittest.TestCase):
    """expectedFailure that passes is a failure, not a pass."""

    SOURCE = {
        "test_fixture_unexpected": '''
            import unittest

            class Unexpected(unittest.TestCase):
                @unittest.expectedFailure
                def test_passes_but_should_not(self):
                    pass

                @unittest.expectedFailure
                def test_fails_as_declared(self):
                    self.fail("as declared")
        '''
    }

    def setUp(self):
        self.data, _ = run_harness(self.SOURCE)
        self.outcomes = self.data["outcomes"]

    def test_unexpected_success_is_a_failure(self):
        hit = {k: v for k, v in self.outcomes.items() if "should_not" in k}
        self.assertTrue(hit)
        self.assertNotIn("pass", hit.values(),
                         f"unexpected success was reported as a pass: {hit}")

    def test_a_genuine_expected_failure_still_passes(self):
        hit = {k: v for k, v in self.outcomes.items() if "as_declared" in k}
        self.assertEqual(set(hit.values()), {"pass"},
                         f"an expected failure should count as a pass: {hit}")


class TearDownAndModuleFixtureTests(unittest.TestCase):
    """tearDownClass and setUpModule failures are preserved too."""

    def test_teardownclass_error_is_not_lost(self):
        data, _ = run_harness({"test_fixture_teardown": '''
            import unittest

            class T(unittest.TestCase):
                @classmethod
                def tearDownClass(cls):
                    raise RuntimeError("teardown exploded")

                def test_ok(self):
                    pass
        '''})
        self.assertIn("teardown exploded", json.dumps(data),
                      "a tearDownClass error was dropped")

    def test_setupmodule_error_is_not_lost(self):
        data, _ = run_harness({"test_fixture_setupmodule": '''
            import unittest

            def setUpModule():
                raise RuntimeError("module fixture exploded")

            class M(unittest.TestCase):
                def test_ok(self):
                    pass
        '''})
        blob = json.dumps(data)
        self.assertIn("module fixture exploded", blob,
                      "a setUpModule error was dropped")
        mine = {k: v for k, v in data["outcomes"].items() if "test_ok" in k}
        self.assertNotIn("pass", mine.values(),
                         f"a test blocked by setUpModule was called a pass: {mine}")


class HealthyModuleTests(unittest.TestCase):
    """The strictness must not turn ordinary passes into failures."""

    def test_a_clean_module_reports_clean(self):
        data, proc = run_harness({"test_fixture_clean": '''
            import unittest

            class Fine(unittest.TestCase):
                def test_a(self):
                    self.assertEqual(1, 1)

                def test_b(self):
                    self.assertTrue(True)

            def test_module_level_function():
                assert True
        '''})
        vals = [v for k, v in data["outcomes"].items() if "test_" in k]
        self.assertTrue(vals)
        self.assertEqual(set(vals), {"pass"},
                         f"a healthy module did not come back all-pass: {data['outcomes']}")
        self.assertEqual(proc.returncode, 0)

    def test_an_ordinary_failure_is_still_reported(self):
        data, _ = run_harness({"test_fixture_plainfail": '''
            import unittest

            class P(unittest.TestCase):
                def test_bad(self):
                    self.fail("plain failure")
        '''})
        hit = {k: v for k, v in data["outcomes"].items() if "test_bad" in k}
        self.assertEqual(set(hit.values()), {"fail"}, hit)

    def test_a_skip_is_still_a_skip(self):
        data, _ = run_harness({"test_fixture_skip": '''
            import unittest

            class S(unittest.TestCase):
                @unittest.skip("not here")
                def test_skipped(self):
                    pass
        '''})
        hit = {k: v for k, v in data["outcomes"].items() if "test_skipped" in k}
        self.assertEqual(set(hit.values()), {"skip"}, hit)


if __name__ == "__main__":
    unittest.main()
