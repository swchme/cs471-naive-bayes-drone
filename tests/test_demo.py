"""
The classroom demo (demo/nb_demo.html) re-implements Naive Bayes in
JavaScript. This test runs that JavaScript in Node.js and checks it gives the
same posteriors as the Python models. It needs no images (skipped if Node.js
is not installed).
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
TEMPLATE = os.path.join(PROJECT, "demo", "demo_template.html")

_spec = importlib.util.spec_from_file_location(
    "final_experiments", os.path.join(PROJECT, "final_experiments.py"))
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


@unittest.skipIf(shutil.which("node") is None, "Node.js not installed")
class TestDemoMatchesPython(unittest.TestCase):

    def test_javascript_posteriors_equal_python(self):
        """Train both models on the real CSV, classify 300 crops plus values
        sitting exactly on bin cut points, in Python and in the page's
        JavaScript. Expected: every posterior agrees to 1e-9."""
        with open(TEMPLATE, encoding="utf-8") as f:
            core = re.search(r'<script id="nb-core">(.*?)</script>', f.read(), re.S).group(1)

        rows = fx.vnb.load_rows(fx.vnb.CSV_PATH)
        cols = fx.CHECKPOINT_FEATURES
        train = [(fx.vector(r, cols), r["label"], r["image"]) for r in rows[::3]]
        gnb, dnb = fx.GaussianNaiveBayes(), fx.DiscreteNaiveBayes(10)
        gnb.fit(train)
        dnb.fit(train)
        xs = [fx.vector(r, cols) for r in rows[1::57]][:300]
        xs.append([cuts[0] for cuts in dnb.cuts])     # exactly on cut points
        models = {
            "gaussian": {"priors": [gnb.priors[c] for c in fx.CLASSES],
                         "means": [gnb.means[c] for c in fx.CLASSES],
                         "vars": [gnb.vars[c] for c in fx.CLASSES]},
            "discrete": {"priors": [dnb.priors[c] for c in fx.CLASSES],
                         "cuts": dnb.cuts,
                         "log_probs": [dnb.log_probs[c] for c in fx.CLASSES]},
        }
        script = core + """
const input = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8"));
const out = {};
for (const k of ["gaussian", "discrete"]) out[k] = input.xs.map(x => posteriors(k, input.models[k], x));
process.stdout.write(JSON.stringify(out));
"""
        with tempfile.TemporaryDirectory() as tmp:
            js, data = os.path.join(tmp, "check.js"), os.path.join(tmp, "in.json")
            with open(js, "w", encoding="utf-8") as f:
                f.write(script)
            with open(data, "w", encoding="utf-8") as f:
                json.dump({"xs": xs, "models": models}, f)
            result = json.loads(subprocess.run(["node", js, data], capture_output=True,
                                               text=True, check=True).stdout)
        for kind, model in (("gaussian", gnb), ("discrete", dnb)):
            for x, js_post in zip(xs, result[kind]):
                py = model.posteriors(x)
                for c, v in zip(fx.CLASSES, js_post):
                    self.assertAlmostEqual(v, py[c], places=9)


if __name__ == "__main__":
    unittest.main()
