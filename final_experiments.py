"""
Final-project experiments for the Naive Bayes drone object classifier.

This builds on the checkpoint (final-project.py and visdrone_nb.py are not
changed) and answers the instructor's design feedback plus the final rubric:

  E1  Headline metrics with "unable to identify" handled explicitly:
        coverage            = share of crops the agent answers
        selective accuracy  = accuracy on the crops it answers
        overall accuracy    = 'unable' counted as wrong
        forced accuracy     = always take the top class (no refusing)
      plus per-class precision / recall / F1, confusion matrices, and a
      McNemar significance test against the baselines.
  E2  How continuous features are handled: Gaussian Naive Bayes vs a
      DISCRETIZED Naive Bayes (equal-frequency bins + Laplace smoothing).
  E3  Over-confidence: calibration (reliability diagram, expected
      calibration error) - does "90% sure" really mean 90% right?
  E4  Feature ablation: does removing redundant features (which break the
      independence assumption) or log-transforming skewed sizes help?
  E5  Choosing the confidence threshold on TRAINING data only (nested
      cross-validation) to hit a target accuracy-when-answered.
  E6  Failure analysis: which kinds of objects fail, and the most
      confidently-wrong crops.
  E7  Speed: time per classification (the drone needs real time).

Every experiment uses 5-fold cross-validation split BY IMAGE (the same folds
as visdrone_nb.py), so every crop is tested exactly once by a model that
never saw its photo.

Run (from this folder):
    python final_experiments.py                 # everything (~3 min)
    python final_experiments.py --no-charts     # numbers only, stdlib only
Charts need matplotlib; the failure montage also needs Pillow and the
VisDrone images (--data-dir, default $VISDRONE_DIR or
data/VisDrone2019-DET-val). Missing pieces are skipped, not errors.

Outputs: final_results.txt (the printed report), final_results.json (all
numbers, used to write the final report), fig_*.png.
"""

import argparse
import bisect
import importlib.util
import json
import math
import os
import random
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = _load("final_project", "final-project.py")
vnb = _load("visdrone_nb", "visdrone_nb.py")

GaussianNaiveBayes = baseline.GaussianNaiveBayes
CLASSES = baseline.CLASSES            # ["person", "car", "other"]
UNKNOWN = baseline.UNKNOWN            # "unable to identify"
THRESHOLD = baseline.CONFIDENCE_THRESHOLD   # 0.70
RANDOM_SEED = vnb.RANDOM_SEED         # 471
N_FOLDS = vnb.N_FOLDS                 # 5

CHECKPOINT_FEATURES = ["red", "green", "blue", "width", "height", "aspect"]

# Feature sets for the ablation (E4). "log_x" means the natural log of x.
FEATURE_SETS = {
    "checkpoint (all 6)": CHECKPOINT_FEATURES,
    "drop aspect": ["red", "green", "blue", "width", "height"],
    "drop blue + aspect": ["red", "green", "width", "height"],
    "drop blue + aspect, log size": ["red", "green", "log_width", "log_height"],
    "shape only": ["width", "height", "aspect"],
    "color only (RGB)": ["red", "green", "blue"],
    "HSV color + shape": vnb.FEATURE_SETS["hsv"],
}
# Chosen BEFORE seeing results, on theory alone: no feature that is an exact
# function of the others (blue = 1 - red - green, aspect = width/height), and
# log sizes because pixel sizes are right-skewed while a Gaussian is symmetric.
IMPROVED_FEATURES = ["red", "green", "log_width", "log_height"]

TARGET_ACCURACIES = [0.75, 0.80, 0.85, 0.90]   # E5
THRESHOLD_GRID = [round(0.34 + 0.005 * i, 3) for i in range(132)] + [0.999, 0.9999]
BIN_COUNTS = [2, 3, 5, 10, 20, 40]             # E2
DEFAULT_BINS = 10
CAL_BINS = 10                                  # E3


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def feature_value(row, name):
    if name.startswith("log_"):
        return math.log(float(row[name[4:]]))
    return float(row[name])


def vector(row, columns):
    return [feature_value(row, c) for c in columns]


# ---------------------------------------------------------------------------
# A second way to handle continuous features: discretize them
# ---------------------------------------------------------------------------

class DiscreteNaiveBayes:
    """Naive Bayes on BINNED features (the alternative to Gaussian).

    Each feature is cut into n_bins equal-frequency bins using cut points
    learned from the training data only. Then, per class, P(bin | class) is
    a smoothed count:

        P(bin b | class c) = (count(c, b) + alpha) / (n_c + alpha * n_bins)

    alpha = 1 is Laplace smoothing: a bin never seen for a class still gets a
    small probability instead of 0 (one zero would veto the whole product).
    No bell-curve shape is assumed, so skewed or two-humped features are fine,
    but information inside a bin is thrown away.
    """

    def __init__(self, n_bins=DEFAULT_BINS, alpha=1.0):
        self.n_bins = n_bins
        self.alpha = alpha
        self.cuts = []        # per feature: sorted interior cut points
        self.priors = {}
        self.log_probs = {}   # class -> per feature -> list of log P(bin|class)

    @staticmethod
    def equal_frequency_cuts(values, n_bins):
        """Cut points so each bin holds about the same number of training
        values. Duplicate cut points (from tied values) are merged."""
        ordered = sorted(values)
        n = len(ordered)
        cuts = sorted({ordered[min(n - 1, (k * n) // n_bins)] for k in range(1, n_bins)})
        return cuts

    def bin_index(self, j, x):
        # bisect_right: values equal to a cut point go to the bin above it.
        return bisect.bisect_right(self.cuts[j], x)

    def fit(self, examples):
        total = len(examples)
        num_features = len(examples[0][0])
        self.cuts = [self.equal_frequency_cuts([f[j] for f, _, _ in examples], self.n_bins)
                     for j in range(num_features)]
        for cls in CLASSES:
            rows = [f for f, label, _ in examples if label == cls]
            n_c = len(rows)
            self.priors[cls] = n_c / total
            per_feature = []
            for j in range(num_features):
                n_bins_j = len(self.cuts[j]) + 1
                counts = [0] * n_bins_j
                for f in rows:
                    counts[self.bin_index(j, f[j])] += 1
                denom = n_c + self.alpha * n_bins_j
                per_feature.append([math.log((c + self.alpha) / denom) for c in counts])
            self.log_probs[cls] = per_feature

    def posteriors(self, features):
        log_scores = {}
        for cls in CLASSES:
            s = math.log(self.priors[cls])
            for j, x in enumerate(features):
                s += self.log_probs[cls][j][self.bin_index(j, x)]
            log_scores[cls] = s
        biggest = max(log_scores.values())
        unnorm = {c: math.exp(s - biggest) for c, s in log_scores.items()}
        total = sum(unnorm.values())
        return {c: v / total for c, v in unnorm.items()}

    def predict(self, features, threshold):
        post = self.posteriors(features)
        best = max(post, key=post.get)
        return (UNKNOWN if post[best] < threshold else best), post


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def decide(post, threshold):
    best = max(post, key=post.get)
    return UNKNOWN if post[best] < threshold else best


def classification_metrics(true, pred):
    """Metrics that treat 'unable to identify' explicitly.

    coverage           answered / all
    selective_accuracy right / answered     (accuracy when it does answer)
    overall_accuracy   right / all          ('unable' counted as wrong)
    per class: precision = right c / answered c,
               recall    = right c / truly c  (a refusal is a miss)
    """
    n = len(true)
    answered = [p != UNKNOWN for p in pred]
    n_ans = sum(answered)
    right = sum(p == t for p, t in zip(pred, true))
    out = {
        "n": n,
        "coverage": n_ans / n,
        "selective_accuracy": right / n_ans if n_ans else float("nan"),
        "overall_accuracy": right / n,
        "per_class": {},
    }
    f1s = []
    for c in CLASSES:
        tp = sum(p == c and t == c for p, t in zip(pred, true))
        n_pred = sum(p == c for p in pred)
        n_true = sum(t == c for t in true)
        precision = tp / n_pred if n_pred else 0.0
        recall = tp / n_true if n_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        out["per_class"][c] = {"precision": precision, "recall": recall,
                               "f1": f1, "support": n_true, "predicted": n_pred}
    out["macro_f1"] = sum(f1s) / len(f1s)
    return out


def calibration(true, posts, n_bins=CAL_BINS):
    """Reliability of the TOP posterior. Crops are grouped by how confident
    the model said it was; in each group we compare that stated confidence
    with how often it was actually right.

    ECE (expected calibration error) = sum over groups of
        (group size / N) * |accuracy in group - mean confidence in group|
    0 means perfectly honest confidence; bigger means over- or
    under-confident."""
    bins = [[] for _ in range(n_bins)]
    for t, p in zip(true, posts):
        best = max(p, key=p.get)
        conf = p[best]
        # Top posterior is always >= 1/3 for 3 classes; confidence 1.0 goes
        # into the last bin.
        b = min(int(conf * n_bins), n_bins - 1)
        bins[b].append((conf, best == t))
    n = len(true)
    ece, table = 0.0, []
    for b, items in enumerate(bins):
        if not items:
            continue
        conf = sum(c for c, _ in items) / len(items)
        acc = sum(r for _, r in items) / len(items)
        ece += len(items) / n * abs(acc - conf)
        table.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": len(items),
                      "mean_confidence": conf, "accuracy": acc})
    mean_conf = sum(max(p.values()) for p in posts) / n
    share_99 = sum(max(p.values()) >= 0.99 for p in posts) / n
    return {"ece": ece, "bins": table, "mean_confidence": mean_conf,
            "share_confidence_ge_0.99": share_99}


def mcnemar(a_correct, b_correct):
    """McNemar's test: are two classifiers' accuracies on the SAME crops
    really different? Only the disagreements matter:
        b = A right, B wrong      c = A wrong, B right
    chi2 = (|b - c| - 1)^2 / (b + c)  (with continuity correction), 1 d.o.f.
    p-value = P(chi2_1 >= chi2) = erfc(sqrt(chi2 / 2))."""
    b = sum(x and not y for x, y in zip(a_correct, b_correct))
    c = sum(y and not x for x, y in zip(a_correct, b_correct))
    if b + c == 0:
        return {"a_only": b, "b_only": c, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return {"a_only": b, "b_only": c, "chi2": chi2, "p": math.erfc(math.sqrt(chi2 / 2))}


def confusion(true, pred, columns):
    return {t: {p: sum(1 for a, b in zip(true, pred) if a == t and b == p)
                for p in columns} for t in CLASSES}


def mean_sd(values):
    return vnb.mean_sd(values)


# ---------------------------------------------------------------------------
# Cross-validation machinery
# ---------------------------------------------------------------------------

def image_folds(rows, k=N_FOLDS, seed=RANDOM_SEED):
    """Same fold assignment as visdrone_nb.cross_validation."""
    images = sorted({r["image"] for r in rows})
    random.Random(seed).shuffle(images)
    return [set(images[i::k]) for i in range(k)]


def fold_splits(rows, mix="natural", k=N_FOLDS, seed=RANDOM_SEED):
    """Yield (fold number, train rows, test rows), split by image."""
    for i, test_images in enumerate(image_folds(rows, k, seed), start=1):
        train = [r for r in rows if r["image"] not in test_images]
        test = [r for r in rows if r["image"] in test_images]
        assert not ({r["image"] for r in train} & {r["image"] for r in test})
        if mix == "balanced":
            train, test = vnb.balance(train, seed + i), vnb.balance(test, seed + i)
        yield i, train, test


def make_model(kind, n_bins=DEFAULT_BINS):
    return GaussianNaiveBayes() if kind == "gaussian" else DiscreteNaiveBayes(n_bins)


def run_cv(rows, columns, kind="gaussian", mix="natural", n_bins=DEFAULT_BINS):
    """Cross-validate one model. Returns pooled test rows, true labels,
    posteriors and fold numbers (every crop appears exactly once)."""
    out = {"rows": [], "true": [], "posts": [], "fold": []}
    for i, train, test in fold_splits(rows, mix):
        model = make_model(kind, n_bins)
        model.fit([(vector(r, columns), r["label"], r["image"]) for r in train])
        for r in test:
            out["rows"].append(r)
            out["true"].append(r["label"])
            out["posts"].append(model.posteriors(vector(r, columns)))
            out["fold"].append(i)
    return out


def summarize(cv, threshold=THRESHOLD):
    """Pooled metrics at a threshold, forced metrics, per-fold spread, and
    calibration."""
    true, posts = cv["true"], cv["posts"]
    pred_t = [decide(p, threshold) for p in posts]
    pred_f = [decide(p, 0.0) for p in posts]
    folds = sorted(set(cv["fold"]))
    per_fold = []
    for k in folds:
        idx = [i for i, f in enumerate(cv["fold"]) if f == k]
        mt = classification_metrics([true[i] for i in idx], [pred_t[i] for i in idx])
        mf = classification_metrics([true[i] for i in idx], [pred_f[i] for i in idx])
        per_fold.append({"coverage": mt["coverage"],
                         "selective_accuracy": mt["selective_accuracy"],
                         "overall_accuracy": mt["overall_accuracy"],
                         "forced_accuracy": mf["overall_accuracy"],
                         "forced_macro_f1": mf["macro_f1"]})
    spread = {key: mean_sd([f[key] for f in per_fold]) for key in per_fold[0]}
    return {
        "at_threshold": classification_metrics(true, pred_t),
        "forced": classification_metrics(true, pred_f),
        "fold_mean_sd": spread,
        "calibration": calibration(true, posts),
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def rule_predict(row, cutoff=vnb.RULE_CUTOFF):
    """The 'tall and narrow means person' rule (never says 'other')."""
    return "person" if float(row["aspect"]) < cutoff else "car"


def tuned_cutoff(train):
    """Fairer version of the rule: pick the aspect cutoff that is most
    accurate on the TRAINING crops (the 0.75 cutoff was chosen by hand)."""
    grid = [round(0.30 + 0.05 * i, 2) for i in range(25)]   # 0.30 .. 1.50
    return max(grid, key=lambda c: sum(rule_predict(r, c) == r["label"] for r in train))


def run_baselines(rows, mix):
    out = {"rule": [], "tuned_rule": [], "majority": [], "true": [], "cutoffs": []}
    for _, train, test in fold_splits(rows, mix):
        cut = tuned_cutoff(train)
        majority = Counter(r["label"] for r in train).most_common(1)[0][0]
        out["cutoffs"].append(cut)
        for r in test:
            out["true"].append(r["label"])
            out["rule"].append(rule_predict(r))
            out["tuned_rule"].append(rule_predict(r, cut))
            out["majority"].append(majority)
    return out


# ---------------------------------------------------------------------------
# E5: threshold chosen on training data only (nested cross-validation)
# ---------------------------------------------------------------------------

def pick_threshold(true, posts, target):
    """Smallest threshold whose accuracy-when-answered reaches the target.
    Smallest = the agent answers as many crops as possible while still
    meeting the target. Falls back to the strictest threshold."""
    for t in THRESHOLD_GRID:
        m = classification_metrics(true, [decide(p, t) for p in posts])
        if m["coverage"] > 0 and m["selective_accuracy"] >= target:
            return t
    return THRESHOLD_GRID[-1]


def nested_threshold(rows, columns, kind="gaussian"):
    """Outer 5 folds for testing. Inside each outer training set, an inner
    4-fold cross-validation (also by image) produces honest posteriors for
    the training crops, and the threshold is picked from those. The outer
    test fold is touched only once, to measure the result."""
    results = {t: [] for t in TARGET_ACCURACIES}
    for i, train, test in fold_splits(rows):
        inner = run_cv_inner(train, columns, kind, seed=RANDOM_SEED + 100 * i)
        model = make_model(kind)
        model.fit([(vector(r, columns), r["label"], r["image"]) for r in train])
        test_true = [r["label"] for r in test]
        test_posts = [model.posteriors(vector(r, columns)) for r in test]
        for target in TARGET_ACCURACIES:
            t = pick_threshold(inner["true"], inner["posts"], target)
            m = classification_metrics(test_true, [decide(p, t) for p in test_posts])
            results[target].append({"threshold": t, "coverage": m["coverage"],
                                    "selective_accuracy": m["selective_accuracy"]})
    return results


def run_cv_inner(rows, columns, kind, seed):
    out = {"true": [], "posts": []}
    for test_images in image_folds(rows, N_FOLDS - 1, seed):
        train = [r for r in rows if r["image"] not in test_images]
        model = make_model(kind)
        model.fit([(vector(r, columns), r["label"], r["image"]) for r in train])
        for r in rows:
            if r["image"] in test_images:
                out["true"].append(r["label"])
                out["posts"].append(model.posteriors(vector(r, columns)))
    return out


def risk_coverage(true, posts):
    """Accuracy-when-answered vs coverage as the threshold rises."""
    pts = []
    for t in [1 / 3] + THRESHOLD_GRID:
        m = classification_metrics(true, [decide(p, t) for p in posts])
        if m["coverage"] > 0:
            pts.append({"threshold": t, "coverage": m["coverage"],
                        "selective_accuracy": m["selective_accuracy"]})
    return pts


# ---------------------------------------------------------------------------
# E6: failure analysis
# ---------------------------------------------------------------------------

def size_group(row):
    side = min(int(row["width"]), int(row["height"]))
    return "20-29 px" if side < 30 else "30-49 px" if side < 50 else "50+ px"


def failure_breakdown(cv, threshold=THRESHOLD):
    """Forced accuracy and refusal rate by VisDrone category, occlusion and
    box size, plus the most confidently wrong crops."""
    groups = {"visdrone_category": {}, "occlusion": {}, "size": {}}
    occl_names = {"0": "none", "1": "partial", "2": "heavy"}
    for r, t, p in zip(cv["rows"], cv["true"], cv["posts"]):
        best = max(p, key=p.get)
        keys = {"visdrone_category": r["visdrone_category"],
                "occlusion": occl_names.get(r["occlusion"], r["occlusion"]),
                "size": size_group(r)}
        for g, k in keys.items():
            d = groups[g].setdefault(k, {"n": 0, "right": 0, "refused": 0,
                                         "label": t, "predicted": Counter()})
            d["n"] += 1
            d["right"] += best == t
            d["refused"] += p[best] < threshold
            d["predicted"][best] += 1
    table = {g: {k: {"n": d["n"], "class": d["label"],
                     "forced_accuracy": d["right"] / d["n"],
                     "refusal_rate": d["refused"] / d["n"],
                     "most_predicted": d["predicted"].most_common(1)[0][0]}
                 for k, d in sorted(v.items(), key=lambda kv: -kv[1]["n"])}
             for g, v in groups.items()}

    wrong = [(max(p.values()), r, t, max(p, key=p.get))
             for r, t, p in zip(cv["rows"], cv["true"], cv["posts"])
             if max(p, key=p.get) != t]
    n_errors = len(wrong)
    confident = [w for w in wrong if w[0] >= 0.95]
    wrong.sort(key=lambda w: -w[0])
    # Most confident errors, at most 2 per (true, predicted) pair for variety.
    picked, per_pair = [], Counter()
    for conf, r, t, b in wrong:
        if per_pair[(t, b)] < 2:
            per_pair[(t, b)] += 1
            picked.append({"image": r["image"], "left": int(r["left"]),
                           "top": int(r["top"]), "width": int(r["width"]),
                           "height": int(r["height"]), "true": t,
                           "visdrone_category": r["visdrone_category"],
                           "predicted": b, "confidence": conf})
        if len(picked) == 8:
            break
    return {"groups": table, "n_errors_forced": n_errors,
            "confident_errors_ge_0.95": len(confident),
            "examples": picked}


# ---------------------------------------------------------------------------
# E7: speed
# ---------------------------------------------------------------------------

def time_per_prediction(rows, columns, repeats=3):
    model = GaussianNaiveBayes()
    model.fit([(vector(r, columns), r["label"], r["image"]) for r in rows])
    vecs = [vector(r, columns) for r in rows[:2000]]
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for v in vecs:
            model.predict(v, THRESHOLD)
        best = min(best, (time.perf_counter() - start) / len(vecs))
    return best


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:5.1f}%"


def pm(ms):
    return f"{100 * ms[0]:.1f}% +/- {100 * ms[1]:.1f}"


def print_heading(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def print_per_class(name, m):
    print(f"  {name}")
    print(f"    {'class':<7}{'precision':>10}{'recall':>9}{'F1':>8}{'support':>9}")
    for c in CLASSES:
        d = m["per_class"][c]
        print(f"    {c:<7}{pct(d['precision']):>10}{pct(d['recall']):>9}"
              f"{pct(d['f1']):>8}{d['support']:>9}")
    print(f"    macro F1 {pct(m['macro_f1'])}")


def print_confusion(title, cm, columns, names=None):
    names = names or columns
    print(f"  {title}   (rows = truth, columns = prediction)")
    print("    " + " " * 8 + "".join(f"{n:>9}" for n in names))
    for t in CLASSES:
        print(f"    {t:<8}" + "".join(f"{cm[t][p]:>9}" for p in columns))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--figures-only", action="store_true",
                        help="redraw the figures from an existing final_results.json")
    parser.add_argument("--data-dir", default=os.environ.get(
        "VISDRONE_DIR", os.path.join(HERE, "data", "VisDrone2019-DET-val")))
    args = parser.parse_args()

    rows = vnb.load_rows(vnb.CSV_PATH)
    if args.figures_only:
        with open(os.path.join(HERE, "final_results.json"), encoding="utf-8") as f:
            make_figures(rows, json.load(f), args.data_dir)
        return
    n_images = len({r["image"] for r in rows})
    counts = Counter(r["label"] for r in rows)
    results = {"dataset": {"crops": len(rows), "images": n_images,
                           "class_counts": dict(counts), "folds": N_FOLDS,
                           "threshold": THRESHOLD}}
    print(f"VisDrone2019-DET-val: {len(rows)} crops from {n_images} images "
          f"({', '.join(f'{c} {counts[c]}' for c in CLASSES)}). "
          f"{N_FOLDS}-fold cross-validation split by image; threshold {THRESHOLD}.")

    # ---------------- E1: headline metrics vs baselines ----------------
    print_heading("E1  Headline results: Gaussian NB (checkpoint features) vs baselines")
    cvs = {}
    for mix in ("natural", "balanced"):
        cv = run_cv(rows, CHECKPOINT_FEATURES, "gaussian", mix)
        cvs[mix] = cv
        s = summarize(cv)
        base = run_baselines(rows, mix)
        base_m = {k: classification_metrics(base["true"], base[k])
                  for k in ("rule", "tuned_rule", "majority")}
        nb_forced_right = [decide(p, 0) == t for p, t in zip(cv["posts"], cv["true"])]
        # Baselines are generated in the same fold/row order as run_cv.
        assert base["true"] == cv["true"]
        tests = {k: mcnemar(nb_forced_right, [p == t for p, t in zip(base[k], base["true"])])
                 for k in ("rule", "tuned_rule", "majority")}
        results[f"E1_{mix}"] = {"nb": s, "baselines": base_m, "mcnemar_nb_forced_vs": tests,
                                "tuned_cutoffs": base["cutoffs"]}

        at, fo = s["at_threshold"], s["forced"]
        print(f"\n{mix.upper()} class mix ({at['n']} test crops, pooled over folds)")
        print(f"  NB coverage at {THRESHOLD}: {pct(at['coverage'])} answered, "
              f"{pct(1 - at['coverage'])} 'unable to identify'")
        print(f"  NB accuracy when it answers (selective): {pct(at['selective_accuracy'])}")
        print(f"  NB overall accuracy ('unable' = wrong):  {pct(at['overall_accuracy'])}")
        print(f"  NB forced accuracy (never refuses):      {pct(fo['overall_accuracy'])}"
              f"   fold mean {pm(s['fold_mean_sd']['forced_accuracy'])}")
        for k, name in (("rule", "tall-and-narrow rule (cutoff 0.75)"),
                        ("tuned_rule", "rule with cutoff tuned on training"),
                        ("majority", "always guess the most common class")):
            t = tests[k]
            print(f"  {name:<38} {pct(base_m[k]['overall_accuracy'])}   "
                  f"McNemar vs NB forced: NB-only right {t['a_only']}, "
                  f"baseline-only right {t['b_only']}, chi2 {t['chi2']:.1f}, "
                  f"p {t['p']:.2g}")
        print(f"  tuned cutoffs per fold: {base['cutoffs']}")
        print_per_class("NB forced", fo)
        print_per_class(f"NB at threshold {THRESHOLD} (refusal = miss for recall)", at)
        print_per_class("tall-and-narrow rule", base_m["rule"])
        print_confusion(f"NB at {THRESHOLD}", confusion(cv["true"],
                        [decide(p, THRESHOLD) for p in cv["posts"]], CLASSES + [UNKNOWN]),
                        CLASSES + [UNKNOWN], CLASSES + ["unable"])
        print_confusion("rule", confusion(base["true"], base["rule"], CLASSES), CLASSES)
        results[f"E1_{mix}"]["confusion_nb"] = confusion(
            cv["true"], [decide(p, THRESHOLD) for p in cv["posts"]], CLASSES + [UNKNOWN])
        results[f"E1_{mix}"]["confusion_rule"] = confusion(base["true"], base["rule"], CLASSES)

    # ---------------- E2: Gaussian vs discretized ----------------
    print_heading("E2  Continuous features: Gaussian vs discretized Naive Bayes")
    print("Same 6 checkpoint features. Discretized = equal-frequency bins learned on\n"
          "each training fold, Laplace smoothing (alpha = 1).\n")
    e2 = {}
    print(f"  {'model':<26}{'forced acc':>11}{'macro F1':>10}{'coverage':>10}"
          f"{'sel. acc':>10}{'ECE':>8}")
    for name, kind, nb_ in ([("Gaussian", "gaussian", None)] +
                            [(f"discretized, {b} bins", "discrete", b) for b in BIN_COUNTS]):
        cv = run_cv(rows, CHECKPOINT_FEATURES, kind, "natural", nb_ or DEFAULT_BINS)
        s = summarize(cv)
        e2[name] = {"summary": s, "bins": nb_}
        if kind == "discrete" and nb_ == DEFAULT_BINS:
            cvs["discrete"] = cv
        print(f"  {name:<26}{pct(s['forced']['overall_accuracy']):>11}"
              f"{pct(s['forced']['macro_f1']):>10}{pct(s['at_threshold']['coverage']):>10}"
              f"{pct(s['at_threshold']['selective_accuracy']):>10}"
              f"{s['calibration']['ece']:>8.3f}")
    bal = summarize(run_cv(rows, CHECKPOINT_FEATURES, "discrete", "balanced"))
    e2["discretized balanced"] = {"summary": bal, "bins": DEFAULT_BINS}
    print(f"\n  Balanced mix, forced accuracy: Gaussian "
          f"{pct(results['E1_balanced']['nb']['forced']['overall_accuracy'])}, "
          f"discretized {DEFAULT_BINS} bins {pct(bal['forced']['overall_accuracy'])}")
    # Significance of the discretized model (10 bins) against the others,
    # on exactly the same crops (natural mix, forced).
    base = run_baselines(rows, "natural")
    assert base["true"] == cvs["discrete"]["true"]
    disc_right = [decide(p, 0) == t for p, t in zip(cvs["discrete"]["posts"], cvs["discrete"]["true"])]
    others = {"Gaussian": [decide(p, 0) == t for p, t in
                           zip(cvs["natural"]["posts"], cvs["natural"]["true"])]}
    for k in ("rule", "tuned_rule"):
        others[k] = [p == t for p, t in zip(base[k], base["true"])]
    e2["mcnemar_discretized_vs"] = {}
    for k, right in others.items():
        t = mcnemar(disc_right, right)
        e2["mcnemar_discretized_vs"][k] = t
        print(f"  McNemar, discretized (10 bins) vs {k}: discretized-only right "
              f"{t['a_only']}, {k}-only right {t['b_only']}, chi2 {t['chi2']:.1f}, p {t['p']:.2g}")
    print_per_class(f"Discretized ({DEFAULT_BINS} bins), forced",
                    e2[f"discretized, {DEFAULT_BINS} bins"]["summary"]["forced"])
    print_per_class(f"Discretized ({DEFAULT_BINS} bins) at threshold {THRESHOLD}",
                    e2[f"discretized, {DEFAULT_BINS} bins"]["summary"]["at_threshold"])
    results["E2"] = e2

    # ---------------- E3 + E4: calibration and feature ablation ----------------
    print_heading("E3/E4  Over-confidence (calibration) and feature ablation (Gaussian NB)")
    print("ECE = expected calibration error (0 = confidence matches accuracy).\n"
          "'conf>=.99' = share of crops where the model claims at least 99% certainty.\n")
    print(f"  {'features':<30}{'forced':>8}{'bal.':>8}{'mF1':>8}{'cover':>8}"
          f"{'sel.acc':>9}{'ECE':>7}{'conf>=.99':>10}")
    e4 = {}
    for name, columns in FEATURE_SETS.items():
        cv = cvs["natural"] if columns == CHECKPOINT_FEATURES else run_cv(rows, columns)
        s = summarize(cv)
        sb = summarize(run_cv(rows, columns, mix="balanced"))
        e4[name] = {"columns": columns, "summary": s,
                    "balanced_forced_accuracy": sb["forced"]["overall_accuracy"],
                    "balanced_fold_mean_sd": sb["fold_mean_sd"]["forced_accuracy"]}
        if columns == IMPROVED_FEATURES:
            cvs["improved"] = cv
            cvs["improved_balanced_summary"] = sb
        c = s["calibration"]
        print(f"  {name:<30}{pct(s['forced']['overall_accuracy']):>8}"
              f"{pct(sb['forced']['overall_accuracy']):>8}{pct(s['forced']['macro_f1']):>8}"
              f"{pct(s['at_threshold']['coverage']):>8}"
              f"{pct(s['at_threshold']['selective_accuracy']):>9}{c['ece']:>7.3f}"
              f"{pct(c['share_confidence_ge_0.99']):>10}")
    results["E4"] = e4
    results["E3_reliability"] = {
        "checkpoint": e4["checkpoint (all 6)"]["summary"]["calibration"],
        "improved": e4["drop blue + aspect, log size"]["summary"]["calibration"],
        "discretized": e2[f"discretized, {DEFAULT_BINS} bins"]["summary"]["calibration"],
    }
    imp = e4["drop blue + aspect, log size"]["summary"]
    ck = e4["checkpoint (all 6)"]["summary"]
    print("\n  Reliability (checkpoint features): confidence bin -> actual accuracy")
    for b in ck["calibration"]["bins"]:
        print(f"    {b['lo']:.1f}-{b['hi']:.1f}: {b['n']:5d} crops, says "
              f"{pct(b['mean_confidence'])}, right {pct(b['accuracy'])}")
    print("  Reliability (improved features: red, green, log width, log height)")
    for b in imp["calibration"]["bins"]:
        print(f"    {b['lo']:.1f}-{b['hi']:.1f}: {b['n']:5d} crops, says "
              f"{pct(b['mean_confidence'])}, right {pct(b['accuracy'])}")
    ck_right = [decide(p, 0) == t for p, t in zip(cvs["natural"]["posts"], cvs["natural"]["true"])]
    im_right = [decide(p, 0) == t for p, t in zip(cvs["improved"]["posts"], cvs["improved"]["true"])]
    t = mcnemar(im_right, ck_right)
    results["E4_mcnemar_improved_vs_checkpoint"] = t
    print(f"\n  McNemar, improved vs checkpoint features (forced): improved-only right "
          f"{t['a_only']}, checkpoint-only right {t['b_only']}, chi2 {t['chi2']:.1f}, p {t['p']:.2g}")
    print_per_class("Improved features, forced", imp["forced"])

    # ---------------- E5: threshold chosen on training data ----------------
    print_heading("E5  Threshold chosen on TRAINING data only (nested cross-validation)")
    print("For each target 'accuracy when answered', the inner CV on the 4 training\n"
          "folds picks the smallest threshold reaching it; the held-out fold then\n"
          "shows whether the promise holds on images the agent never saw.\n")
    e5 = {}
    for name, columns, kind in (("checkpoint (all 6)", CHECKPOINT_FEATURES, "gaussian"),
                                ("improved", IMPROVED_FEATURES, "gaussian"),
                                ("discretized (10 bins)", CHECKPOINT_FEATURES, "discrete")):
        res = nested_threshold(rows, columns, kind)
        e5[name] = {}
        print(f"  {name}")
        for target in TARGET_ACCURACIES:
            fr = res[target]
            sel = mean_sd([f["selective_accuracy"] for f in fr])
            cov = mean_sd([f["coverage"] for f in fr])
            ths = [f["threshold"] for f in fr]
            e5[name][str(target)] = {"folds": fr, "selective_accuracy": sel, "coverage": cov}
            print(f"    target {pct(target)}: thresholds {ths} -> held-out accuracy when "
                  f"answered {pm(sel)}, coverage {pm(cov)}")
    results["E5"] = e5
    results["risk_coverage"] = {
        "checkpoint": risk_coverage(cvs["natural"]["true"], cvs["natural"]["posts"]),
        "improved": risk_coverage(cvs["improved"]["true"], cvs["improved"]["posts"]),
        "discretized": risk_coverage(cvs["discrete"]["true"], cvs["discrete"]["posts"]),
    }

    # ---------------- E6: failure analysis ----------------
    print_heading("E6  Failure analysis (checkpoint features, natural mix, forced)")
    e6 = failure_breakdown(cvs["natural"])
    results["E6"] = e6
    for g, title in (("visdrone_category", "by VisDrone category"),
                     ("size", "by box size (shorter side)"), ("occlusion", "by occlusion")):
        print(f"  {title}:")
        for k, d in e6["groups"][g].items():
            extra = f" (class {d['class']}, usually called {d['most_predicted']})" \
                if g == "visdrone_category" else ""
            print(f"    {k:<16}{d['n']:6d} crops  accuracy {pct(d['forced_accuracy'])}  "
                  f"refused {pct(d['refusal_rate'])}{extra}")
    print(f"  {e6['n_errors_forced']} forced errors; {e6['confident_errors_ge_0.95']} of "
          f"them made with >= 95% confidence (the threshold cannot catch those).")
    print("  Most confident mistakes:")
    for ex in e6["examples"]:
        print(f"    {ex['visdrone_category']:<16} called {ex['predicted']:<7} "
              f"P={ex['confidence']:.4f}  {ex['width']}x{ex['height']} in {ex['image']}")

    # ---------------- E7: speed ----------------
    sec = time_per_prediction(rows, CHECKPOINT_FEATURES)
    results["E7_seconds_per_prediction"] = sec
    print_heading("E7  Speed")
    print(f"  {sec * 1e6:.1f} microseconds per classification in pure Python "
          f"(about {1 / sec:,.0f} boxes per second on one CPU core).")

    with open(os.path.join(HERE, "final_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("\nSaved final_results.json")

    if not args.no_charts:
        make_figures(rows, results, args.data_dir)


# ---------------------------------------------------------------------------
# Figures (optional: matplotlib; the failure montage also needs Pillow + data)
# ---------------------------------------------------------------------------

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1b9e77"
CLASS_COLOR = {"person": ORANGE, "car": BLUE, "other": GREEN}


def make_figures(rows, results, data_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures")
        return
    vnb._style(plt)
    fig_gaussian_fit(plt, rows)
    fig_calibration(plt, results)
    fig_risk_coverage(plt, results)
    fig_ablation(plt, results)
    fig_failures(plt, results, data_dir)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, name), dpi=160)
    print(f"Saved {name}")


def fig_gaussian_fit(plt, rows):
    """Why log sizes: the class histograms of width are right-skewed, so a
    symmetric bell curve fits poorly; on a log scale they are closer to
    bell-shaped."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, use_log in zip(axes, (False, True)):
        for cls in CLASSES:
            xs = [float(r["width"]) for r in rows if r["label"] == cls]
            if use_log:
                xs = [math.log(x) for x in xs]
            lo, hi = (math.log(20), math.log(400)) if use_log else (20, 250)
            ax.hist(xs, bins=40, range=(lo, hi), density=True, alpha=0.35,
                    color=CLASS_COLOR[cls], label=f"{cls} (data)")
            m = sum(xs) / len(xs)
            v = sum((x - m) ** 2 for x in xs) / len(xs)
            grid = [lo + (hi - lo) * i / 200 for i in range(201)]
            ax.plot(grid, [math.exp(-(g - m) ** 2 / (2 * v)) / math.sqrt(2 * math.pi * v)
                           for g in grid], color=CLASS_COLOR[cls], linewidth=2,
                    label=f"{cls} (Gaussian fit)")
        ax.set_xlabel("log(box width in px)" if use_log else "box width (px)")
        ax.set_ylabel("density")
        ax.set_title("Log width: closer to a bell curve" if use_log
                     else "Raw width: skewed, bell curve fits poorly")
        if use_log:
            ticks = [20, 50, 100, 200, 400]
            ax.set_xticks([math.log(t) for t in ticks])
            ax.set_xticklabels([f"ln {t}" for t in ticks])
    axes[0].legend(fontsize=7.5, ncol=1)
    _save(fig, "fig_gaussian_fit.png")
    plt.close(fig)


def fig_calibration(plt, results):
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([1 / 3, 1], [1 / 3, 1], color="#9a9893", linestyle="--", linewidth=1,
            label="perfectly calibrated")
    for key, name, color in (("checkpoint", "Gaussian, checkpoint features", BLUE),
                             ("improved", "Gaussian, improved features", GREEN),
                             ("discretized", "discretized (10 bins)", ORANGE)):
        cal = results["E3_reliability"][key]
        b = [x for x in cal["bins"] if x["n"] >= 20]
        ax.plot([x["mean_confidence"] for x in b], [x["accuracy"] for x in b],
                marker="o", color=color, linewidth=2, markersize=5,
                label=f"{name} (ECE {cal['ece']:.3f})")
    ax.set_xlim(0.33, 1.01)
    ax.set_ylim(0.2, 1.01)
    ax.set_xlabel("stated confidence (top posterior)")
    ax.set_ylabel("actual accuracy")
    ax.set_title("Reliability: below the diagonal = over-confident")
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.legend(fontsize=8, loc="upper left")
    _save(fig, "fig_calibration.png")
    plt.close(fig)


def fig_risk_coverage(plt, results):
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    for key, name, color in (("checkpoint", "Gaussian, checkpoint features", BLUE),
                             ("improved", "Gaussian, improved features", GREEN),
                             ("discretized", "discretized (10 bins)", ORANGE)):
        pts = results["risk_coverage"][key]
        ax.plot([p["coverage"] for p in pts], [p["selective_accuracy"] for p in pts],
                color=color, linewidth=2, label=name)
        p70 = min(pts, key=lambda p: abs(p["threshold"] - THRESHOLD))
        ax.plot([p70["coverage"]], [p70["selective_accuracy"]], marker="o",
                color=color, markersize=6)
    rule = results["E1_natural"]["baselines"]["rule"]["overall_accuracy"]
    ax.plot([1.0], [rule], marker="s", color="#52514e", markersize=7, linestyle="none",
            label=f"tall-and-narrow rule ({100 * rule:.1f}%)")
    ax.set_xlabel("coverage (share of crops answered)")
    ax.set_ylabel("accuracy when answered")
    ax.set_title("Answering less often buys accuracy (dot = 0.70)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.set_xlim(0, 1.02)
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, "fig_risk_coverage.png")
    plt.close(fig)


def fig_ablation(plt, results):
    names = list(results["E4"])
    acc = [results["E4"][n]["summary"]["forced"]["overall_accuracy"] for n in names]
    bal = [results["E4"][n]["balanced_forced_accuracy"] for n in names]
    ece = [results["E4"][n]["summary"]["calibration"]["ece"] for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    y = list(range(len(names)))[::-1]
    h = 0.38
    for ax in (a1, a2):
        ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
    a1.barh([v + h / 2 for v in y], acc, height=h, color=BLUE, label="natural mix")
    a1.barh([v - h / 2 for v in y], bal, height=h, color=ORANGE, label="balanced mix")
    a1.set_yticks(y)
    a1.set_yticklabels(names)
    a1.set_xlim(0, 1)
    a1.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    a1.set_title("Forced accuracy (higher is better)")
    a1.legend(fontsize=8, loc="lower right")
    a2.barh(y, ece, height=0.6, color="#52514e")
    a2.set_title("Calibration error, ECE (lower is better)")
    for v, e in zip(y, ece):
        a2.text(e + 0.004, v, f"{e:.3f}", va="center", fontsize=8)
    a2.set_xlim(0, max(ece) * 1.25)
    _save(fig, "fig_ablation.png")
    plt.close(fig)


def fig_failures(plt, results, data_dir):
    try:
        from PIL import Image
    except ImportError:
        print("Pillow not installed: skipping fig_failures.png")
        return
    img_dir = os.path.join(data_dir, "images")
    if not os.path.isdir(img_dir):
        print(f"VisDrone images not found in {data_dir}: skipping fig_failures.png")
        return
    examples = results["E6"]["examples"]
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.0))
    for ax, ex in zip(axes.flat, examples):
        with Image.open(os.path.join(img_dir, ex["image"])) as im:
            pad = max(ex["width"], ex["height"]) // 3
            box = (max(0, ex["left"] - pad), max(0, ex["top"] - pad),
                   min(im.width, ex["left"] + ex["width"] + pad),
                   min(im.height, ex["top"] + ex["height"] + pad))
            crop = im.convert("RGB").crop(box)
        ax.imshow(crop)
        x0, y0 = ex["left"] - box[0], ex["top"] - box[1]
        ax.add_patch(plt.Rectangle((x0, y0), ex["width"], ex["height"], fill=False,
                                   edgecolor="#ffd400", linewidth=1.5))
        ax.set_title(f"{ex['visdrone_category']} -> {ex['predicted']}\n"
                     f"P = {ex['confidence']:.3f}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    for ax in list(axes.flat)[len(examples):]:
        ax.axis("off")
    fig.suptitle("Most confident mistakes (true VisDrone category -> NB label)",
                 fontsize=10.5, fontweight="bold")
    _save(fig, "fig_failures.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
