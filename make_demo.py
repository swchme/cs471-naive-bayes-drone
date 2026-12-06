"""
Build the interactive classroom demo: demo/nb_demo.html

One self-contained HTML file (no internet, no Python needed to open it):
  * 6 real VisDrone photos with every box colored by the Naive Bayes label,
  * a live threshold slider and a Gaussian / binned model switch,
  * click a box to see its posteriors and the per-feature evidence,
  * a "build an object" panel with sliders for color and box size.

Honest by construction: the models in the page are trained on every image
EXCEPT the 6 demo photos, so what the class sees is held-out performance.
The page re-implements the same math in JavaScript and checks itself against
the posteriors Python computed (badge at the top; also tests/test_demo.py).

Run (needs Pillow and the VisDrone images):
    python make_demo.py --data-dir path/to/VisDrone2019-DET-val
Then double-click demo/nb_demo.html.
"""

import argparse
import base64
import importlib.util
import io
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = os.path.join(HERE, "demo", "demo_template.html")
OUT = os.path.join(HERE, "demo", "nb_demo.html")

_spec = importlib.util.spec_from_file_location(
    "final_experiments", os.path.join(HERE, "final_experiments.py"))
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)

FEATURES = fx.CHECKPOINT_FEATURES
CLASSES = fx.CLASSES
# The two photos behind the report's most confident mistakes (Figure 3):
# red cars seen lengthwise called "person", and a truck called "car".
FAILURE_IMAGES = ["0000129_02411_d_0000138.jpg", "0000103_02964_d_0000030.jpg"]
N_VARIED = 4          # plus 4 photos chosen for a good mix of all 3 classes
MAX_BOXES = 70        # skip very crowded photos (unreadable on a projector)
MAX_WIDTH = 1280      # photos are downscaled to keep the file small


def pick_images(rows):
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image"], []).append(r)
    candidates = []
    for image, rs in by_image.items():
        c = Counter(r["label"] for r in rs)
        if image in FAILURE_IMAGES or len(rs) > MAX_BOXES:
            continue
        candidates.append((-min(c[k] for k in CLASSES), -len(rs), image))
    picked, sequences = [], {i[:7] for i in FAILURE_IMAGES}
    for _, _, image in sorted(candidates):
        if image[:7] not in sequences:          # one photo per video sequence
            picked.append(image)
            sequences.add(image[:7])
        if len(picked) == N_VARIED:
            break
    # Varied photos first (a good opening), the failure cases last.
    return picked + FAILURE_IMAGES, by_image


def encode_photo(path):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, MAX_WIDTH / w)
        small = im.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=82)
    return w, h, "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description="Build demo/nb_demo.html")
    parser.add_argument("--data-dir", default=os.environ.get(
        "VISDRONE_DIR", os.path.join(HERE, "data", "VisDrone2019-DET-val")))
    args = parser.parse_args()
    img_dir = os.path.join(args.data_dir, "images")
    if not os.path.isdir(img_dir):
        sys.exit(f"VisDrone images not found in {args.data_dir} (use --data-dir)")

    rows = fx.vnb.load_rows(fx.vnb.CSV_PATH)
    demo_images, by_image = pick_images(rows)
    train = [r for r in rows if r["image"] not in set(demo_images)]
    examples = [(fx.vector(r, FEATURES), r["label"], r["image"]) for r in train]

    gnb = fx.GaussianNaiveBayes()
    gnb.fit(examples)
    dnb = fx.DiscreteNaiveBayes(fx.DEFAULT_BINS)
    dnb.fit(examples)

    photos = []
    for image in demo_images:
        w, h, uri = encode_photo(os.path.join(img_dir, image))
        boxes = []
        for r in by_image[image]:
            x = fx.vector(r, FEATURES)
            boxes.append({
                "left": int(r["left"]), "top": int(r["top"]),
                "width": int(r["width"]), "height": int(r["height"]),
                "label": r["label"], "category": r["visdrone_category"],
                "x": x,
                "py": {"gaussian": [gnb.posteriors(x)[c] for c in CLASSES],
                       "discrete": [dnb.posteriors(x)[c] for c in CLASSES]},
            })
        photos.append({"name": image, "width": w, "height": h, "src": uri,
                       "boxes": boxes})
        print(f"  {image}: {len(boxes)} boxes "
              f"({dict(Counter(b['label'] for b in boxes))})")

    data = {
        "classes": CLASSES,
        "features": FEATURES,
        "threshold": fx.THRESHOLD,
        "rule_cutoff": fx.vnb.RULE_CUTOFF,
        "training": {"crops": len(train),
                     "images": len({r["image"] for r in train}),
                     "class_counts": dict(Counter(r["label"] for r in train))},
        "gaussian": {"priors": [gnb.priors[c] for c in CLASSES],
                     "means": [gnb.means[c] for c in CLASSES],
                     "vars": [gnb.vars[c] for c in CLASSES]},
        "discrete": {"priors": [dnb.priors[c] for c in CLASSES],
                     "cuts": dnb.cuts,
                     "log_probs": [dnb.log_probs[c] for c in CLASSES]},
        "photos": photos,
    }
    with open(TEMPLATE, encoding="utf-8") as f:
        page = f.read()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    assert "__NB_DATA__" in page
    page = page.replace("__NB_DATA__", blob)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"Trained on {len(train)} crops from {data['training']['images']} other images.")
    print(f"Wrote {os.path.relpath(OUT, HERE)} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
