import os
import re
import numpy as np
from raster import rasterize
from utils import load_image_from_npygz


def main() -> None:
    output_dir = "/home/gabri/assignment1/output"
    tests_dir = "/home/gabri/assignment1/tests"
    pattern = re.compile(r"^(test\d+)_(\d+)_(\d+)_(aa|noaa)\.npy\.gz$")

    files = sorted([f for f in os.listdir(output_dir) if f.endswith(".npy.gz")])

    total = 0
    failed = 0
    for f in files:
        m = pattern.match(f)
        if not m:
            continue
        test_name, w, h, aa_flag = m.groups()
        w = int(w)
        h = int(h)
        antialias = (aa_flag == "aa")
        svg_file = os.path.join(tests_dir, f"{test_name}.svg")
        ref = load_image_from_npygz(os.path.join(output_dir, f))
        out = rasterize(svg_file, w, h, output_file=None, antialias=antialias)

        diff = np.any(~np.isclose(out, ref, rtol=0, atol=1 / 512), axis=-1)
        n_diff = int(np.sum(diff))
        total += 1
        if n_diff != 0:
            failed += 1
            print(f"FAIL {f}: {n_diff} pixels differ")
        else:
            print(f"PASS {f}")

    print(f"\nSummary: {total - failed}/{total} passed")


if __name__ == "__main__":
    main()
