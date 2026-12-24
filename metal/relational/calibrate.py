from structure import context, PARTS, Path, json, sys
from motion import calibrate, data_features

if __name__ == "__main__":
    t, r = map(Path, sys.argv[1:3])
    for part in sys.argv[3:] or PARTS:
        g, h, dim, a, X = context(t, part)
        out = r / part
        d = json.loads((out / "split.json").read_text())["selected"]
        print(part, a, h, dim, d, flush=True)
        features = data_features(g, X, d)
        calibrate(r, out, g, h, dim, a, features)
