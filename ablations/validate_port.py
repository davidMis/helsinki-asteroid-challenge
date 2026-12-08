import json, sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import score
DEV = Path.home()/"Projects/helsinki-asteroid-challenge-dev"
diffs = []
for d in glob.glob(str(DEV/"outputs/calibration/20260907_ot_convex_final_v1/**/matlab/*/"), recursive=True):
    req = json.load(open(Path(d)/"matlab_request.json")); res = json.load(open(Path(d)/"matlab_result.json"))
    jobs = {j.get("candidate_id"): j for j in req["jobs"]}
    for row in res["rows"]:
        j = jobs[row["candidate_id"]]
        fix = lambda p: Path(str(p).replace("/Projects/helsinki-asteroid-challenge/", "/Projects/helsinki-asteroid-challenge-dev/"))
        t, c = fix(j["target_stl"]), fix(j["candidate_stl"])
        if not (t.exists() and c.exists()): continue
        ours = score.two_d_metric(t, c, 0.0)
        diffs.append(ours - row["scores"])
        print(f'{row["candidate_id"]:60s} matlab={row["scores"]:.5f} port={ours:.5f} diff={ours-row["scores"]:+.5f}')
import numpy as np
d = np.array(diffs); print("n", len(d), "mean diff", d.mean(), "max |diff|", np.abs(d).max())
