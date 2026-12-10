"""H-pair-F1 scorer = the frozen learn/hpair_score.py (D0146, sha eee9cb02...) through a thin adapter (D0149):
  * looks: conf at N16 and N64 only -> Bonferroni alpha = 0.05 / 2 (HS.ALPHA), gating effects = ("conf",);
  * the frozen scorer keeps only results with roots (151, 152) (the F0 main roots): the adapter stages copies of the F1
    main-root results (161, 162) with `roots` relabelled and the original kept as `roots_f1`, symlinking the npz;
    canary / test roots are never staged;
  * the verdict keeps S_conf only (the frozen scorer's S_mob field is dropped: not part of this design).
Everything else (J, completeness = 4 sites x 1024 eval at scale 1, S = mean of site means, two-stage site bootstrap,
t-interval on site means with 3 df, LB = min, gate S >= 20 min and LB > 0 at >= 1 N) is the frozen code unchanged.

  python -m optsearch.learn.hpair_f1_score FETCH_DIR OUT_JSON
"""
import glob, json, os, sys, tempfile

F1_MAIN = (161, 162)


def main(fetch, out_json):
    from . import hpair_score as HS
    HS.ALPHA = 0.05 / 2
    HS.GATING = ("conf",)
    with tempfile.TemporaryDirectory(prefix="hpf1-") as td:
        n = 0
        for p in sorted(glob.glob(os.path.join(fetch, "**", "hpair_conf_*.json"), recursive=True)):
            r = json.load(open(p))
            if r.get("fidelity") != "F1" or tuple(r.get("roots", ())) != F1_MAIN:
                continue
            d = os.path.join(td, f"j{n:03d}")
            os.makedirs(d)
            base = os.path.basename(p)[:-5]
            json.dump(dict(r, roots=[151, 152], roots_f1=list(F1_MAIN)), open(os.path.join(d, base + ".json"), "w"))
            os.symlink(os.path.abspath(p[:-5] + ".npz"), os.path.join(d, base + ".npz"))
            n += 1
        HS.main(td, out_json)
    v = json.load(open(out_json))
    v["verdict"] = dict(S_conf_F1=v["verdict"]["S_conf"])
    v.update(fidelity="F1", alpha_bonf=HS.ALPHA, n_results=n, adapter="learn/hpair_f1_score.py")
    json.dump(v, open(out_json, "w"), indent=1, default=float)
    print("F1 verdict:", v["verdict"])


if __name__ == "__main__":
    main(*sys.argv[1:3])
