"""Recreate an earlier ASTRA revision and three isolated research variants.

Use python -m tools.mass_controls --astra ../ASTRA-LES --out runs/variants.
No checkout is modified. Build each generated les directory separately.
"""

import argparse
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path

from tools.rigid_audit import MASS_CONTROLS

REV = "09c66935b66c90d2cd6b5998dddf1249ea9a1bde"


def insert(s, b, a):
    if s.count(b) != 1:
        raise ValueError("unexpected ASTRA source context")
    return s.replace(b, a)


def variant(source, root, mode):
    out = root / ("mass-" + mode)
    out.mkdir(exist_ok=False)
    archive = subprocess.check_output(
        [
            "git",
            "-C",
            str(source),
            "archive",
            "--format=zip",
            REV,
            "les",
            "solver/physics/types.h",
            "solver/core/parallel.h",
        ]
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        z.extractall(out)
    if mode == "base":
        print(out)
        return
    p = out / "les/surface.h"
    f = out / "les/flow.cpp"
    s = p.read_text()
    c = f.read_text()
    if mode in ("global", "band"):
        # A post-collision correction in the accepted state avoids altering force or
        # duplicating changes to the cached predictor in a fixed-point iteration.
        s = insert(
            s, "  double reference = 1.;", "  double reference = 1.;\n  double restshift = 0.;"
        )
        s = insert(
            s,
            "    const double correction = -balance/double(skin.cut.size());\n    info[8]=correction*double(skin.cut.size());",
            """    const double correction = 0.;
    const size_t active = """
            + ("grid.size-skin.solid.size()" if mode == "global" else "skin.cut.size()")
            + """;
    restshift = -balance/double(active);
    info[8]=restshift*double(active);""",
        )
        s = insert(
            s,
            "  void commit() noexcept {",
            """  void adjust(double* candidate) const noexcept {
"""
            + (
                """    // Restore the placeholder for a solid cell exactly.
    for (Index i=0; i<grid.size; ++i) candidate[i]+=restshift;
    for (int i:trial->solid) candidate[i]=equilibrium(0,1.,{});
"""
                if mode == "global"
                else """    for (const Cut& c:trial->cut) candidate[c.site]+=restshift;
"""
            )
            + """  }
  void commit() noexcept {""",
        )
        c = insert(
            c,
            "    current.swap(candidate);",
            "    if (surface) surface->adjust(candidate.data());\n    current.swap(candidate);",
        )
    elif mode == "local":
        s = insert(
            s,
            "  std::vector<double> reflections, previous;",
            "  std::vector<double> reflections, previous, local;",
        )
        s = insert(
            s,
            "    reflections.resize(skin.links.size());",
            """    reflections.resize(skin.links.size());
    local.assign(skin.cut.size(),0.);
    double local_sum=0.;""",
        )
        s = insert(
            s,
            "        balance += g-f;",
            """        balance += g-f;
        // Exclude the displacement flux of the moving wall. Exact for
        // uniform co-translation, reduces to f-g for stationary walls.
        const double correction = delta-(g-f);
        local[records[slot[id]].cut] += correction;
        local_sum += correction;""",
        )
        s = insert(
            s,
            "    const double correction = -balance/double(skin.cut.size());\n    info[8]=correction*double(skin.cut.size());",
            """    const double correction = -(balance+local_sum)/double(skin.cut.size());
    info[8]=correction*double(skin.cut.size())+local_sum;""",
        )
        s = insert(
            s,
            "      f[0] = population(id,0)+(cell?correction:0.);",
            "      f[0] = population(id,0)+(cell?correction+local[rec.cut]:0.);",
        )
    else:
        raise ValueError("unknown variant")
    p.write_text(s)
    f.write_text(c)
    pair = hashlib.sha256(p.read_bytes()).hexdigest(), hashlib.sha256(f.read_bytes()).hexdigest()
    if MASS_CONTROLS.get(pair) != mode:
        raise ValueError("reconstructed wall does not match the audited source")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--astra", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for mode in ("base", *MASS_CONTROLS.values()):
        variant(args.astra, args.out, mode)


if __name__ == "__main__":
    main()
