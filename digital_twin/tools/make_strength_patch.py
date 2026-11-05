"""Generate the strength patches against the pinned miluphcuda tarball: v2 adds Steinberg strain hardening, its Ymax cap and pressure term on the von Mises yield, and a per-material tension cutoff on the pressure; v3 also lets a material carry no tension at all."""
import argparse
import difflib
import io
import tarfile
from pathlib import Path

PARAMS = [("SgBeta", "sg_beta", "steinberg_beta"), ("SgN", "sg_n", "steinberg_n"), ("SgYmax", "sg_ymax", "steinberg_ymax"),
          ("SgEpOffset", "sg_ep_offset", "steinberg_ep_offset"), ("SgPressureCoeff", "sg_pressure_coeff", "steinberg_pressure_coeff"),
          ("TensionCutoff", "tension_cutoff", "tension_cutoff")]
NO_TENSION = ("NoTension", "no_tension", "no_tension")

LOOP_END = """    }   // particle loop
}
"""
CUTOFF = """        /* tension cutoff: the material carries no more tension than its measured spall strength (0 disables) */
        if (matTensionCutoff[matId] > 0.0 && p.p[i] < -matTensionCutoff[matId])
            p.p[i] = -matTensionCutoff[matId];
    }   // particle loop
}
"""
CUTOFF_V3 = """        /* tension cutoff: the material carries no more tension than its measured spall strength (0 disables) */
        if (matTensionCutoff[matId] > 0.0 && p.p[i] < -matTensionCutoff[matId])
            p.p[i] = -matTensionCutoff[matId];
        /* a material flagged no_tension carries no tension at all */
        if (matNoTension[matId] > 0.0 && p.p[i] < 0.0)
            p.p[i] = 0.0;
    }   // particle loop
}
"""

YIELD = """        y = matYieldStress[p_rhs.materialId[i]];
"""
STEINBERG = """        y = matYieldStress[p_rhs.materialId[i]];
        if (matSgBeta[p_rhs.materialId[i]] > 0.0) {
            /* Steinberg: Y = Y0 [1 + beta (ep + offset)]^n, capped at Ymax, times [1 + c P / delta^(1/3)] with delta = rho / rho_0 */
            int sg_mid = p_rhs.materialId[i];
            double sg_y = y * pow(1.0 + matSgBeta[sg_mid] * (p.ep[i] + matSgEpOffset[sg_mid]), matSgN[sg_mid]);
            if (matSgYmax[sg_mid] > 0.0 && sg_y > matSgYmax[sg_mid])
                sg_y = matSgYmax[sg_mid];
            double sg_f2 = 0.0;
            if (matSgPressureCoeff[sg_mid] != 0.0 && matRho0[sg_mid] > 0.0)
                sg_f2 = matSgPressureCoeff[sg_mid] * p.p[i] / cbrt(p.rho[i] / matRho0[sg_mid]);
            y = sg_y * (1.0 + sg_f2);
            if (y < 0.0)
                y = 0.0;
        }
"""


def insert_after(text, anchor, lines):
    """Insert lines after the single line containing an anchor, refusing zero or several matches."""
    hits = [k for k, line in enumerate(text) if anchor in line]
    if len(hits) != 1:
        raise SystemExit(f"[strength patch] anchor {anchor!r} matched {len(hits)} lines")
    k = hits[0]
    indent = text[k][: len(text[k]) - len(text[k].lstrip())]
    return text[: k + 1] + [indent + line + "\n" for line in lines] + text[k + 1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tarball", required=True, help="pinned miluphcuda source tarball")
    parser.add_argument("--out", required=True, help="patch file to write")
    parser.add_argument("--version", choices=["v2", "v3"], default="v2", help="v3 adds the no_tension material flag")
    args = parser.parse_args()
    params = PARAMS + [NO_TENSION] if args.version == "v3" else PARAMS
    cutoff = CUTOFF_V3 if args.version == "v3" else CUTOFF
    with tarfile.open(args.tarball) as tar:
        members = {Path(m.name).relative_to(Path(m.name).parts[0]).as_posix(): m for m in tar.getmembers() if m.isfile()}
        read = {name: tar.extractfile(members[name]).read().decode() for name in ("src/config_parameter.cu", "include/config_parameter.h", "src/plasticity.cu", "src/pressure.cu")}
    new = {}
    cu = read["src/config_parameter.cu"].splitlines(keepends=True)
    cu = insert_after(cu, "double *matYieldStress_d;", [f"double *mat{m}_d;" for m, _, _ in params])
    cu = insert_after(cu, "__constant__ double *matYieldStress;", [f"__constant__ double *mat{m};" for m, _, _ in params])
    cu = insert_after(cu, "double *yield_stress = (double*)calloc(", [f"double *{h} = (double*)calloc(numberOfElements, sizeof(double));" for _, h, _ in params])
    cu = insert_after(cu, 'config_setting_lookup_float(subset, "yield_stress", &yield_stress[ID]);', [f'config_setting_lookup_float(subset, "{key}", &{h}[ID]);' for _, h, key in params])
    cu = insert_after(cu, "cudaMalloc((void **)&matYieldStress_d,", [f"cudaVerify(cudaMalloc((void **)&mat{m}_d, numberOfElements*sizeof(double)));" for m, _, _ in params])
    cu = insert_after(cu, "cudaMemcpy(matYieldStress_d, yield_stress,", [f"cudaVerify(cudaMemcpy(mat{m}_d, {h}, numberOfElements*sizeof(double), cudaMemcpyHostToDevice));" for m, h, _ in params])
    cu = insert_after(cu, "cudaMemcpyToSymbol(matYieldStress, &matYieldStress_d,", [f"cudaVerify(cudaMemcpyToSymbol(mat{m}, &mat{m}_d, sizeof(void*)));" for m, _, _ in params])
    printed = 'fprintf(stdout, "    %12d    steinberg beta %g n %g ymax %g ep_offset %g pressure_coeff %g tension_cutoff %g\\n", i, sg_beta[i], sg_n[i], sg_ymax[i], sg_ep_offset[i], sg_pressure_coeff[i], tension_cutoff[i]);'
    if args.version == "v3":
        printed = printed.replace('tension_cutoff %g\\n", ', 'tension_cutoff %g no_tension %g\\n", ').replace("tension_cutoff[i]);", "tension_cutoff[i], no_tension[i]);")
    cu = insert_after(cu, "i, yield_stress[i], cohesion[i], cohesion_damaged[i]", [printed])
    cu = insert_after(cu, "free(yield_stress);", [f"free({h});" for _, h, _ in params])
    cu = insert_after(cu, "cudaFree(matYieldStress_d)", [f"cudaVerify(cudaFree(mat{m}_d));" for m, _, _ in params])
    new["src/config_parameter.cu"] = cu
    hh = read["include/config_parameter.h"].splitlines(keepends=True)
    hh = insert_after(hh, "extern double *matYieldStress_d;", [f"extern double *mat{m}_d;" for m, _, _ in params])
    hh = insert_after(hh, "extern __constant__ double *matYieldStress;", [f"extern __constant__ double *mat{m};" for m, _, _ in params])
    new["include/config_parameter.h"] = hh
    plast = read["src/plasticity.cu"]
    if plast.count(YIELD) != 1:
        raise SystemExit(f"[strength patch] von Mises yield line matched {plast.count(YIELD)} times")
    new["src/plasticity.cu"] = plast.replace(YIELD, STEINBERG).splitlines(keepends=True)
    pres = read["src/pressure.cu"]
    if pres.count(LOOP_END) != 1:
        raise SystemExit(f"[strength patch] pressure loop end matched {pres.count(LOOP_END)} times")
    new["src/pressure.cu"] = pres.replace(LOOP_END, cutoff).splitlines(keepends=True)
    out = io.StringIO()
    for name in ("include/config_parameter.h", "src/config_parameter.cu", "src/plasticity.cu", "src/pressure.cu"):
        out.writelines(difflib.unified_diff(read[name].splitlines(keepends=True), new[name], f"a/{name}", f"b/{name}"))
    Path(args.out).write_text(out.getvalue())
    print(f"[strength patch] wrote {args.out} ({len(out.getvalue().splitlines())} lines) from {args.tarball}", flush=True)


if __name__ == "__main__":
    main()
