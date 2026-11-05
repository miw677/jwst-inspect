"""Generate config/damage/miluphcuda/restart_extremes.patch against the pinned miluphcuda tarball: an HDF5 restart continues the running p, rho, e and cs extremes and numbers its dumps after the input dump."""
import argparse
import difflib
import io
import tarfile
from pathlib import Path

FLAG_ANCHOR = """extern double startTime;
"""
FLAG = """extern double startTime;

/* set when an HDF5 restart read every running extreme from its input dump, so init_values continues them */
int extremes_from_file = FALSE;
"""

READ_ANCHOR = """# endif
        H5Fclose(file_id);


        // START READING POINTMASSES INPUT FILE...
"""
READ = """# endif
#  if MORE_OUTPUT
        {
            const char *ext_names[8] = {"/p_min", "/p_max", "/rho_min", "/rho_max", "/e_min", "/e_max", "/cs_min", "/cs_max"};
            double *ext_dest[8] = {p_host.p_min, p_host.p_max, p_host.rho_min, p_host.rho_max, p_host.e_min, p_host.e_max, p_host.cs_min, p_host.cs_max};
            int ext_found = 0;
            for (int k = 0; k < 8; k++)
                ext_found += H5Lexists(file_id, ext_names[k], H5P_DEFAULT) > 0;
            if (ext_found == 8) {
                x = (double *) malloc(sizeof(double) * my_anop);
                for (int k = 0; k < 8; k++) {
                    hid_t ext_id = H5Dopen(file_id, ext_names[k], H5P_DEFAULT);
                    status = H5Dread(ext_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, x);
                    status = H5Dclose(ext_id);
                    for (i = 0; i < my_anop; i++)
                        ext_dest[k][i] = x[i];
                }
                free(x);
                extremes_from_file = TRUE;
                fprintf(stdout, "Restart: continuing the p, rho, e and cs extremes stored in the input file.\\n");
            } else {
                fprintf(stderr, "Warning: HDF5 input carries %d of 8 running extremes; they restart from the current state.\\n", ext_found);
            }
        }
#  endif
        H5Fclose(file_id);


        // START READING POINTMASSES INPUT FILE...
"""

INIT_HEAD = """#if MORE_OUTPUT
#if PALPHA_POROSITY
        p_host.p_max[i] = p_host.p[i];
"""
INIT_HEAD_NEW = """#if MORE_OUTPUT
        if (!extremes_from_file) {
#if PALPHA_POROSITY
        p_host.p_max[i] = p_host.p[i];
"""
INIT_TAIL = """        p_host.cs_max[i] = -DBL_MAX;
        p_host.cs_min[i] = DBL_MAX;
#endif
"""
INIT_TAIL_NEW = """        p_host.cs_max[i] = -DBL_MAX;
        p_host.cs_min[i] = DBL_MAX;
        }
#endif
"""

NAME = """    sprintf(outputFileEnding, "%04d", startNumber+timestep+1);
"""
NAME_NEW = """    /* the integration loop already starts at the input file number, so a restart continues the dump numbering instead of adding it twice */
    sprintf(outputFileEnding, "%04d", timestep >= 0 ? timestep+1 : startNumber+timestep+1);
"""


def replace_once(text, old, new):
    """Replace one exact block, refusing zero or several matches."""
    if text.count(old) != 1:
        raise SystemExit(f"[restart patch] block starting {old.splitlines()[0]!r} matched {text.count(old)} times")
    return text.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tarball", required=True, help="pinned miluphcuda source tarball")
    parser.add_argument("--out", required=True, help="patch file to write")
    args = parser.parse_args()
    name = "src/io.cu"
    with tarfile.open(args.tarball) as tar:
        member = next(m for m in tar.getmembers() if m.isfile() and Path(m.name).relative_to(Path(m.name).parts[0]).as_posix() == name)
        old = tar.extractfile(member).read().decode()
    new = old
    for a, b in ((FLAG_ANCHOR, FLAG), (READ_ANCHOR, READ), (INIT_HEAD, INIT_HEAD_NEW), (INIT_TAIL, INIT_TAIL_NEW), (NAME, NAME_NEW)):
        new = replace_once(new, a, b)
    out = io.StringIO()
    out.writelines(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True), f"a/{name}", f"b/{name}"))
    Path(args.out).write_text(out.getvalue())
    print(f"[restart patch] wrote {args.out} ({len(out.getvalue().splitlines())} lines) from {args.tarball}", flush=True)


if __name__ == "__main__":
    main()
