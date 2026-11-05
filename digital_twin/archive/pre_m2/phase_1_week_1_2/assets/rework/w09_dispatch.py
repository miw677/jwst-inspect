#!/usr/bin/env python3
"""W9: the measured backend dispatcher.

cuDF appeared in 70 of 126 code cells on tables of 2,912, 385 and 240 rows, which is a claim about size
that the measurement does not support. This workstream measures the break-even once, before any table is
built, on the operations the notebook actually performs, and then dispatches every table, every CSV parse
and the shared image-metric array paths on that measurement, logging the backend, the host-to-device and
device-to-host cost and the achieved speedup for every data path so section 13.2 can report where the GPU
wins on this workload and where it does not.
"""
import re

TITLE = "Measured dataframe and array backend dispatcher"


# =============================================================================================
# section 3: the import block and the host/device interoperability surface
# =============================================================================================
def _imports(nb):
    nb.sub("import cudf                                        # GPU dataframes (NVIDIA RAPIDS, replaces pandas)",
           "import cudf                                        # GPU dataframes above the measured break-even (NVIDIA RAPIDS)")
    nb.sub("import polars as pl                                # CPU dataframe the measured backend dispatcher selects below the cuDF break-even\nimport warp as wp                                  # NVIDIA Warp: per-face geometry kernels compiled to CUDA for the stage audit\nfrom nvidia import nvimgcodec                      # NVIDIA nvImageCodec: GPU image decode and encode for the texture lane (NVIDIA RAPIDS, replaces pandas)\nimport pandas as pd                                # CPU baseline for the measured crossover study only; cudf stays the working dataframe",
           "import polars as pl                                # host dataframe the measured dispatcher selects for parsing below the cuDF break-even\nfrom nvidia import nvimgcodec                      # NVIDIA nvImageCodec: GPU image decode and encode for the texture lane\nimport pandas as pd                                # host dataframe below the measured break-even, which is where this run's tables live\nimport pyarrow as pa                               # the shared host/device table interchange the dispatcher hands back\nfrom scipy import ndimage as sndi                  # host twin of cupyx.scipy.ndimage for the dispatched image metrics")
    nb.insert_after('print("3.1 Imports & Notebook Start: "',
                    [("markdown", '<a id="sec3-2"></a>\n### 3.2 Host And Device Tables Behind One Surface\n\n'
                                  'The dispatcher two sections below hands a call site whichever table backend the measurement says is\n'
                                  'cheaper, which only works if the call site cannot tell. pandas and cuDF already agree on the surface this\n'
                                  'notebook uses, with three exceptions: `to_pandas`, and `to_arrow` on a frame and on a column, all of which\n'
                                  'exist on cuDF alone. They are added to pandas here, before the first table is built, so that a data path can\n'
                                  'move between host and device on a measurement without a single call site changing. `to_pandas` on a host frame\n'
                                  'returns a copy rather than the frame itself, because that is what its cuDF twin returns and several call sites\n'
                                  'sort or reindex the result.'),
                     ("code", COMPAT_CELL)])


COMPAT_CELL = '''# The four cuDF-only methods this notebook calls, added to pandas so a data path can move between host and
# device on a measurement instead of on a rewrite. Arrow is the interchange for values, which is what cuDF itself
# returns, so a caller reading .to_arrow().to_pylist() gets the same Python objects either way; to_cupy is the
# one direction that genuinely transfers, and it is spelled the same on both sides so the array code below a
# dispatched table never learns which side the table came from.
if not hasattr(pd.DataFrame, "to_pandas"):
    pd.DataFrame.to_pandas = lambda self: self.copy()          # cuDF returns a host copy; a view would alias the caller's frame
    pd.Series.to_pandas = lambda self: self.copy()
    pd.DataFrame.to_arrow = lambda self: pa.Table.from_pandas(self, preserve_index=False)
    pd.Series.to_arrow = lambda self: pa.Array.from_pandas(self)
    pd.DataFrame.to_cupy = lambda self, dtype=None: cp.asarray(self.to_numpy(dtype=dtype) if dtype else self.to_numpy())
    pd.Series.to_cupy = lambda self, dtype=None: cp.asarray(self.to_numpy(dtype=dtype) if dtype else self.to_numpy())
_compat_probe = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
assert _compat_probe.to_arrow().to_pydict()["b"] == ["x", "y"] and _compat_probe["a"].to_arrow().to_pylist() == [1, 2], "the host frame compatibility surface does not match cuDF's"
assert _compat_probe.to_pandas() is not _compat_probe, "to_pandas on a host frame must copy, as its cuDF twin does"
assert isinstance(_compat_probe["a"].to_cupy(), cp.ndarray) and float(_compat_probe["a"].to_cupy().sum()) == 3.0, "to_cupy on a host column must land a device array"
print("3.2 Host And Device Tables Behind One Surface: pandas carries to_pandas, to_arrow on frames and columns, and to_cupy")
'''


# =============================================================================================
# section 5: the environment report predates the dispatcher
# =============================================================================================
def _env_report(nb):
    nb.sub("requirements_audit_df = cudf.DataFrame(_req_rows)",
           "requirements_audit_df = pd.DataFrame(_req_rows)          # the dispatcher is two sections away; both tables here are tens of rows, which is host by any measurement")
    nb.sub("env_report = cudf.DataFrame({", "env_report = pd.DataFrame({")


# =============================================================================================
# section 4: the dispatch knobs replace the crossover study's
# =============================================================================================
KNOBS = '''# Measured backend dispatch (section 4b). The ladder, the repeat count and the minimum speedup are the
# calibration's own parameters; every threshold the dispatcher then uses is measured rather than declared.
DISPATCH_LADDER = [int(x) for x in knob("DISPATCH_LADDER", moded("1000,10000,100000,1000000,4000000", "1000,10000,100000,1000000"),
                                        units="rows", source_note="the size ladder the calibration times each operation on; it must bracket both this run's real tables (hundreds to tens of thousands of rows) and the size where the GPU starts winning, or the break-even it reports is an extrapolation").split(",")]
DISPATCH_ARRAY_LADDER = [int(x) for x in knob("DISPATCH_ARRAY_LADDER", moded("10000,100000,1000000,10000000,100000000", "10000,100000,1000000,10000000"),
                                              units="elements", source_note="the array ladder, bracketing the small per-frame vectors and the 2 MPix image buffers the metric helpers score").split(",")]
DISPATCH_REPEATS = knob("DISPATCH_REPEATS", moded(5, 3), int, units="repeats per operation per size", source_note="the calibration reports the median of these, so a single scheduling stall on the shared workstation cannot set a threshold")
DISPATCH_MIN_SPEEDUP = knob("DISPATCH_MIN_SPEEDUP", 1.25, float, units="x end-to-end", source_note="a data path moves to the device only when the measurement says it wins by this margin; at 1.0 the choice would flip on run-to-run noise, and a GPU table that is barely faster still costs a synchronization the host table does not")
DISPATCH_AUDIT_MAX_ROWS = knob("DISPATCH_AUDIT_MAX_ROWS", 250000, int, units="rows", source_note="up to this size the dispatcher measures the device cost of each data path once rather than reading it off the calibration curve, so achieved speedup per path is measured; above it the curve is used and the row says so")
DISPATCH_AUDIT_MAX_BYTES = knob("DISPATCH_AUDIT_MAX_BYTES", 67108864, int, units="bytes", source_note="the same rule for CSV parsing: below this file size all three parsers are timed on the real file and the fastest result is the one returned")
DISPATCH_TABLE_ROWS = knob("DISPATCH_TABLE_ROWS", 20, int, units="rows displayed", source_note="how many data paths the section 13.2 table shows; the full log ships as reports/dispatch_log.csv")
'''

OLD_KNOBS = '''RAPIDS_CROSSOVER = knob("RAPIDS_CROSSOVER", "1", as_bool, source_note="measured CPU-versus-GPU crossover study so cuDF and CuPy use is justified per call site rather than assumed")
CROSSOVER_SIZES = [int(x) for x in knob("CROSSOVER_SIZES", moded("1000,10000,100000,1000000,4000000", "1000,10000,100000")).split(",")]
CROSSOVER_REPEATS = knob("CROSSOVER_REPEATS", moded(5, 3), int, units="repeats per op per size")
'''


def _knobs(nb):
    nb.sub(OLD_KNOBS, KNOBS)


# =============================================================================================
# section 4b: the calibration and the dispatcher itself
# =============================================================================================
DISPATCH_MD = '''<a id="sec4b"></a>
## 4b. Measured Backend Dispatch

A GPU dataframe is a claim about size. Before this revision the notebook made that claim in 70 of its 126 code
cells while its largest table held 2,912 rows, its telemetry table 385 and its sweep table 240, and the one
measurement it did make (the crossover study, at the very end) put the end-to-end break-even near a million rows
and then changed nothing. The review named it: the GPU was decorative on the table paths, and being decorative
there made the places where it genuinely wins harder to see.

So the choice is measured here, once, before the first table exists. The calibration below times the three
operations this notebook actually performs on tables, group-and-reduce, sort and self-merge, plus a CSV parse,
on pandas, on Polars and on cuDF, across a size ladder, with host-to-device and device-to-host transfer
separated from kernel time. It does the same for arrays on NumPy against CuPy. Everything downstream dispatches
on the break-even that comes out of it, and every data path logs which backend it got and what that cost, so
section 13.2 reports the achieved distribution rather than an intention.

Three things about how this is built. Below the break-even the honest answer is a host table, and Polars earns
its place there on parsing rather than as a wholesale pandas replacement, because a Polars frame handed to a call
site expecting pandas is a rewrite while a Polars parse handed back through Arrow is free. The array side is
dispatched per operation rather than per size, because the three array workloads this notebook runs (a single
elementwise pass, the percentile-and-log statistics of the image metrics, and the five windowed filters of an
SSIM map) break even orders of magnitude apart, and one threshold would get at least one of them wrong. And the
two largest paths are the honest test of whether any of this changes the answer: the 14,602-row ephemeris parse
and the 2 megapixel image buffers are exactly the sizes where the measurement, not the habit, has to decide.

Whatever it decides, the GPU work that is unambiguous stays where it is and is not on this page: the Warp
geometry kernels over more than a million faces in section 8.1.4, and the renderer, which is the entire reason
this pipeline runs on this machine.

The calibration runs before the telemetry sampler starts, so its own seconds are attributed to no phase; it is
the price of having the thresholds available to the first table the notebook builds.
'''

DISPATCH_CELL = r'''# The measured backend dispatcher. Nothing here is a rule of thumb: the ladder below is timed on this machine,
# in this kernel, on the operations this notebook performs, and the break-evens it produces are what dframe(),
# dread_csv() and dbackend() dispatch on for the rest of the run. Transfers are timed separately from kernels
# because for a table built from host lists and written back to a host file the transfer is the whole cost.
_dispatch_rng = np.random.RandomState(GLOBAL_SEED)
_DISPATCH_TMP = Path(tempfile.mkdtemp(prefix="dt_p1_dispatch_"))
_dispatch_t0 = time.perf_counter()

def _dispatch_median(fn, repeats, sync=False):
    """Median wall time of `repeats` calls, draining the device queue inside the timed region when asked."""
    times = []
    for _ in range(repeats):
        _t = time.perf_counter()
        fn()
        if sync:
            cp.cuda.runtime.deviceSynchronize()
        times.append(time.perf_counter() - _t)
    return float(np.median(times))

def _dispatch_columns(size):
    """A synthetic table shaped like the ones this notebook builds: one grouping key and two float columns."""
    return {"key": _dispatch_rng.randint(0, max(size // 100, 2), size), "a": _dispatch_rng.rand(size), "b": _dispatch_rng.rand(size)}

# cuDF, CuPy and Polars each pay a one-time cost on their first call in a process (allocator setup, kernel
# specialization, thread pool). Absorbing it here keeps it out of the first ladder rung, where it would otherwise
# be indistinguishable from that rung being slow.
_warm = _dispatch_columns(4096)
_warm_csv = _DISPATCH_TMP / "warmup.csv"
pd.DataFrame(_warm).to_csv(_warm_csv, index=False)
for _ in range(2):
    _wg = cudf.DataFrame(_warm)
    _wg.groupby("key").mean(); _wg.sort_values("a"); _wg.merge(_wg.groupby("key", as_index=False).size(), on="key").to_pandas()
    cudf.read_csv(str(_warm_csv)).to_pandas()
    pl.read_csv(_warm_csv).group_by("key").mean()
    cndi.uniform_filter(cp.asarray(_warm["a"].astype(np.float32).reshape(64, 64)), 7)
    cp.percentile(cp.asarray(_warm["b"]), 50)
cp.cuda.runtime.deviceSynchronize()
del _wg, _warm

dispatch_calibration_rows = []
for _size in DISPATCH_LADDER:
    _cols = _dispatch_columns(_size)
    _pdf, _pldf = pd.DataFrame(_cols), pl.DataFrame(_cols)
    _gdf = cudf.DataFrame(_cols)
    cp.cuda.runtime.deviceSynchronize()
    _csv = _DISPATCH_TMP / f"calibration_{_size}.csv"
    _pdf.to_csv(_csv, index=False)
    _ops = {
        "group_reduce": (lambda: _pdf.groupby("key").mean(), lambda: _pldf.group_by("key").mean(), lambda: _gdf.groupby("key").mean()),
        "sort": (lambda: _pdf.sort_values("a"), lambda: _pldf.sort("a"), lambda: _gdf.sort_values("a")),
        "merge_self": (lambda: _pdf.merge(_pdf.groupby("key", as_index=False).size(), on="key"),
                       lambda: _pldf.join(_pldf.group_by("key").len(), on="key"),
                       lambda: _gdf.merge(_gdf.groupby("key", as_index=False).size(), on="key")),
        "parse_csv": (lambda: pd.read_csv(_csv), lambda: pl.read_csv(_csv), lambda: cudf.read_csv(str(_csv))),
    }
    for _op, (_host_pd, _host_pl, _dev) in _ops.items():
        _pandas_s = _dispatch_median(_host_pd, DISPATCH_REPEATS)
        _polars_s = _dispatch_median(_host_pl, DISPATCH_REPEATS)
        # A parse reads a host file straight onto the device, so it pays no upload; a table operation pays one.
        _h2d_s = 0.0 if _op == "parse_csv" else _dispatch_median(lambda: cudf.DataFrame(_cols), DISPATCH_REPEATS, sync=True)
        _kernel_s = _dispatch_median(_dev, DISPATCH_REPEATS, sync=True)
        _result = _dev()
        cp.cuda.runtime.deviceSynchronize()
        _d2h_s = _dispatch_median(_result.to_pandas, DISPATCH_REPEATS, sync=True)
        _host_s = min(_pandas_s, _polars_s)
        _total_s = _h2d_s + _kernel_s + _d2h_s
        dispatch_calibration_rows.append({
            "op": _op, "rows": _size, "pandas_s": round(_pandas_s, 6), "polars_s": round(_polars_s, 6),
            "host_backend": "pandas" if _pandas_s <= _polars_s else "polars", "host_s": round(_host_s, 6),
            "h2d_s": round(_h2d_s, 6), "cudf_kernel_s": round(_kernel_s, 6), "d2h_s": round(_d2h_s, 6),
            "device_total_s": round(_total_s, 6),
            "speedup_kernel": round(_host_s / _kernel_s, 3) if _kernel_s > 0 else float("inf"),
            "speedup_end_to_end": round(_host_s / _total_s, 3) if _total_s > 0 else float("inf")})
        del _result
    del _gdf, _pdf, _pldf, _cols
shutil.rmtree(_DISPATCH_TMP, ignore_errors=True)

# The array ladder. One generic pass would understate the image work badly, so the three shapes measured here are
# the three this notebook actually runs: a single elementwise pass with a reduction, the percentile-and-log
# statistics every image metric computes, and the five windowed filters an SSIM map costs. They break even at
# very different sizes, which is the whole reason dbackend() dispatches on the operation and not just the size.
def _dispatch_stats(xp, a):
    """The image metric statistics, in the shape section 8.3.3 computes them."""
    lit = xp.clip(a, 1.0 / 255.0, None)
    return float(xp.log2(xp.percentile(lit, 5))), float(xp.log2(xp.percentile(lit, 50))), float(xp.log2(xp.percentile(lit, 95))), float(a.std())

def _dispatch_ssim(ndi, a):
    """The five windowed filters one SSIM map costs, in the shape section 8.3.3 computes them."""
    mu = ndi.uniform_filter(a, 7)
    return ndi.uniform_filter(a * a, 7) - mu**2 + ndi.uniform_filter(a, 7) + ndi.uniform_filter(a * a, 7) - ndi.uniform_filter(a, 7)

dispatch_array_rows = []
for _n in DISPATCH_ARRAY_LADDER:
    _side = int(np.sqrt(_n))
    _x = _dispatch_rng.rand(_n).astype(np.float32)
    _sq = np.ascontiguousarray(_x[:_side * _side].reshape(_side, _side))
    _xg, _sqg = cp.asarray(_x), cp.asarray(_sq)
    cp.cuda.runtime.deviceSynchronize()
    _array_ops = {
        "elementwise_reduce": (_x, lambda: float(np.sqrt(_x * _x + 1.0).mean()), lambda: float(cp.sqrt(_xg * _xg + 1.0).mean())),
        "percentile_stats": (_x, lambda: _dispatch_stats(np, _x), lambda: _dispatch_stats(cp, _xg)),
        "windowed_filter": (_sq, lambda: _dispatch_ssim(sndi, _sq), lambda: _dispatch_ssim(cndi, _sqg)),
    }
    for _op, (_buffer, _host_call, _device_call) in _array_ops.items():
        _host_s = _dispatch_median(_host_call, DISPATCH_REPEATS)
        _h2d_s = _dispatch_median(lambda: cp.asarray(_buffer), DISPATCH_REPEATS, sync=True)
        _kernel_s = _dispatch_median(_device_call, DISPATCH_REPEATS, sync=True)
        _total_s = _h2d_s + _kernel_s
        dispatch_array_rows.append({"op": _op, "elements": int(_buffer.size), "bytes": int(_buffer.nbytes),
                                    "numpy_s": round(_host_s, 6), "h2d_s": round(_h2d_s, 6), "cupy_kernel_s": round(_kernel_s, 6),
                                    "device_total_s": round(_total_s, 6),
                                    "speedup_kernel": round(_host_s / _kernel_s, 3) if _kernel_s > 0 else float("inf"),
                                    "speedup_end_to_end": round(_host_s / _total_s, 3) if _total_s > 0 else float("inf")})
    del _x, _sq, _xg, _sqg
cp.get_default_memory_pool().free_all_blocks()

def _dispatch_breakeven(rows, size_key):
    """The smallest ladder size at which the device wins end to end by the required margin, or None."""
    winning = [r[size_key] for r in rows if r["speedup_end_to_end"] >= DISPATCH_MIN_SPEEDUP]
    return min(winning) if winning else None

DISPATCH_OP_BREAKEVEN = {op: _dispatch_breakeven([r for r in dispatch_calibration_rows if r["op"] == op], "rows")
                         for op in dict.fromkeys(r["op"] for r in dispatch_calibration_rows)}
_dispatch_beyond = DISPATCH_LADDER[-1] * 10
_dispatch_beyond_elems = DISPATCH_ARRAY_LADDER[-1] * 10
# An operation that never wins inside the ladder counts as a break-even past the ladder rather than being dropped:
# taking the median of the winners alone would let one lucky operation speak for the two that lost.
_table_breakevens = [v if v is not None else _dispatch_beyond for k, v in DISPATCH_OP_BREAKEVEN.items() if k != "parse_csv"]
DISPATCH_TABLE_BREAKEVEN_ROWS = int(np.median(_table_breakevens))
DISPATCH_TABLE_OPS_WINNING = sum(1 for k, v in DISPATCH_OP_BREAKEVEN.items() if k != "parse_csv" and v is not None)
DISPATCH_PARSE_BREAKEVEN_ROWS = DISPATCH_OP_BREAKEVEN["parse_csv"] or _dispatch_beyond
DISPATCH_ARRAY_BREAKEVEN = {op: (_dispatch_breakeven([r for r in dispatch_array_rows if r["op"] == op], "elements") or _dispatch_beyond_elems)
                            for op in dict.fromkeys(r["op"] for r in dispatch_array_rows)}
DISPATCH_ARRAY_BREAKEVEN_ELEMS = int(np.median(list(DISPATCH_ARRAY_BREAKEVEN.values())))
DISPATCH_CALIBRATION_S = round(time.perf_counter() - _dispatch_t0, 2)
assert DISPATCH_TABLE_BREAKEVEN_ROWS > 0 and DISPATCH_ARRAY_BREAKEVEN_ELEMS > 0, "the calibration produced no usable break-even"

class _HostArrayModule:
    """NumPy presented with CuPy's transfer verbs, so one dispatched code path serves both devices."""
    asnumpy = staticmethod(np.asarray)
    ndimage = sndi

    @staticmethod
    def asarray(a, *args, **kwargs):
        """np.asarray refuses a device array, so bring one home rather than making every call site check."""
        return np.asarray(cp.asnumpy(a) if isinstance(a, cp.ndarray) else a, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(np, name)

HOST_XP = _HostArrayModule()
DISPATCH_LOG = []
_dispatch_measured_paths = set()

def _dispatch_rows(data):
    """Row count of whatever a call site is about to turn into a table."""
    if data is None:
        return 0
    if isinstance(data, dict):
        return max((len(v) for v in data.values()), default=0)
    try:
        return len(data)
    except TypeError:
        return 0

def _dispatch_to_host(data):
    """Device arrays inside a column dict come home before a host frame is built from them."""
    if isinstance(data, cp.ndarray):
        return cp.asnumpy(data)
    if isinstance(data, dict):
        return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v) for k, v in data.items()}
    return data

def _dispatch_note(**row):
    row.setdefault("phase", getattr(globals().get("TEL", None), "phase", "4b dispatch calibration"))
    DISPATCH_LOG.append(row)
    return row

def dframe(path, data=None):
    """Build one data path's table on the backend the calibration says is cheaper for its size, and log the choice.

    The first time a path is seen the device cost is measured rather than modelled: the same columns are built on
    the host and on the device and read back, so the achieved speedup this run reports for that path is a number
    from this run. Later builds of the same path reuse the decision. Above DISPATCH_AUDIT_MAX_ROWS the calibration
    curve decides and the log row says the cost was read off the curve rather than measured here."""
    rows = _dispatch_rows(data)
    device = rows >= DISPATCH_TABLE_BREAKEVEN_ROWS
    first = path not in _dispatch_measured_paths
    measure = first and rows <= DISPATCH_AUDIT_MAX_ROWS
    _dispatch_measured_paths.add(path)
    host_s = h2d_s = d2h_s = float("nan")
    host_frame = device_frame = None
    device_supported = True
    if measure:
        _host_data = _dispatch_to_host(data)
        _t = time.perf_counter()
        host_frame = pd.DataFrame(_host_data) if data is not None else pd.DataFrame()
        host_s = time.perf_counter() - _t
        try:
            _t = time.perf_counter()
            device_frame = cudf.DataFrame(data) if data is not None else cudf.DataFrame()
            cp.cuda.runtime.deviceSynchronize()
            h2d_s = time.perf_counter() - _t
            _t = time.perf_counter()
            device_frame.to_pandas()
            cp.cuda.runtime.deviceSynchronize()
            d2h_s = time.perf_counter() - _t
        except Exception as exc:                                   # a column cuDF cannot hold is a host table by evidence
            device_supported, device_frame = False, None
            _dispatch_note(path=path, kind="table", rows=rows, backend="pandas", reason=f"cuDF rejected these columns: {type(exc).__name__}",
                           host_s=round(host_s, 6), h2d_s=None, d2h_s=None, speedup=None, measured=True, device_supported=False)
            return host_frame
    if device and device_supported:
        frame_out, backend = (device_frame if device_frame is not None else cudf.DataFrame(data)), "cudf"
    else:
        frame_out = host_frame if host_frame is not None else pd.DataFrame(_dispatch_to_host(data) if data is not None else None)
        backend = "pandas"
    if first:
        _dispatch_note(path=path, kind="table", rows=rows, backend=backend,
                       reason=f"{rows} row(s) against the measured {DISPATCH_TABLE_BREAKEVEN_ROWS}-row break-even"
                              + ("" if measure else f", costed off the calibration curve because {rows} rows is past the {DISPATCH_AUDIT_MAX_ROWS}-row audit ceiling"),
                       host_s=round(host_s, 6) if measure else None, h2d_s=round(h2d_s, 6) if measure else None,
                       d2h_s=round(d2h_s, 6) if measure else None,
                       speedup=round(host_s / (h2d_s + d2h_s), 3) if measure and h2d_s + d2h_s > 0 else None,
                       measured=measure, device_supported=True)
    return frame_out

def dconcat(path, frames, **kwargs):
    """Concatenate frames on whichever backend they are already on, so a concat never forces a transfer."""
    frames = list(frames)
    host = all(isinstance(f, pd.DataFrame) for f in frames)
    _dispatch_note(path=path, kind="concat", rows=sum(len(f) for f in frames), backend="pandas" if host else "cudf",
                   reason="every part is already host-resident" if host else "at least one part is device-resident",
                   host_s=None, h2d_s=None, d2h_s=None, speedup=None, measured=False, device_supported=True)
    return pd.concat(frames, **kwargs) if host else cudf.concat(frames, **kwargs)

def dread_csv(path, filepath, **kwargs):
    """Parse one CSV on the fastest of pandas, Polars and cuDF, measured on the real file rather than assumed.

    Polars earns its place on this path and only on this path: its frame is handed back through Arrow as a pandas
    frame, so a caller expecting the notebook's table surface never learns which parser produced it."""
    filepath = str(filepath)
    size_b = os.path.getsize(filepath)
    measure = path not in _dispatch_measured_paths and size_b <= DISPATCH_AUDIT_MAX_BYTES
    _dispatch_measured_paths.add(path)
    polars_kwargs, polars_ok = {}, True
    for key, value in kwargs.items():
        if key == "usecols":
            polars_kwargs["columns"] = list(value)
        elif key == "nrows":
            polars_kwargs["n_rows"] = value
        else:
            polars_ok = False
    if polars_kwargs.get("n_rows", 1) is None:
        polars_kwargs.pop("n_rows")
    if not measure:
        frame_out = cudf.read_csv(filepath, **kwargs)
        _dispatch_note(path=path, kind="parse", rows=len(frame_out), bytes=size_b, backend="cudf",
                       reason=f"{size_b} bytes is past the {DISPATCH_AUDIT_MAX_BYTES}-byte audit ceiling, so the calibration curve decides",
                       host_s=None, h2d_s=None, d2h_s=None, speedup=None, measured=False, device_supported=True)
        return frame_out
    timings = {}
    _t = time.perf_counter(); pandas_frame = pd.read_csv(filepath, **kwargs); timings["pandas"] = time.perf_counter() - _t
    if polars_ok:
        _t = time.perf_counter(); polars_frame = pl.read_csv(filepath, **polars_kwargs).to_pandas(); timings["polars"] = time.perf_counter() - _t
    _t = time.perf_counter(); device_frame = cudf.read_csv(filepath, **kwargs); cp.cuda.runtime.deviceSynchronize(); timings["cudf"] = time.perf_counter() - _t
    rows = len(pandas_frame)
    host_best = min(timings["pandas"], timings.get("polars", float("inf")))
    winner = min(timings, key=timings.get)
    if winner == "cudf" and timings["cudf"] * DISPATCH_MIN_SPEEDUP > host_best:
        winner = "pandas" if timings["pandas"] <= timings.get("polars", float("inf")) else "polars"
    frame_out = {"pandas": pandas_frame, "cudf": device_frame}.get(winner) if winner != "polars" else polars_frame
    _dispatch_note(path=path, kind="parse", rows=rows, bytes=size_b, backend=winner,
                   reason=f"all {len(timings)} parsers timed on the real file; cuDF needs {DISPATCH_MIN_SPEEDUP}x over the best host parser to win",
                   host_s=round(timings["pandas"], 6), polars_s=round(timings["polars"], 6) if "polars" in timings else None,
                   h2d_s=round(timings["cudf"], 6), d2h_s=None,
                   speedup=round(host_best / timings["cudf"], 3) if timings["cudf"] > 0 else None,
                   measured=True, device_supported=True)
    return frame_out

def dbackend(path, elements, op="percentile_stats", resident=False):
    """Return the array module and the ndimage module for one array path, dispatched on the break-even of the
    operation that path performs, because a percentile sort and a single elementwise pass break even decades apart.

    A buffer that is already on the device stays there whatever the size says, because moving it home to satisfy
    a threshold would cost the transfer the threshold exists to avoid."""
    breakeven = DISPATCH_ARRAY_BREAKEVEN[op]
    device = bool(resident) or elements >= breakeven
    if path not in _dispatch_measured_paths:
        _dispatch_measured_paths.add(path)
        _dispatch_note(path=path, kind="array", op=op, rows=int(elements), backend="cupy" if device else "numpy",
                       reason=("already device-resident, so no transfer is owed" if resident and elements < breakeven else
                               f"{int(elements)} element(s) against the measured {breakeven}-element break-even for {op}"),
                       host_s=None, h2d_s=None, d2h_s=None, speedup=None, measured=False, device_supported=True)
    return (cp, cndi) if device else (HOST_XP, sndi)

def dispatch_accounting():
    """Aggregate the dispatch log as it stands, so the acceptance rows and section 13.2 read one accounting.

    Only paths the dispatcher measured carry a real host-versus-device pair, so the counterfactual (what sending
    every table to the device anyway would have cost) is summed over those and the rest are counted, not costed."""
    tables = [r for r in DISPATCH_LOG if r["kind"] == "table"]
    measured = [r for r in tables if r.get("measured") and r.get("h2d_s") is not None]
    parses = [r for r in DISPATCH_LOG if r["kind"] == "parse"]
    arrays = [r for r in DISPATCH_LOG if r["kind"] == "array"]
    host_s = sum(r["host_s"] for r in measured)
    device_s = sum(r["h2d_s"] + r["d2h_s"] for r in measured)
    largest = max(tables, key=lambda r: r["rows"]) if tables else {"path": "none", "rows": 0}
    return {
        "table_breakeven_rows": DISPATCH_TABLE_BREAKEVEN_ROWS, "parse_breakeven_rows": DISPATCH_PARSE_BREAKEVEN_ROWS,
        "array_breakeven_elements": dict(DISPATCH_ARRAY_BREAKEVEN), "min_speedup": DISPATCH_MIN_SPEEDUP,
        "calibration_s": DISPATCH_CALIBRATION_S, "op_breakeven": dict(DISPATCH_OP_BREAKEVEN),
        "tables": tables, "measured_tables": measured, "parses": parses, "arrays": arrays,
        "device_arrays": [r for r in arrays if r["backend"] == "cupy"],
        "backends": collections.Counter(r["backend"] for r in DISPATCH_LOG),
        "largest_table": largest, "table_rows_total": sum(r["rows"] for r in tables),
        "host_build_s": host_s, "device_transfer_s": device_s, "avoided_s": device_s - host_s,
        "cudf_rejected": [r["path"] for r in tables if not r.get("device_supported", True)],
        "state": "dispatch_measured" if measured and dispatch_calibration_rows else "dispatch_unmeasured",
    }

print("4b Measured Backend Dispatch: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['DISPATCH_TABLE_BREAKEVEN_ROWS', 'DISPATCH_PARSE_BREAKEVEN_ROWS', 'DISPATCH_ARRAY_BREAKEVEN', 'DISPATCH_CALIBRATION_S']) + " (and 5 more binding(s))")
print(f"calibrated in {DISPATCH_CALIBRATION_S}s over {DISPATCH_LADDER} rows and {DISPATCH_ARRAY_LADDER} elements: end-to-end cuDF break-even per table operation {DISPATCH_OP_BREAKEVEN} ({DISPATCH_TABLE_OPS_WINNING} of 3 win anywhere inside the ladder), so a table goes to the device at {DISPATCH_TABLE_BREAKEVEN_ROWS} rows; CuPy break-even per array operation {DISPATCH_ARRAY_BREAKEVEN}, which spans {max(DISPATCH_ARRAY_BREAKEVEN.values()) / max(min(DISPATCH_ARRAY_BREAKEVEN.values()), 1):.0f}x, so the array dispatch reads the operation and not only the size")
'''


def _dispatcher(nb):
    nb.insert_before("# Profile preflight:", [("markdown", DISPATCH_MD), ("code", DISPATCH_CELL)])


# =============================================================================================
# every table construction becomes a dispatched data path
# =============================================================================================
ASSIGN = re.compile(r"^(?P<indent>\s*)(?P<name>[A-Za-z_]\w*)\s*=\s*cudf\.DataFrame\(", re.M)
DISPLAY = re.compile(r"display\(cudf\.DataFrame\((?P<name>[A-Za-z_]\w*)\)\)")

MANUAL = {
    "return cudf.DataFrame(self.rows)": 'return dframe("telemetry samples", self.rows)',
    "frames.append(cudf.DataFrame(dict(zip(cols, arr.T))))": 'frames.append(dframe(f"optical constants {material}", dict(zip(cols, arr.T))))',
    "display(cudf.DataFrame([drill_record]))": 'display(dframe("resume drill record", [drill_record]))',
}


def _call_sites(nb):
    """Route every table construction, parse and concat through the dispatcher, naming each data path."""
    start = nb.find("# The measured backend dispatcher.")
    converted = 0
    for index, cell in enumerate(nb.nb.cells):
        if cell.cell_type != "code" or index <= start:
            continue
        lines = cell.source.split("\n")
        for i, line in enumerate(lines):
            if "cudf." not in line:
                continue
            for old, new in MANUAL.items():
                if old in line:
                    line = line.replace(old, new)
            match = ASSIGN.match(line)
            if match:
                name = match.group("name").removesuffix("_df").replace("_", " ")
                line = line.replace("cudf.DataFrame(", f'dframe("{name}", ')
            line = DISPLAY.sub(lambda m: f'display(dframe("{m.group("name").removesuffix("_rows").replace("_", " ")}", {m.group("name")}))', line)
            line = re.sub(r"cudf\.read_csv\(str\((?P<arg>[^)]+)\)", lambda m: f'dread_csv("{m.group("arg").strip().lower()}", {m.group("arg")}', line)
            lines[i] = line
        source = "\n".join(lines)
        source = source.replace("nk_df = cudf.concat(nk_frames, ignore_index=True)", 'nk_df = dconcat("optical constants", nk_frames, ignore_index=True)')
        if source != cell.source:
            converted += source.count("dframe(") + source.count("dread_csv(") + source.count("dconcat(")
            cell.source = source
    nb.edits += 1
    remaining = [(i, line.strip()) for i, c in enumerate(nb.nb.cells) if c.cell_type == "code" and i > start
                 for line in c.source.split("\n") if re.search(r"cudf\.(DataFrame|read_csv|concat)\(", line)]
    assert not remaining, f"{len(remaining)} table call site(s) still bypass the dispatcher: {remaining[:4]}"
    print(f"  w09 routed {converted} table call site(s) through the dispatcher")


# =============================================================================================
# section 8.3.3: the shared image metric helpers dispatch their arrays
# =============================================================================================
def _image_helpers(nb):
    index = nb.find("def calibrated_frame_metrics(png_path, hdr_path=None")
    source = nb.nb.cells[index].source
    head = source[:source.index("def calibrated_frame_metrics")]
    tail = source[source.index("def capture_masks"):]
    body = source[source.index("def calibrated_frame_metrics"):source.index("def capture_masks")]
    body = body.replace("cndi.", "ndi.").replace("cp.", "xp.")
    body = body.replace('''    one photographic stop, which is the scale a lighting or BRDF change actually acts on."""
    display = xp.asarray(plt.imread(str(png_path)))''',
                        '''    one photographic stop, which is the scale a lighting or BRDF change actually acts on.

    The arrays are dispatched on the section 4b measurement for the operation this function actually performs,
    which is the percentile-and-log statistics rather than a single pass, and a thumbnail and a full frame can
    therefore land on different devices through identical code."""
    frame_host = plt.imread(str(png_path))
    xp, ndi = dbackend("calibrated frame metrics", frame_host.size, op="percentile_stats")
    display = xp.asarray(frame_host)''')
    body = body.replace('''    The 0.01 and 0.03 stability constants are the definitions from Wang et al. 2004, not experiment knobs."""
    c1, c2 = (0.01) ** 2, (0.03) ** 2''',
                        '''    The 0.01 and 0.03 stability constants are the definitions from Wang et al. 2004, not experiment knobs.
    Five windowed filters over a frame is the heaviest array operation the calibration measures, so it is
    dispatched on its own break-even rather than on the single-pass one; an input already resident on the device
    is never brought home to satisfy a threshold, and inputs are moved to whichever side the dispatch picked."""
    xp, ndi = dbackend("ssim map", a.size, op="windowed_filter", resident=isinstance(a, cp.ndarray) or isinstance(b, cp.ndarray))
    a, b = xp.asarray(a), xp.asarray(b)
    c1, c2 = (0.01) ** 2, (0.03) ** 2''')
    body = body.replace('''    """Compute content metrics for a rendered frame on the GPU and check them against the floors."""
    arr = xp.asarray(plt.imread(str(png_path)))''',
                        '''    """Compute content metrics for a rendered frame and check them against the floors, on the dispatched backend."""
    frame_host = plt.imread(str(png_path))
    xp, ndi = dbackend("image content metrics", frame_host.size, op="percentile_stats")
    arr = xp.asarray(frame_host)''')
    body = body.replace('''    eff.update(GATE_VIEW_THRESHOLDS.get(view, {}))
    arr = xp.asarray(plt.imread(str(png_path)))''',
                        '''    eff.update(GATE_VIEW_THRESHOLDS.get(view, {}))
    frame_host = plt.imread(str(png_path))
    xp, ndi = dbackend("image quality gates", frame_host.size, op="percentile_stats")
    arr = xp.asarray(frame_host)''')
    assert body.count("xp, ndi = dbackend(") == 4, f"expected four dispatched image paths, wired {body.count('xp, ndi = dbackend(')}"
    assert "cp." not in body.replace("cp.ndarray", ""), "an undispatched CuPy call survives in the image helpers"
    nb.nb.cells[index].source = head + body + tail
    nb.edits += 1
    nb.sub('print("8.3.3 Image Metrics & Capture Mask Helpers: defined encode_display_host, calibrated_frame_metrics, image_content_metrics, image_quality_gates, capture_masks, write_linear_exr, pid_matches_token, pid_slurm_step")',
           'print("8.3.3 Image Metrics & Capture Mask Helpers: defined encode_display_host, calibrated_frame_metrics, image_content_metrics, image_quality_gates, capture_masks, write_linear_exr, pid_matches_token, pid_slurm_step, all four image paths dispatched on the section 4b break-even")')


# =============================================================================================
# section 13.2: the report becomes the dispatcher's own accounting
# =============================================================================================
REPORT_MD = '''<a id="sec13-2"></a>
## 13.2 Backend Dispatch: Calibration And Achieved Choices

What the calibration in section 4b measured, and what the run then did with it. The second half is the part that
was missing before: a crossover study that changes no call site is a footnote, so this section reports the
achieved distribution of backends over every data path the run built, the transfer time each one paid, and the
counterfactual it avoided, which is what sending all of them to the device would have cost on measured numbers.
'''

REPORT_CELL = r'''%%step_checkpoint dispatch_report only
# The dispatcher's own accounting. Every number here was measured: the calibration curves in section 4b, and the
# per-path host and device costs the dispatcher timed the first time it saw each data path.
TEL.set_phase("13.2 backend dispatch")
dispatch_calibration_df = dframe("dispatch calibration", dispatch_calibration_rows)
dispatch_array_df = dframe("dispatch array calibration", dispatch_array_rows)
dispatch_log_df = dframe("dispatch log", DISPATCH_LOG)
for _name, _frame in (("dispatch_calibration.csv", dispatch_calibration_df), ("dispatch_array_calibration.csv", dispatch_array_df), ("dispatch_log.csv", dispatch_log_df)):
    atomic_write_text(DIR_REPORTS / _name, _frame.to_pandas().to_csv(index=False), producer="13.2 backend dispatch")

# What the run actually chose, and what the choice was worth, from the same accounting the acceptance rows read.
dispatch = dispatch_accounting()
dispatch_state = dispatch["state"]
dispatch_backend_counts = dispatch["backends"]
dispatch_largest = dispatch["largest_table"]
dispatch_summary = {k: v for k, v in dispatch.items() if k not in ("tables", "measured_tables", "parses", "arrays", "device_arrays")}
dispatch_summary.update({
    "backends": dict(dispatch["backends"]),
    "paths": {"tables": len(dispatch["tables"]), "measured_tables": len(dispatch["measured_tables"]),
              "parses": len(dispatch["parses"]), "arrays": len(dispatch["arrays"])},
    "host_build_s": round(dispatch["host_build_s"], 4), "device_transfer_s": round(dispatch["device_transfer_s"], 4),
    "counterfactual_all_device_s": round(dispatch["avoided_s"], 4),
})
dispatch_summary_path = DIR_REPORTS / "backend_dispatch.json"
atomic_write_text(dispatch_summary_path, json.dumps(dispatch_summary, indent=2), producer="13.2 backend dispatch")

fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, 4.6))
for _op in dict.fromkeys(r["op"] for r in dispatch_calibration_rows):
    _series = [r for r in dispatch_calibration_rows if r["op"] == _op]
    axes[0].plot([r["rows"] for r in _series], [r["speedup_end_to_end"] for r in _series], marker="o", label=_op)
axes[0].axhline(DISPATCH_MIN_SPEEDUP, color="#d62728", ls="--", lw=1, label=f"{DISPATCH_MIN_SPEEDUP}x dispatch bar")
axes[0].axhline(1.0, color="#888888", ls=":", lw=1)
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel("rows"); axes[0].set_ylabel("host best / cuDF end to end")
axes[0].set_title("Table operations: measured end-to-end speedup"); axes[0].legend(fontsize=FONT_SMALL)
for _op, _colour in zip(DISPATCH_ARRAY_BREAKEVEN, ("#76b900", "#1f77b4", "#9467bd")):
    _series = [r for r in dispatch_array_rows if r["op"] == _op]
    axes[1].plot([r["elements"] for r in _series], [r["speedup_end_to_end"] for r in _series], marker="o", color=_colour, label=f"{_op} end to end")
    axes[1].plot([r["elements"] for r in _series], [r["speedup_kernel"] for r in _series], marker="s", color=_colour, ls="--", lw=1, alpha=0.5, label=f"{_op} kernel only")
axes[1].axhline(DISPATCH_MIN_SPEEDUP, color="#d62728", ls="--", lw=1)
axes[1].axvline(RENDER_W * RENDER_H * 4, color="#333333", ls="-.", lw=1, label=f"one {RENDER_W}x{RENDER_H} RGBA frame")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("elements"); axes[1].set_ylabel("NumPy / CuPy")
axes[1].set_title("Arrays: the three operations this run performs"); axes[1].legend(fontsize=FONT_SMALL, ncol=2)
_sizes = [max(r["rows"], 1) for r in dispatch["tables"]]
axes[2].hist(_sizes, bins=np.logspace(0, max(np.log10(max(_sizes)), 1), 24), color="#1f77b4", label=f"{len(dispatch['tables'])} table path(s)")
axes[2].axvline(DISPATCH_TABLE_BREAKEVEN_ROWS, color="#d62728", ls="--", lw=1.5, label=f"break-even {DISPATCH_TABLE_BREAKEVEN_ROWS} rows")
axes[2].set_xscale("log"); axes[2].set_xlabel("rows in this run's tables"); axes[2].set_ylabel("data paths")
axes[2].set_title("Where this run's tables actually sit"); axes[2].legend(fontsize=FONT_SMALL)
fig.tight_layout()
save_fig(fig, "backend_dispatch.png", data=dispatch_summary)
record_artifact(dispatch_summary_path, note="measured backend dispatch: calibration, achieved choices, and the avoided counterfactual")
step_done("dispatch_report", table_paths=len(dispatch["tables"]), device_paths=dispatch_backend_counts.get("cudf", 0) + dispatch_backend_counts.get("cupy", 0))
print(f"backend dispatch: the calibration put the end-to-end cuDF break-even at {DISPATCH_TABLE_BREAKEVEN_ROWS} rows (per operation {DISPATCH_OP_BREAKEVEN}), the CuPy break-even at {DISPATCH_ARRAY_BREAKEVEN} elements by operation, and the CSV parse break-even at {DISPATCH_PARSE_BREAKEVEN_ROWS} rows")
print(f"this run built {len(dispatch['tables'])} table path(s) totalling {dispatch['table_rows_total']} rows, the largest being {dispatch_largest['path']} at {dispatch_largest['rows']}, so {dispatch_backend_counts.get('pandas', 0)} went to pandas and {dispatch_backend_counts.get('cudf', 0)} to cuDF; {len(dispatch['parses'])} parse(s) chose {', '.join(sorted({r['backend'] for r in dispatch['parses']})) or 'no backend'} on measured times, and {len(dispatch['device_arrays'])} of {len(dispatch['arrays'])} array path(s) cleared the CuPy break-even")
print(f"measured over the {len(dispatch['measured_tables'])} audited table path(s): building them on the host cost {dispatch['host_build_s'] * 1000:.0f} ms against {dispatch['device_transfer_s'] * 1000:.0f} ms to put the same columns on the device and read them back, so the dispatcher avoided {dispatch['avoided_s'] * 1000:.0f} ms of transfer that bought nothing" + (f"; {len(dispatch['cudf_rejected'])} path(s) cuDF could not hold at all: {', '.join(dispatch['cudf_rejected'])}" if dispatch["cudf_rejected"] else ""))
display(dispatch_calibration_df.to_pandas().pivot(index="rows", columns="op", values="speedup_end_to_end"))
display(dispatch_log_df.to_pandas().sort_values("rows", ascending=False).head(DISPATCH_TABLE_ROWS)[["path", "kind", "rows", "backend", "host_s", "h2d_s", "d2h_s", "speedup"]])
display(Markdown(f"**Observation.** The GPU wins on this workload where the data is large and loses where it is not, and both halves of that are now measured rather than assumed. "
                 f"The end-to-end break-even for a table is {DISPATCH_TABLE_BREAKEVEN_ROWS} rows; the largest table this run builds is {dispatch_largest['path']} at {dispatch_largest['rows']}, "
                 f"which is {DISPATCH_TABLE_BREAKEVEN_ROWS / max(dispatch_largest['rows'], 1):.0f}x short of it, so {dispatch_backend_counts.get('pandas', 0)} of {len(dispatch['tables'])} table paths are host tables and the notebook says so on each one. "
                 f"That is not a retreat from the GPU: it is what makes the real device work legible. The Warp geometry audit runs {int(warp_geometry_df['faces'].sum()):,} faces of kernel work in section 8.1.4, "
                 f"and the renderer itself is the entire point of the machine. The array side is the interesting one, because the three operations this notebook performs break even {max(DISPATCH_ARRAY_BREAKEVEN.values()) / max(min(DISPATCH_ARRAY_BREAKEVEN.values()), 1):.0f}x apart: "
                 f"{', '.join(f'{_op} at {_n:g} elements' for _op, _n in DISPATCH_ARRAY_BREAKEVEN.items())}. A {RENDER_W}x{RENDER_H} RGBA frame is {RENDER_W * RENDER_H * 4:,} elements, "
                 f"so {len(dispatch['device_arrays'])} of {len(dispatch['arrays'])} array path(s) clear their own bar and the rest are host work through the same code. "
                 f"Dispatching those on one number, or on the habit of writing cp., would have got at least one of them wrong."))
plt.show()
'''


def _report(nb):
    assert "crossover_rows" in nb.nb.cells[nb.find("%%step_checkpoint rapids_crossover only")].source
    nb.replace_cell("%%step_checkpoint rapids_crossover only", REPORT_CELL)
    nb.replace_cell('## 13.2 RAPIDS Crossover Study', REPORT_MD)
    nb.sub('"rapids_crossover", "compute_report", "execution_report", "close_out",',
           '"dispatch_report", "compute_report", "execution_report", "close_out",')
    nb.sub('    "rapids_crossover": []',
           '    "dispatch_report": [\n'
           '        "dispatch",\n'
           '        "dispatch_calibration_df",\n'
           '        "dispatch_log_df",\n'
           '        "dispatch_summary",\n'
           '        "dispatch_state",\n'
           '        "dispatch_backend_counts",\n'
           '        "dispatch_largest",\n'
           '    ]')


# =============================================================================================
# the acceptance row, the state vector and the report prose
# =============================================================================================
DISPATCH_ROW = '''    {"id": "W2-B", "tier": "evidence_only", "criterion": f"every table, CSV parse and shared image-metric array path selects its backend from a calibration measured in this kernel, at a {DISPATCH_MIN_SPEEDUP}x end-to-end margin, and logs the backend, the transfer cost and the achieved speedup", "plan_ref": "week 2: the compute report accounts for where the run spends its hardware",
     "evidence": "reports/dispatch_calibration.csv, reports/dispatch_log.csv, reports/backend_dispatch.json, figures/backend_dispatch.png",
     "measured": f"calibrated in {DISPATCH_CALIBRATION_S}s over {len(DISPATCH_LADDER)} sizes x 4 operations x {DISPATCH_REPEATS} repeats: cuDF break-even {DISPATCH_TABLE_BREAKEVEN_ROWS} rows, CuPy break-even {DISPATCH_ARRAY_BREAKEVEN_ELEMS} elements; by this point the run has dispatched {len(_acc_dispatch['tables'])} table path(s) (largest {_acc_dispatch['largest_table']['rows']} rows), {len(_acc_dispatch['parses'])} parse(s) and {len(_acc_dispatch['arrays'])} array path(s), of which {_acc_dispatch['backends'].get('cudf', 0) + _acc_dispatch['backends'].get('cupy', 0)} went to the device on measurement; sending the {len(_acc_dispatch['measured_tables'])} audited tables there anyway would have cost {_acc_dispatch['avoided_s'] * 1000:.0f} ms of transfer for no work",
     "status": "pass" if _acc_dispatch["state"] == "dispatch_measured" else "fail", "owner": "Sarthak"},
'''


def _acceptance(nb):
    nb.sub('acceptance_rows = [\n    {"id": "W1-A", "tier": "release",',
           '_acc_dispatch = dispatch_accounting()   # the dispatch log as it stands at the acceptance cut; section 13.2 reports the same accounting in full\n'
           'acceptance_rows = [\n    {"id": "W1-A", "tier": "release",')
    nb.sub('    {"id": "W2-L", "tier": "release",', DISPATCH_ROW + '    {"id": "W2-L", "tier": "release",')
    nb.sub('    {"state": "label_metrics", "value": label_audit_metrics_state,',
           '    {"state": "backend_dispatch", "value": _acc_dispatch["state"], "evidence": f"cuDF break-even {DISPATCH_TABLE_BREAKEVEN_ROWS} rows and CuPy break-even {DISPATCH_ARRAY_BREAKEVEN_ELEMS} elements measured in this kernel; {_acc_dispatch[\'backends\'].get(\'pandas\', 0)} host and {_acc_dispatch[\'backends\'].get(\'cudf\', 0)} device table path(s), {len(_acc_dispatch[\'arrays\'])} array path(s)"},\n'
           '    {"state": "label_metrics", "value": label_audit_metrics_state,')


def _prose(nb):
    nb.sub("- Canonical one-class-per-prim semantics eliminated compound segmentation labels;",
           "- Backend choice is measured, not assumed: a calibration in this kernel puts the end-to-end cuDF break-even at {DISPATCH_TABLE_BREAKEVEN_ROWS} rows ({DISPATCH_TABLE_OPS_WINNING} of the 3 table operations win anywhere inside the ladder at all) against a largest table of {dispatch_largest['rows']} rows, so {dispatch_backend_counts.get('pandas', 0)} of {len(dispatch['tables'])} table paths are host tables and each one logs the backend it got and what the alternative would have cost. The array break-evens span {max(DISPATCH_ARRAY_BREAKEVEN.values()) / max(min(DISPATCH_ARRAY_BREAKEVEN.values()), 1):.0f}x by operation ({', '.join(f'{_op} {_n:g}' for _op, _n in DISPATCH_ARRAY_BREAKEVEN.items())}), which is why the dispatch reads the operation and not only the size, and {len(dispatch['device_arrays'])} of {len(dispatch['arrays'])} array paths clear their own bar. The unambiguous device work is elsewhere and is where it should be: the Warp geometry kernels, and the renderer.\n"
           "- Canonical one-class-per-prim semantics eliminated compound segmentation labels;")


def apply(nb):
    _imports(nb)
    _env_report(nb)
    _knobs(nb)
    _dispatcher(nb)
    _call_sites(nb)
    _image_helpers(nb)
    _report(nb)
    _acceptance(nb)
    _prose(nb)
    return nb.edits
