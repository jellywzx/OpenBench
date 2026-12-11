# Experimental native Unitcatchment evaluation

The standalone prototype in `openbench.data.unitcatchment` evaluates CoLM's
native, unsharded Unitcatchment history against a monthly, regular-grid
inundation fraction product. It does **not** replace the existing grid/station
runner, change the model catalog defaults, or submit a new simulation. It is
experimental: validate the actual parameter file and simulation provenance
before treating the scores as research results.

## Scientific contract

- The native unit identifier is the one-based row number in the actual CoLM
  parameter file. `seq_x` and `seq_y` identify the native history output slot,
  not a rectangular catchment footprint. Duplicate output slots are rejected.
- `inpmat_x`, `inpmat_y` and `inpmat_area` define unnormalised input-grid overlap
  areas. Confirm the meaning and units of the parameter product. Provide
  `--overlap-area-unit m2` or `km2` explicitly. Internally all areas are m2.
- The initial implementation accepts only an identical complete global
  rectangular reference grid, allowing reversed latitude and cyclic longitude
  reorderings. Grid centres and any declared cell bounds are checked. Different
  resolutions, shifted grids, irregular grids and regional reference subsets
  are rejected. Never interpolate outlet values to make grids match.
- The reference fraction must be a 0–1 ratio of the full geographic cell
  area. With the explicit uniform-within-cell assumption, estimated reference
  area for unit u is the sum of overlap_area(u,g) times fraction(g).
  The row sum of the overlap matrix must match model topo_area within the
  configured relative tolerance (default 0.001; not evidence of physical
  equivalence by itself) for strict evaluation. Incompatible units remain
  diagnostic-only; no row renormalisation is applied. Columns exceeding the
  selected full-cell area by more than the configured tolerance are rejected;
  all strict excess within tolerance is retained and flagged.
- Both fractions use the model topo_area only after this support check.
  Reference area beyond that denominator (except numerical roundoff) is
  flagged and excluded. Ocean/land and wetland-process differences are not
  removed by this algorithm. GIEMS-MC ISW includes saturated wetlands as well
  as inundation and is not a pure river-overbank reference.
- Valid zero is retained. Negative sentinels must be properly masked by CF
  metadata before use. Files declaring zero missing are rejected; no inferred
  recovery of dry samples. Partial reference coverage is reported, but not
  extrapolated. Only complete mapped support (arithmetic tolerance 1e-10)
  enters scoring.
- Native history must contain both f_floodarea (m2) and f_floodfrc (0–1);
  the reader checks their identity against topo_area. The legacy label
  `100%` is accepted only for the native fraction with this numeric identity
  check. The native binary64 fraction may be exactly one representable step
  above one (1.0000000000000002), matching the Task 03 CTL observation.
  Keep the raw fraction unchanged for the area/topo_area identity check.
  Reject larger excursions, negative values and infinities. Reference
  fractions still require the exact [0, 1] range. The existing reconstructed
  ratio check (1e-7 tolerance) and derived-monthly fraction bound are unchanged;
  original and averaged areas are never clipped. After verifying equal-duration natural days, daily means are
  reduced with OpenBench's existing shared time resampler, never summed
  as areas. Monthly means are retained. Require Gregorian
  datetime64 plus history_window_seconds and history_window_end_minutes.
  Reject missing metadata, non-calendar windows, duplicates, gaps and
  inconsistent labels before reading flood values. Incomplete per-unit
  temporal coverage is missing. Sharded history remains unsupported.
- The history must actually use the supplied river network. Identical grid
  coordinates alone do not prove network identity. Check run manifests,
  parameter-file provenance and local CoLM changes before confirmation.

## Audit first

From the repository checkout, install the usual OpenBench dependencies with
`pip install -e .`. Then use a **new output directory** (replace placeholders):

```bash
python -m openbench.data.unitcatchment.cli \
  --network /path/to/actual_river_network.nc \
  --overlap-area-unit m2 \
  --reference /path/to/GIEMS_MC_ISW_LowRes_2001_2005.nc \
  --reference-var inund_sat_wetland_frac \
  --audit-only \
  --output-dir ./ucat_audit
```

Use the actual overlap-area unit and reference variable name. Inspect
`summary.json` and `network_support.nc`: unit IDs, mapped area, topo_area,
mapped/topo ratio, and area_support_eligible. If the grid or unit check fails,
stop and inspect the source. Do not loosen tolerances just to obtain scores.

### Legacy CoLM parameter files and area bases (Task 02B)

Real routing parameters may declare `lon(nx)` and `lat(ny)`. The reader
checks the coordinate variables against the canonical global grid rather
than requiring dimensions literally named lon and lat.

For a legacy `inpmat_area.units="1"` file, supply
`--overlap-area-unit m2 --overlap-unit-override-reason "..." ` only when
source evidence supports interpreting its raw values as square metres.
The declared unit, chosen unit and reason are recorded. Other conflicts
are rejected. This does not certify file provenance or change its metadata.

The default `--grid-area-basis colm_sphere` retains R=6371220 m. The
alternative `--grid-area-basis cama_rgetarea` uses the analytic approximation
in [CaMa generate_inpmat.F90](https://github.com/global-hydrodynamics/CaMa-Flood_v4/blob/9f9660ff45f1362f1d185b7776a4258f04d1f2d6/map/src/src_param/generate_inpmat.F90#L319-L385):
a=6378136 m, e2=0.00669447. This is a candidate full-cell area basis, not a
reconstruction of the actual high-resolution grdare land-area product or
Fortran pixel accumulation. No weight is changed, and the default tolerance
remains 0.001. Inspect both ratios, strict excess flags and per-unit affected
support in the audit outputs.

The supplied CTL audit reported zero columns beyond 0.001 under the candidate
CaMa formula, but 51,403 strictly above full-cell area (maximum ratio
1.000229). The actual source file provenance and topo/mapped physical support
were not established. The strict eligibility condition is unchanged.

### Experimental reference-only preprocessing

When physical support remains unresolved, the opt-in mode below estimates
uniform-within-full-cell reference area on mapped support. It is not a
model evaluation and does not require or imply `--confirm-support`.

```bash
python -m openbench.data.unitcatchment.cli \
  --network /path/to/actual_river_network.nc \
  --overlap-area-unit m2 \
  --overlap-unit-override-reason "Legacy units=1; CaMa source supports m2, file provenance unresolved" \
  --grid-area-basis cama_rgetarea \
  --reference /path/to/GIEMS_MC_ISW_LowRes_2001_2005.nc \
  --reference-var inund_sat_wetland_frac \
  --experimental-reference-only \
  --start 2001-07 --end 2001-07 \
  --output-dir ./ucat_reference_experimental_200107
```

Omit the override reason for correctly labelled area units. Experimental mode
writes `experimental_reference_area` for complete mapped coverage even
when mapped and model areas differ, preserving the strict eligibility flag
and the flag for intersecting strict column excess. It assumes the weights
represent geographic area and reference fractions use the full-cell
denominator. It neither proves those assumptions nor calculates a common
fraction. It includes flagged within-tolerance strict excess, does not
recover subgrid wetland distribution, and does not extrapolate missing data.
No history or metrics are read/calculated; the output lacks the strict
evaluator's required area/fraction variables. Do not rename it to bypass
scoring safeguards. Allocation B remains external sensitivity analysis,
not a production algorithm.

### History time audit (Task 02C)

CoLM writes the true end time and elapsed seconds separately from its
history time label. For daily output the label is 12 hours before the end;
for monthly output it is 15 days before the end, not necessarily the exact
calendar midpoint. See CoLM [ncio_write_time](https://github.com/zhongwangwei/CoLM202X/blob/25a324dbd1b8a41007b74491fc398c865ed6b250/share/MOD_NetCDFSerial.F90#L1981-L2053)
and [route_hist_begin](https://github.com/zhongwangwei/CoLM202X/blob/25a324dbd1b8a41007b74491fc398c865ed6b250/main/HYDRO/MOD_Grid_RiverLakeHistRoute.F90#L175-L187).

The reader now validates the actual metadata before extraction: require
complete natural days or months ending at the exact calendar boundary,
with elapsed seconds equal to the calendar duration within 0.001 s
(roundoff only). Accept the source label convention or the true midpoint.
Missing metadata is an error; there is no legacy inferred-window override.
Reject short/shifted/cross-month windows and duplicate or overlapping
records in the requested interval, including across restart files.
All records in every matched file must have valid metadata even when
outside the requested interval. Use only the intended frequency's files.
Do not include both daily and monthly history in the glob.

First audit the full requested time range without accessing flood values,
network or reference data:

```bash
python -m openbench.data.unitcatchment.cli \
  --history-time-audit \
  --history-glob '/path/to/CTL/history/ACTUAL_DAILY_UNITCAT_PATTERN.nc' \
  --history-frequency day \
  --start 2001-01 --end 2005-12 \
  --output-dir ./ucat_time_audit
```

Replace the glob with the actual unsharded daily Unitcatchment files.
This mode writes `history_time_windows.csv` (source file, zero-based record
index, label, calendar-window boundaries, reconstructed recorded start,
and recorded/expected durations),
`history_monthly_coverage.csv`, and `summary.json`. It does not confirm
spatial support, read simulated flood values, or score the model. For
2001–2005 a complete daily Gregorian series has 1,826 windows in 60 months.
For monthly output the corresponding audit expects 60 windows. A failed
audit must be investigated rather than bypassed by changing time labels or
dropping restart records arbitrarily.

For extraction, the window audit guarantees equal-duration complete
natural days (or one complete monthly record). The native reader therefore
reuses the ordinary OpenBench arithmetic-mean reduction, rather than
maintaining a separate duration-weighted monthly averaging implementation.
The original resampling and same-frequency optimization have been moved
unchanged to `openbench.data.time_utils.resample_time`; grid processing
calls the same function through its existing entry point. The native
reader reads and aggregates one calendar month at a time to avoid
materializing an entire multi-year daily array. Files spanning multiple
months may be reopened. The strict per-unit complete-record mask is
applied separately, so generic grid missing-value semantics are unchanged.

### Native history extraction and boundary diagnostics (Task 03)

The CTL pilot reported 5,957 native daily unit-record fractions greater
than one in July 2001, with maximum 1.0000000000000002 and zero mismatch
against area/topo_area. The reader accepts only this one binary64 ULP
above one in native history. It reports the raw above-one sample count
and maximum excess in `native_fraction_raw_above_one_count` and
`max_native_fraction_raw_excess`. Derived monthly fractions that are
bounded at one after validation are counted separately in
`monthly_fraction_clipped_above_one_count`, with maximum pre-correction
excess in `max_monthly_fraction_excess_before_clipping`. These are
diagnostics, not an alteration of the raw data or an area normalization.

Native extraction reads contiguous time slabs using basic file slicing
(at most four consecutive records, targeting at most 32 MiB of decoded
grid values per slab, with at least one full plane required). It then uses
paired NumPy outlet indices on each in-memory slab, rather than requesting
hundreds of thousands of vectorized spatial points from the file backend.
The actual spatial indices, time order, CF masks and numeric values are
preserved. The resulting unit arrays still go through the same native
identity checks and shared time resampler. The slab limit is not a limit on
total process memory: one month of native values and temporary validation
arrays are still needed. Performance on the actual CTL files must be
measured rather than inferred from synthetic tests.

The history metadata provide a file-level
window and cannot prove that every internal time step for every unit is
valid. The reader reports finite paired record counts and the nominal
calendar duration they represent, not independently measured per-unit
substep coverage. A missing record/value is not treated as dry.

### Experimental area matching service (Task 07A)

The new non-scoring service is reusable from Python without parsing CLI
arguments or invoking the runner. The existing standalone modes and their
scientific gates remain unchanged. The existing Grid/Station configuration
and runner do not yet accept Unitcatchment.

```python
from openbench.data.unitcatchment.service import (
    prepare_experimental_area_match,
    write_experimental_area_match,
)

products = prepare_experimental_area_match(
    network_file="/path/to/network.nc",
    history_files=["/path/to/native_unitcat_2001-07.nc"],
    reference_file="/path/to/reference.nc",
    fraction_var="inund_sat_wetland_frac",
    start="2001-07",
    end="2001-07",
    history_frequency="day",
    overlap_area_unit="m2",
    lat_name="latitude",
    lon_name="longitude",
    grid_area_basis="cama_rgetarea",
    overlap_unit_override_reason="CaMa source supports m2; legacy units=1; provenance unresolved",
)
write_experimental_area_match(products, "./ucat_match_200107")
```

Omit the override for correctly labelled network weights. The caller must
supply the actual history/network and choose a reference whose fractions
can be interpreted on full geographic grid-cell support. Alternatively use
the new explicit `--experimental-area-match` CLI mode with the same network,
reference, history and period arguments shown in the strict evaluation
example below, **without** `--confirm-support`. That flag is rejected in
experimental mode. No scoring is performed.

The service calls the existing native reader and reference-only aggregation.
`match_experimental_area` can also match their already preprocessed products:
it requires network fingerprint, unique identical ID sets, exact requested
month starts, representative coordinates, area units, and matching support
diagnostics. It restores canonical order rather than silently intersecting
IDs or times. The resulting `matched_area.nc` preserves separate source
areas in m2 and an explicit `paired_valid` flag. Numerical
`area_support_eligible` and `touches_strict_column_excess` remain independent
diagnostics, not pairing filters or confirmation of physical equivalence.
The paired monthly totals are missing if no finite pair exists. Reference
coverage and native complete-month count/seconds are retained; use
`decode_timedelta=False` when reopening seconds variables.

The output directory must be new. Five NetCDF products (network support,
grid support, simulation, experimental reference, matched area) are written
using OpenBench's shared atomic NetCDF helper. The JSON manifest is written
atomically with status started, then complete only after all files succeed.
Failed writes may leave partial products with an incomplete manifest; no
resume/cache integration is implemented yet. The product does not contain
scoring-compatible paired area/fraction variable names or any scores.

### Variable-level configuration preview (Task 07B)

The legacy runtime still supports Grid and Station only. A draft native
configuration can now be checked explicitly with Python:

```python
from openbench.config import load_config

cfg = load_config("unitcatchment.yaml", allow_unitcatchment_preview=True)
options = cfg.simulation["CTL"].variables["Inundation_Area"]["unitcatchment"]
```

The generic `load_config` default and legacy adapter still refuse
Unitcatchment; the dedicated `openbench check` and `openbench run`
commands now opt into the validated schema and dispatch to a separate
experimental runner (Tasks 07C-E). The preview flag by itself is a
static schema check, not a physical-support confirmation.

```yaml
project:
  name: native_area_preview
  output_dir: ./output
  years: [2001, 2005]
  tim_res: Month
  unified_mask: false
  generate_report: false

evaluation:
  variables: [Inundation_Area]

reference:
  Inundation_Area: GIEMS_MC_ISW

simulation:
  CTL:
    model: CoLM2024
    root_dir: ./history
    data_type: grid
    variables:
      Inundation_Area:
        data_type: unitcatchment
        unitcatchment:
          mode: experimental_area_match
          network_file: ./network.nc
          history_glob: ./history/*_hist_unitcat_*.nc
          history_frequency: day
          overlap_area_unit: m2
          overlap_unit_override_reason: "Legacy unit label; provenance unresolved"
          grid_area_basis: cama_rgetarea
          area_rtol: 0.001
          start: "2001-07"
          end: "2001-07"
          references:
            GIEMS_MC_ISW:
              reference_file: ./reference.nc
              fraction_var: inund_sat_wetland_frac
              lat_name: latitude
              lon_name: longitude
              data_type: grid
              tim_res: Month
              denominator: full_geographic_grid_cell
              allocation: uniform_within_cell

metrics: []
scores: []
comparison:
  enabled: false
statistics:
  enabled: false
```

The source-level data type remains grid/stn, and the built-in catalog is
unchanged. Only the explicitly selected CoLM native `Inundation_Area`
variable accepts the nested block. Other variable declarations keep their
existing overrides, but mixed execution is not enabled. Native variable
name/unit are fixed to `f_floodarea` / `m2`; the variable time resolution
is derived from the declared day/month history frequency. Generic
conversion, compute, fallback and grid/station selection options on the
native variable are rejected rather than ignored.

Each selected reference source has an explicit pair-specific grid/month
binding; the source name is a label, not proof that the registry contains
that dataset or that its scientific definition is valid. The two spatial
assumptions are required and do not confirm physical support. Actual
reference type, units, grid, history metadata and source provenance must
still be checked during processing. Relative paths **inside the
unitcatchment block** resolve against the main YAML directory, with
environment variables and user home expanded; existing path rules for
other variables are unchanged. The period defaults to January of the
first project year through December of the last; an explicit month range
must lie within those years. A legacy overlap-unit override, if supplied,
requires m2 and a nonempty reason; the real file metadata determine
whether that override is needed.

For this preview require explicit empty metrics and scores, Month target,
global bounds, UTC, no basin mask, no unified grid mask, no groupby,
drawing-only, comparison, statistics or automatic report. These
restrictions also apply to the dedicated experimental runner. Mixed
Grid/Station scoring runs are not enabled. No legacy cache, drawing or
scoring path is enabled.

### Integrated experimental project (Tasks 07C-E)

Save the YAML example above as `unitcatchment.yaml`, with actual paths.
The output project directory must not already exist.

```bash
openbench check unitcatchment.yaml
openbench run unitcatchment.yaml --dry-run
openbench run unitcatchment.yaml
```

The first two commands validate the explicit schema, file presence,
network and reference-grid metadata, requested reference months and
actual native history windows. They inspect the flood variable headers
but do not read all flood/fraction values, prove per-unit coverage,
create outputs or calculate scores. The run uses the same public
`run_evaluation` entry point as ordinary projects, but dispatches before
legacy adapter bindings or Dask setup. The Task 07A service performs the
actual data-value, coverage and pairing checks.

Only a dedicated Inundation_Area project with explicit native settings
for every selected simulation is supported. Multiple simulations and
reference bindings run serially, with a separate product directory for
each pair; no cross-pair reference deduplication or common-mask
computation is performed. Other variables may be declared in the
source but may not be selected together with Unitcatchment in this
initial runner. Use separate project names for Grid/Station runs.

Require explicit empty metrics and scores, a global monthly project,
UTC, disabled unified grid mask, comparison/statistics/groupby/report
and drawing-only. Omit target grid_res, project.weight, reference.overrides and Dask;
explicit reference bindings bypass the registry. `--force`,
`--resume`, `--comparison-only`, `--dump-config` and strict-reference
mode are unsupported. The native block governs history layout and
period, not the source-level prefix, suffix, root directory or default
time offset. Pairwise matching uses exact requested months regardless
of generic grid time-alignment settings. The runner is serial; generic
grid worker-count and IO batching settings are not applied.

Output layout:

```text
<output_dir>/<project.name>/
  unitcatchment_run_manifest.json
  data/unitcatchment/Inundation_Area/<sim>/<ref>/
    network_support.nc
    grid_support.nc
    simulation_monthly.nc
    experimental_reference_monthly.nc
    matched_area.nc
    summary.json
```

The project manifest records normalized configuration, per-pair
parameters and assumed reference definition, the actual full network
SHA-256, sampled history/reference file digests with size and file
timestamps, shared source-code and numeric-stack fingerprints, and
an audit-only task signature. Input signatures are rechecked after
processing; sampled digests do not prove immutable file contents.
No cache reuse is authorized by these signatures. Existing projects
are refused rather than silently overwritten or resumed. Legacy
runner output cannot reuse an existing native project name. Atomic
writes and per-pair output checks precede the project complete status;
a failed project may contain partial products or completed earlier
pairs, but never a project complete manifest.

The integrated result remains an experimental area comparison, not
physical support confirmation, a formal metric, score, or ranking.
Task 07E requires actual server-side regression and single-month
round-trip comparison with the previously validated standalone products.
Use `scripts/validate_unitcatchment_project.py` with the actual YAML,
`--baseline-simulation` and `--baseline-reference` from the earlier pilot;
optionally supply four expected unit-month counts with
`--expected-counts PAIRED STRICT OUTSIDE COLUMN_EXCESS`. It runs
check, dry-run and execution via the current Python interpreter, then
compares the areas, coverage, time counts and support flags exactly.
Use a new project name. The script never computes scores.

### Strict evaluation

Only after confirming the source/target support definitions and history
provenance, run the independent evaluation, initially for a short period:

```bash
python -m openbench.data.unitcatchment.cli \
  --network /path/to/actual_river_network.nc \
  --overlap-area-unit m2 \
  --reference /path/to/GIEMS_MC_ISW_LowRes_2001_2005.nc \
  --reference-var inund_sat_wetland_frac \
  --history-glob '/path/to/CTL/history/*_hist_unitcat_*.nc' \
  --history-frequency day \
  --start 2001-07 --end 2001-07 \
  --confirm-support \
  --output-dir ./ucat_ctl_200107
```

Select `month` instead of `day` only for actual monthly mean history.
The quoted glob is expanded by the module. Nonstandard latitude/longitude
coordinate names can be set with `--reference-lat` and `--reference-lon`.
For the audited GIEMS-MC ISW file specifically, pass
`--reference-lat latitude --reference-lon longitude` to the spatial audit,
experimental reference-only preprocessing, and any eventual evaluation.
The default lat/lon names remain unchanged for other files.
Use separate output directories for each run. An incomplete run leaves
`summary.json` with status started, not complete.

A one-month pilot is intended for extraction/aggregation verification, not
seasonal, interannual or efficiency score interpretation. For the five-year
evaluation, extend the dates only after the pilot is scientifically validated.

## Outputs

| Output | Meaning |
| --- | --- |
| network_support.nc | Static topology, both support areas, strict eligibility and column-excess flags |
| grid_support.nc | Column coverage, both area-basis ratios, strict and beyond-tolerance excess flags |
| experimental_reference_monthly.nc | Reference-only area estimate, coverage and support diagnostics; never scores |
| history_time_windows.csv | Verified history metadata and individual calendar windows |
| history_monthly_coverage.csv | Count, endpoints and duration by requested calendar month |
| simulation_monthly.nc | Monthly native area/fraction; finite record counts and nominal durations |
| matched_area.nc | Experimental separate source areas, finite-pair mask, coverage and support flags; no scores |
| reference_monthly.nc | Aggregated area/fraction, known area, valid area, coverage, flags |
| scores_inundation_fraction.nc | Per-unit fraction metrics and score components |
| scores_inundation_area.nc | Per-unit area metrics, errors in m2 |
| global_summary.csv | Area-weighted means of valid per-unit metrics, valid counts/areas |
| common_support_timeseries.nc | Paired monthly and fixed-all-month support totals and counts |
| summary.json | Run status, source paths, network SHA-256, eligibility and coverage summary |

The score engine reuses existing OpenBench temporal metrics and component
formulas. The spatial score is the existing unweighted spatial-pattern score
on unit-catchment paired monthly means, not a polygon-area-weighted pattern
correlation. Overall_Score uses available components with weights 1, 2, 1, 1,
1 and requires at least one nonspatial component, consistent with this fork's
current policy. Overall_Score_strict requires all five components;
nSeasonalityScore is reported independently. Each location's time-series
metric is based on finite paired values. Constant-series undefined scores
are not filled with zero or one. Regional summaries of location scores
are distinct from scores calculated on regional totals. The first release
reports a whole-domain summary only; totals use explicitly reported common
support, not unobserved units.

## Tests and remaining work

```bash
python -m pytest tests/test_unitcatchment/ -q
```

The tests use synthetic parameter, history and reference NetCDF files. They
cover ordering, real-format coordinate dimensions, explicit legacy unit
interpretation, both area bases and excess flags, non-identity area
aggregation, all-missing versus valid zero, strict versus experimental
separation, bounds, calendar completeness, ID alignment, existing metric
reuse, and CLI smoke tests. Task 02C adds nonconstant daily means, a leap
February, actual fixed-offset monthly labels, all-missing versus dry,
missing/incorrect/shifted window metadata, cross-file overlaps and gaps,
and the metadata-only CLI. The follow-up refactor adds shared-resampler
equivalence checks (mean/sum, arrays/datasets and same-frequency relabeling)
and a multi-month, multi-file native aggregation test. Task 03 adds
native binary64 boundary, strict reference range and area identity
regressions, plus bounded slab extraction tests with packed CF values,
permuted dimensions and nonmonotonic record selections. Run these tests and
the existing grid/station regression suite before merging. Synthetic tests do not establish that a specific CTL network is
scientifically suitable.

Future work: verified overlap weights for different grids, actual regional
geographic footprints and masks, efficient chunked extraction for larger
global runs, sharded histories, shared support across multiple experiments,
persistent mapping caching, integrated configuration/runner/output and
visualisation. A production unitcatchment data type must be variable-specific;
do not change all CoLM variables to this spatial support.
