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
  equivalence by itself). Incompatible units remain diagnostic-only; no row
  renormalisation is applied. Columns exceeding complete geographic grid-cell
  area are rejected.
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
  check. Daily means are averaged across complete calendar months, never
  summed. Monthly means are retained; duplicate/missing dates fail. Per-unit
  incomplete temporal coverage is missing. Gregorian datetime64 and centred
  day/month labels only. If present, history_window_seconds is verified.
  Sharded history is not supported by the initial reader.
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
Use separate output directories for each run. An incomplete run leaves
`summary.json` with status started, not complete.

A one-month pilot is intended for extraction/aggregation verification, not
seasonal, interannual or efficiency score interpretation. For the five-year
evaluation, extend the dates only after the pilot is scientifically validated.

## Outputs

| Output | Meaning |
| --- | --- |
| network_support.nc | Static topology, support area and eligibility diagnostics |
| simulation_monthly.nc | Monthly native area and common-denominator fraction |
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
cover ordering, dimensions, bounds, area support, zero/missing masks,
calendar completeness, ID alignment, existing metric reuse, and a CLI smoke
test. Run these tests and the existing grid/station regression suite before
merging. Synthetic tests do not establish that a specific CTL network is
scientifically suitable.

Future work: verified overlap weights for different grids, actual regional
geographic footprints and masks, efficient chunked extraction for larger
global runs, sharded histories, shared support across multiple experiments,
persistent mapping caching, integrated configuration/runner/output and
visualisation. A production unitcatchment data type must be variable-specific;
do not change all CoLM variables to this spatial support.
