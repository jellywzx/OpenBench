# Overall Score aggregation modes

```yaml
evaluation:
  variables: [Inundation_Fraction]
  overall_score_mode: strict
metrics:
  - bias
  - RMSE
  - mean_absolute_error
scores:
  - Overall_Score
```

- `available` (default): renormalize over finite components at each location.
  At least one non-spatial component must be valid; spatial-only scores are
  not Overall Scores. Existing configurations retain their behavior.
- `strict`: require all five finite components at each location and use
  (nBiasScore + 2*nRMSEScore + nPhaseScore + nIavScore + nSpatialScore) / 6.
  Missing or infinite components produce NaN, not zero. Finite zero scores
  remain valid.

For stations the spatial score is calculated once over the network, as before.
An undefined implicit spatial score makes strict Overall Score undefined.
An explicitly requested nSpatialScore retains its existing error policy.

Ordinary metrics and individual scores are not masked by Overall Score
completeness. Bias, RMSE and mean_absolute_error remain meaningful for paired
constant-zero inundation observations. This does not restore data excluded
by quality control or preprocessing.

The diagnostics directory records component validity, all_five_valid_mask
and the selected aggregation mode in summary.json. An all-NaN strict result
is legitimate; a grid map is skipped when no complete locations exist.
Other explicitly requested metrics and scores retain existing availability
requirements.

Strict completeness is not a common mask across simulations. For paired or
factorial analysis use the intersection of valid locations across all
simulations (for Score HeatMap, set comparison.score_heatmap_mode to common).
For gridded common heatmaps, the spatial component is recomputed on the shared
paired-mean spatial domain. Overall Score then uses the configured aggregation
mode, before intersecting the per-simulation Overall Score masks. In strict
mode every used Overall Score location has all five finite components in
every simulation. Individual score rows retain their own common supports.
Report coverage alongside scores. Three-month seasonal subsets cannot support
the twelve-month phase score. Re-evaluate when changing modes; do not just
redraw older results. Separate project names are recommended.
