# Post hoc technical metric calibration

Source code for Supplementary Fig. 35 and Supplementary Table 18. This repository hosts the analysis and plotting code. Figure/table numerical data accompany the paper in Source_Data.zip; no results, cell matrices, predictions, manuscript files or figures are committed here.

## Plot the submitted numerical results

Install the plotting dependencies in requirements_plotting.txt in an isolated environment. Extract Source_Data.zip and set VC_CALIBRATION_ROOT to the extracted Source_Data/metric_calibration directory. Run `python plot_supp35.py`. This reads the summary CSV files and writes vector PDF, SVG and raster previews to figures/. Source_Data/metric_calibration/README.txt maps each panel to its exact numerical files. The original Figure 5 counts are preserved as fixed historical anchors.

## Recompute technical calibration

Use a separate environment with the verified computation versions in requirements.txt.

The computation uses existing frozen single-cell train/test/query role matrices, not newly simulated cells or retraining. These inputs must have the original 256-gene axes, role hashes and condition/source-group labels. Their inventory is sources/Panel_Inventory.json under VC_FAIR_ROOT; each entry supplies role file paths and SHA-256. VC_FAIR_ROOT/code/resource_lease.py provides the existing eight-core lease mechanism on the Linux research host. Retain the original role matrices and resource allocation protocol.

Set VC_CALIBRATION_ROOT to a writable analysis directory containing protocol.json (copy from the source-data protocol/ directory), frozen_profiles/ (the original model/reference NPZ arrays retained in the authors’ separate local reproducibility archive; the source-data ZIP provides their manifest and hashes), and author_source/Miller/. Obtain the author repository https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines and check out commit 15361aec8392fb45a75c8c9da88ca5e6510fca97 at author_source/Miller. The author source remains under its original license. Keep Python scripts together so sensitivity_extra.py and verify_author.py can import calibration_core.py.

Run `python verify_author.py`, then `python calibration_core.py`, then `python sensitivity_extra.py`. Completed dataset checkpoints are retained; use a fresh results directory to rerun a complete analysis. No model training is performed. For summary generation, place resulting files under collected/results/ and run `python summarize_results.py`; VC_ORIGINAL_RESPONSE_CSV optionally overrides the supplied frozen_profiles/original_response_repeat_summary.csv. Run plotting after summaries.

## Fixed methodological boundaries

Primary DE contrasts use matched query controls, an explicit adaptation for five single-condition frozen panels. The separate perturbation-versus-rest sensitivity has three datasets and must remain a separate scope. The target-excluded mean calibration negative differs from the original strong model-comparison reference. Interpolation alpha uses 1 minus adjusted p-values; WMSE weights use squared min-max-normalized absolute DE t-scores. Primary truth-derived weights and independent third-group weights are both evaluated. Preserve undefined values, losses, author-form clipped DRF, stabilized unclipped DRF, raw no-epsilon DRF and denominator flags. Ten technical splits and three computational seeds are not independent biological replicates. The frozen_profiles manifest describes the original Figure 5 prediction freeze; its protocol hash belongs to that original analysis, whereas protocol/protocol.json describes the new calibration.

Code changes here only replace host-specific roots with environment-variable overrides; scoring algorithms are unchanged from the executed analysis. Raw cell inputs remain necessary to rerun controls. The submitted summary and complete per-split/per-condition numerical results support figure reconstruction without those raw cell inputs.
