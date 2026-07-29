# GeoCell anonymous code package

This is the code-only review package for the GeoCell experiments. It contains
the final RGC and DSB2018 preparation, training, validation, inference,
evaluation, baseline, and plotting notebooks.

The datasets, trained checkpoints, cached predictions, and generated result
figures are intentionally excluded. They should be distributed separately.

## Repository structure

```text
code/
  rgc/       RGC-Approx and RGC-Structured notebooks
  dsb2018/   DSB2018 notebooks and supporting scripts
requirements.txt
DATA_LAYOUT.md
```

All notebooks have been copied from the experimental workspace, had their
saved outputs cleared, and had personal paths replaced with neutral,
configurable paths. The original notebooks and all datasets were left
unchanged.

## RGC execution order

1. `00_Create_RGC_Structured_Animal_Level_Splits.ipynb`
2. `01_Prepare_RGC_Structured_Tiles.ipynb`
3. `01_Original_One_Head_Baseline.ipynb`
4. `03A_Continue_V1_on_RGC_Structured.ipynb`
5. `03C_V1_HardBackground_Sink_Overlap.ipynb`
6. `05_Compare_V1_vs_V1C_RGC_Structured_Validation.ipynb`
7. `06_V1C_Offset_Basin_Radius_Validation.ipynb`
8. `07_V1C_Per_Image_Adaptive_Basin_Validation.ipynb`
9. `08_V1C_Crowding_Aware_Adaptive_Basin.ipynb`
10. `09_Final_Frozen_Train_Validation_Test_Results.ipynb`
11. `10_Bland_Altman_Final_RGC.ipynb`

The RGC-Approx evaluations are in notebooks `14` and `15`. The CellPose
comparison is in notebook `17`.

Set the `GEOCELL_RGC_ROOT` environment variable to the local RGC working root.
For the RGC-Approx manual-count file, set `GEOCELL_RGC_APPROX_COUNTS`.

## DSB2018 execution order

1. `00_Setup_and_Checks.ipynb`
2. `01_Prepare_and_Inspect_Data.ipynb`
3. `09_Train_Offset_Only_V2.ipynb`
4. `10_Tune_Offset_Only_V2.ipynb`
5. `10C_Adaptive_Foreground_Filter_Comparison.ipynb`
6. `10B_Full_Validation_Export.ipynb`
7. `11B_Final_Test_With_Background_Filter.ipynb`
8. `06_Official_Benchmark_Evaluation.ipynb`

The release focuses on the final offset-only counting and localization
pipeline. Optional watershed-based coarse-region comparison notebooks are not
part of this code package.

