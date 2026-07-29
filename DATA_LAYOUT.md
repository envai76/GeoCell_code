# External data and artifact layout

Data are not included in the code repository. After obtaining the separate
data package, use a working root with the following layout:

```text
RGC_WORKING_ROOT/
  RGC-Approx/
  RGC-Structured-Raw/
  RGC-Structured-Prepared/
  RGC-Structured-Splits/
  offset_one_head_rebuild/
    runs/
      rgc_structured_v1_sink_overlap/
        checkpoints/
          best_loss.pt
```

Before running the RGC notebooks, set:

```text
GEOCELL_RGC_ROOT=path/to/RGC_WORKING_ROOT
GEOCELL_RGC_APPROX_COUNTS=path/to/manual_counts.csv
```

For DSB2018, place the downloaded dataset and model artifacts at the paths
specified in `code/dsb2018/config_offset_v2.json`. The notebooks validate all
required inputs before training or evaluation.

