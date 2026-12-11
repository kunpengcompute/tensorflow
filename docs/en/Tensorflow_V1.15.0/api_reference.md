# API Reference

This document lists the environment variables for the KDNN and ANNC features. All of these features are controlled by environment variables; no model change is required. No model change is required.

## KDNN Switches

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `TF_DISABLE_KDNN` | Non-empty and not `0` | Unset, meaning enabled | Disables all KDNN paths so operators use the native implementation |
| `TF_KDNN_BLOCKING_LAYOUT` | Integer, non-zero enables | `0`, meaning disabled | Enables blocked layout so constant weights are packed and reused |
| TF_KDNN_MAX_PREPACK_BYTES | Decimal byte count | 268435456 (256 MiB) | Upper bound for one packed weight; a weight larger than this is not packed and takes the plain path |

All three are read on first use inside the process. TF_DISABLE_KDNN and TF_KDNN_BLOCKING_LAYOUT are also re-read each time a graph is built, so changing them at run time only affects sessions created afterwards; TF_KDNN_MAX_PREPACK_BYTES is read on the first pack only.

An empty value, a negative value, or a value that cannot be parsed as an integer makes `TF_KDNN_MAX_PREPACK_BYTES` log a warning and fall back to the default. A value larger than the available memory is not rejected up front; a weight whose packed form exceeds the limit is simply not packed.

When the cap is reached, already packed weights keep being reused and new weights use the plain path. Some operators stay fast while others do not; correctness is unaffected.

## Cost Model

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `KDNN_COST_MODEL` | `on` | Unset, meaning disabled | Enables the cost model that decides the multi-thread split |

The variable is read by the KDNN library. Only the exact value `on` enables it.

## Logging

| Variable | Values | Description |
| --- | --- | --- |
| `TF_CPP_VMODULE` | `kdnn_weights_cache=1` | Logs packed weight cache activity, used to confirm packing |

Separate modules with commas.

## ANNC Switches

| Variable | Values | Default | Description |
| --- | --- | --- | --- |
| `ANNC_ENABLE` | Non-empty and not `0` | Unset, meaning disabled | Enables ANNC graph rewriting |
| `ANNC_PIPELINE_PATH` | Executable path | `/usr/local/bin/annc-tf-pipeline` | Fusion pipeline location |
| `ANNC_TIMEOUT` | Seconds | `300` | Pipeline timeout; expiry is treated as a rewrite failure |
| `ANNC_WORK_DIR` | Directory path | Empty, decided by the pipeline | Pipeline working directory |
| `ANNC_BACKEND` | Backend name | Empty | Selects the ANNC backend |

Graph rewriting happens only while a session is initialized. If it fails, the original graph is returned and the model still runs.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> ANNC is a separate plugin. Install it as described in the ANNC repository before these variables take effect.

## Revision History

| Document Version | Release Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | First release. |
