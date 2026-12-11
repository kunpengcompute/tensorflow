# Release Notes

## Revision History

| Document Version | Release Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | First release. |

## Version Mapping

### Product Information

| Item | Content |
| --- | --- |
| Product | Kunpeng BoostKit |
| Product version | 26.3.0 |
| Software | Kunpeng TensorFlow Inference Optimization |
| Software version | v1.3.0 |
| TensorFlow version | 1.15.0 |
| KDNN version | 3.3.0 |
| Python version | 3.7 |
| Bazel version | 0.26.1 |

### OS, Compiler, and CPU Compatibility

| OS | CPU type | Compiler |
| --- | --- | --- |
| openEuler 24.03 LTS SP3 | Kunpeng 920 7282C | GCC 12.3.1 |

## Important Notes

- KDNN must be obtained separately and must match the version listed above; a mismatch can break the build or the run.
- Blocked layout and the cost model are off by default and must be enabled with the variables described in the API Reference.
- Blocked layout gives no benefit when weights change on every request.
- ANNC is a separate plugin and is not part of this patch.

## V1.3.0

### Feature Updates

- Added blocked layout for KDNN weights. Constant weights are reordered once into the internal blocked format and cached, removing repeated weight preparation.
- Added a cost-model thread partition for KDNN. The split now follows the work each thread carries instead of a fixed even division.
- Added KDNN dispatch for MatMul, BatchMatMul and their fused forms with float32 on CPU.
- Added documentation for the ANNC fused operator optimization, which is delivered as a separate plugin.

**Modified features**

None

**Removed features**

None

### Resolved Issues

None

### Known Issues

None
