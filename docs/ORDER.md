# Find reversed blocks in a completed stack

A depth reversal can leave the middle image unchanged. It can also leave only part of a stack reversed if a job reuses its old tiles after a settings change. This check compares the entire depth at each level-zero block, including logical edge pixels. It needs no model, scanner volume or GPU.

## Run it

With the [preview packages](../requirements-preview.txt) installed, use the reference for the exact ID and render mode. For example, after the [single-patch Villa run](RENDER.md),

```bash
python check_order.py work/sample/run/stack.zarr \
  --known 20260225160055 example --output order.json
```

The bundled references cover the two 384 × 384 examples and all six `fine`, `coarse28` and `coarse` renders. Each is tied to this kit's original grid and output frame. A different crop, compiler, interpolation rule, pitch or input can give an unmatched result. Re-encoding the same decoded bytes is fine.

For a different grid, supply a **separate trusted render** with the same shape, origin, scale and other settings. Keep both stores unchanged while checking.

```bash
python check_order.py retry.zarr --against fresh.zarr --output retry-order.json
```

Both paths must be local Villa-style Zarr v2 groups with a 3D ZYX array at `0`, unsigned byte data, Blosc compression, zero fill, slash separators and full-depth blocks of 128 × 128 or smaller where an entire axis is shorter. Use direct headers. Consolidated metadata and competing v3 headers are refused because readers can then disagree even on the fill value of an omitted tile.

## Read the result

Each JSON tile gives its upper left corner in **local** row, column order. Add the crop origin to locate it on a larger chart. A tile is compared by SHA-256 of C-order ZYX bytes, clipped to the logical image. It is checked once in stored order and once reversed along Z. Padding beyond the canvas does not count.

| Result | Meaning |
| --- | --- |
| `forward` | Only the stored order matches the reference. |
| `reverse` | Only reversing the entire depth matches. |
| `symmetric` or `blank` | Both orders match. This gives no directional evidence. An absent zero block agrees with a blank reference. |
| `unmatched` | Neither order matches. Check other settings and input revisions. |
| `missing` | The absent block would decode to zeros, but the reference is nonzero. |
| `unreadable` | A block could not be read or decoded at the declared size. |

`mixed` requires at least one match in each direction. Other unmatched blocks can remain. Exit 0 requires an exact level-zero match with some directional evidence. Exit 1 means a difference or no directional evidence. A malformed or incompatible input is an error. Read the counts before deciding what went wrong. A wholly blank reference and candidate may be equal but reveal nothing about direction.

**What to do next.** Preserve both inputs. For a surprise reversal or unresolved mismatch, check the volume, mesh, offsets and normal settings, then rerender to a new directory. Never reverse individual blocks based on this report. Use [the complete render verification](RENDER.md) to check registration, expected layer content, coverage and every pyramid level. This diagnostic cannot certify those properties, choose the correct physical face of a sheet or identify ink. A trusted render could itself follow the wrong sheet.

## Evidence on real data

With the stock renderer we stopped six 29-plane PHerc0814 runs partway through and changed the direction on resume. The interruption logs identified the completed blocks before comparison. The following counts are tiles, including blank edge tiles.

| Segment | Forward | Reverse | Blank |
| --- | ---: | ---: | ---: |
| 20250928235954 | 179 | 180 | 173 |
| 20260225160055 | 124 | 125 | 151 |
| 20260226110425 | 180 | 180 | 180 |
| 20260226113324 | 186 | 186 | 198 |
| 20260226121302 | 187 | 188 | 195 |
| 20260226123353 | 187 | 188 | 135 |
| **Total** | **1,043** | **1,047** | **1,032** |

Every reverse address matched a block present at interruption. All six correctly resumed runs matched in the forward direction at all 2,090 informative blocks. All six opposite-direction controls matched in reverse at the same blocks. In the mixed runs 416,504,428 of 1,423,076,400 logical intensity values changed, yet all six central planes still agreed.

On a separate 17-plane patch, two of four blocks were reversed and the center still matched. Changing the layer step instead gave two forward and two unmatched blocks. A 28-plane PHerc0139 mixed-interpolation run gave 32 forward, 32 unmatched and zero reverse. These were deliberate reproductions. They do not imply that any public stack suffered an interrupted retry.

[Counts and example addresses](../evidence/order.json) · [Validation](VALIDATION.md) · [Workflow](../README.md)
