# ROI input and output

## Source CSV

Use one row per localized lesion with both views and both exposures. Use an opaque, unique `case_id` to join patches with the authorized training metadata on CRC. Use letters, digits, underscores or hyphens in the ID. Use distinct IDs for different lesions from the same exam. Preserve the case ID as text in downstream tools.

```csv
case_id,side,clock,distance_cm,size_mm,le_cc,le_mlo,des_cc,des_mlo,mask_cc,mask_mlo
```

| Field | Meaning |
|---|---|
| `side` | Breast laterality, `L` or `R` |
| `clock` | Whole clock hour from 1 through 12 |
| `distance_cm` | Nonnegative reported nipple distance in cm |
| `size_mm` | Positive lesion size in mm |
| `le_cc`, `le_mlo`, `des_cc`, `des_mlo` | Corresponding grayscale, single-frame DICOM paths |
| `mask_cc`, `mask_mlo` | MAT files containing LIBRA's `res.BreastMask` for the corresponding LE view |

Paths can be absolute or relative to the source CSV. Confirm that each LE/DES pair represents the same breast, view, orientation and pixel coordinate system. The code checks single-frame shape and equal matrix dimensions. LE supplies `PixelSpacing` in DICOM row/column order. The geometry assumes the chest wall is on image left for left breasts and image right for right breasts, as in the archived scripts. Reorient images and masks together if the source conventions differ. Supply LIBRA masks that correspond to the unflipped LE images. Masks on a downsampled grid are resized to the LE image size with nearest-neighbor interpolation.

The study cohort and its inclusion criteria must be applied upstream. The CSV can be assembled from authorized descriptor tables and an approved image inventory. Hospital and patient identifiers can stay in the separate linkage table.

## Outputs

- `patches.csv` maps `case_id` to the four relative paths `le_roi_cc`, `des_roi_cc`, `le_roi_mlo` and `des_roi_mlo`. Each exposure/view subdirectory contains 8-bit grayscale PNG files.
- `roi_geometry.csv` stores one row per case and view, with the nipple position, four rectangle corners, clipped crop bounds and `k`. Coordinates use one-based MATLAB pixel indices, with x as column and y as row. The same clipped crop bounds apply to LE and DES within a view.
- The output directory must be new. An invalid case stops the run with an error. A partial folder can contain patches written before the failure. After correcting the input, use a new destination and use only runs with a completed `patches.csv`.

For Python, use `patches.csv` for the CC/MLO paths, join the original labels and splits by the verified study key, and preserve patient membership across folds. Keep generated tables and image files in research storage.

## Classification CSV

Use one row per verified study case and supply all eight image paths. Use stable case and patient identifiers across the four experiments. Join `patches.csv` to the authorized label and fold table by `case_id`, and resolve its paths relative to the patch export before writing the classification manifest. Use the same approach to join the full images by the verified study key, breast side, exposure, and view.

```csv
case_id,patient_id,fold,label,le_full_cc,le_full_mlo,le_roi_cc,le_roi_mlo,des_full_cc,des_full_mlo,des_roi_cc,des_roi_mlo
```

- `case_id` uniquely identifies a case. `patient_id` groups all cases for a patient.
- `fold` is an existing assignment from 1 through 5. A patient must have one fold. Each held-out fold needs malignant and benign cases. The CLI preserves the supplied assignments.
- `label` is `0` for benign biopsy or `1` for malignant biopsy.
- Use images with the named representation, exposure, and view. Paths may be absolute or relative to the classification CSV. The CLI rejects shared paths across different patients or input columns and reads the CC and MLO columns in that order. The input inventory must establish the acquisition identity and orientation.
- An archived patch group can have several lesion/augmentation variants for one exam-side code. Select the intended case-to-patch mapping from study provenance before creating a classification manifest.

Each fold produces a final `model.pt` and an aggregate `metrics.json` in the selected experiment directory. The metrics include the fold, training settings, and manifest SHA-256 so five folds can be checked before summarization. Keep the manifest, per-fold records, and weights in research storage.
