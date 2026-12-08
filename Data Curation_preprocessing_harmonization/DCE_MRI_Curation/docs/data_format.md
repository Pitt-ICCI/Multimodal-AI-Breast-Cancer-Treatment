# Data and keys

All input paths are supplied by the caller. Use absolute physical paths in CSVs, even when a curated key is relative or points to an earlier layout. Preserve UIDs as text. One run represents one cohort namespace. For example, the following fabricated record points to a file at its current physical location.

| FilePath | CurrentFilePath | StudyInstanceUID | SeriesInstanceUID | SOPInstanceUID | AcquisitionNumber |
| --- | --- | --- | --- | --- | --- |
| old/record-0001.dcm | /data/example/instance-1.dcm | 2.25.101 | 2.25.201 | 2.25.1001 | 1 |

## Inventory and aliases

The generic inventory groups readable classic MR objects by StudyInstanceUID and SeriesInstanceUID. It emits instance and series CSVs, a metadata audit, and exact per-series physical file lists used by the Stage 1 profilers. It traverses nested folders in sorted order, keeps the first path for each SOPInstanceUID within a logical series, and counts physical and logical items separately. Missing study or series UIDs and unsupported MR storage are counted in the audit. Records with missing SOPInstanceUID retain their path identity and are counted separately. The external raw inventory supplies no independent expected count, so local completeness is recorded as unverified. Spatial and temporal checks can still flag incomplete phase evidence.

The legacy series schema uses `study_instance_uid`, `series_instance_uid`, `session`, `exam_key`, `dicom_folder`, `num_dicom_actual`, `num_dicom_effective`, `data_status`, and `data_quality_status`. Technical fields include `series_description`, `protocol_name`, `image_type`, `image_orientation_patient`, acquisition fields and sampled `images_in_acquisition`. The generic table also includes `num_dicom_physical` and `instance_path_list`. Keep path-list files with the table and keep those references resolvable.

An external Stage 2 CSV requires `FilePath`, `StudyInstanceUID`, and `SeriesInstanceUID`. Supply `SOPInstanceUID`, `AcquisitionNumber`, `SeriesTime`, `SeriesNumber`, `ImagesInAcquisition`, descriptors and spacing where available. The generic CSV captures the header parser's input fields, including `TemporalPositionIdentifier`, `NumberOfTemporalPositions`, `ImagePositionPatient`, `SliceLocation`, `InstanceNumber`, `AcquisitionTime`, `ContentTime`, and `InstanceCreationTime`. The legacy parser reads the physical files for the header fallbacks so physical paths must remain accessible. Identifiers and DICOM times are read as strings to preserve precision and leading zeroes.

Use `CurrentFilePath` in the inventory or pass an alias CSV with exact columns `FilePath,CurrentFilePath`. Alias maps must be one-to-one and keys must match exactly. Unmapped rows use the inventory's current path or the original key. Alternatively, use `--path-roots /old/root /current/root` for a directory-prefix relocation. Alias resolution preserves the curated key verbatim. Duplicate selected keys and physical path collisions are errors. An absent selected series or missing local physical record causes examination review. Missing-local-file rows stay in the export with blank phases. For legacy UPMC only, the explicit `--upmc-shortened-series-uids` option restores shortened decimal series UIDs using the historical tolerance and ambiguity checks. Keep the original curated path as the CSV key. In this legacy mode, the curated StudyInstanceUID may also differ from the source Study UID. The exact restored source SeriesInstanceUID identifies the selected series, and the export preserves the curated StudyInstanceUID for downstream joins.

For a path-corrected legacy inventory, `--inventory-key OriginalFilePath` selects the exact historical keys. Without an explicit alias map or root relocation, the snapshot's `CurrentFilePath` takes precedence when populated and its `FilePath` supplies the physical path otherwise. The exported `FilePath` contains the chosen historical key, including any whitespace.

## Stage 1 outputs

`final/dce_results.csv` retains legacy display columns, adds `ExamKey`, `StudyInstanceUID`, and `Inference status`, and stores selected UIDs as a semicolon-delimited string. `Final status` is `Automatic`, `Manual review`, or `Failed execution`. Failed inference is also captured in `failed_exams.csv`. The legacy `Final Phase Count` column is the Stage 1 expected phase count. The corresponding `selected_series_phase_profiles.csv` provides component counts, group indices, and selected physical copy details. Stage 2 checks that profiles and selected UID sets agree. The audit tables preserve the historical selection, rationale, and header evidence, including legacy outputs preceding the final inference status check.

Legacy workbooks use the `Final Results` and `Phase Details` sheets. They carry case-sensitive legacy column names such as `Target Type`, `Final Series Phase Count`, and `Group Index`. Use `--final-xlsx` for these inputs.

## Stage 2 outputs

The legacy `DCE_Phase_Number` field and the `DCE Phase Number` alias contain nullable integers. A blank field represents a null label. The companion text is `PRE`, `POST_1`, and so forth for labeled records. `DCE_Exam_Expected_Phases` is the supplied Stage 1 count. `DCE_Effective_Expected_Phases` contains the count used by QC after the historical header override where applicable. `ObservedPhaseCount` and `ObservedAssignedPhases` in exam QC are calculated from the assigned labels. The latter is a semicolon-delimited list of observed phase indices. Exams can retain valid labels alongside unresolved rows and still have a `REVIEW` status. `series_qc.csv`, `missing_series.csv`, `excluded_exams.csv` and `summary.json` give reconciliation and coverage details.
