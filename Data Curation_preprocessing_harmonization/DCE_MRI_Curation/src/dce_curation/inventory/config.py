"""Configuration constants for DCE MRI series identification."""

DICOM_FIELDS = {
    # Identifiers / bookkeeping
    "AccessionNumber": "accession_number",
    "PatientID": "patient_id",
    "StudyInstanceUID": "study_instance_uid",
    "SeriesInstanceUID": "series_instance_uid",
    "SeriesNumber": "series_number",
    "SOPClassUID": "sop_class_uid",
    "Modality": "modality",

    # Text / timing
    "StudyDate": "study_date",
    "SeriesDate": "series_date",
    "SeriesTime": "series_time",
    "AcquisitionTime": "acquisition_time",
    "StudyDescription": "study_description",
    "SeriesDescription": "series_description",
    "ProtocolName": "protocol_name",
    "SequenceName": "sequence_name",

    # Scanner
    "Manufacturer": "manufacturer",
    "ManufacturerModelName": "manufacturer_model_name",
    "MagneticFieldStrength": "magnetic_field_strength",
    "SoftwareVersions": "software_versions",

    # MR acquisition
    "MRAcquisitionType": "mr_acquisition_type",
    "ScanningSequence": "scanning_sequence",
    "SequenceVariant": "sequence_variant",
    "ScanOptions": "scan_options",
    "RepetitionTime": "repetition_time",
    "EchoTime": "echo_time",
    "InversionTime": "inversion_time",
    "FlipAngle": "flip_angle",
    "EchoTrainLength": "echo_train_length",

    # Geometry
    "SliceThickness": "slice_thickness",
    "SpacingBetweenSlices": "spacing_between_slices",
    "PixelSpacing": "pixel_spacing",
    "Rows": "rows",
    "Columns": "columns",
    "ImageOrientationPatient": "image_orientation_patient",

    # Dynamic / temporal
    "ImagesInAcquisition": "images_in_acquisition",
    "TemporalPositionIdentifier": "temporal_position_identifier",
    "NumberOfTemporalPositions": "number_of_temporal_positions",
    "AcquisitionNumber": "acquisition_number",

    # Image derivation / contrast
    "ImageType": "image_type",
    "DerivationDescription": "derivation_description",
    "ContrastBolusAgent": "contrast_bolus_agent",
}

# Technical fields passed to the local LLM. Direct identifiers, UIDs, dates,
# and file paths are intentionally not included because they do not help the task.
LLM_FIELDS = [
    "series_number",
    "series_description",
    "protocol_name",
    "sequence_name",
    "study_description",
    "manufacturer",
    "manufacturer_model_name",
    "magnetic_field_strength",
    "mr_acquisition_type",
    "scanning_sequence",
    "sequence_variant",
    "scan_options",
    "repetition_time",
    "echo_time",
    "inversion_time",
    "flip_angle",
    "echo_train_length",
    "slice_thickness",
    "spacing_between_slices",
    "pixel_spacing",
    "rows",
    "columns",
    "image_orientation_patient",
    "images_in_acquisition",
    "temporal_position_identifier",
    "number_of_temporal_positions",
    "acquisition_number",
    "image_type",
    "derivation_description",
    "contrast_bolus_agent",
    # Current local counts are the source of truth for selection.  Old verify snapshot
    # counts (num_found/num_missing/num_dicom_verify) are intentionally not sent to Qwen.
    "num_dicom_actual",
    "num_dicom_effective",
    "num_expected",
    "data_quality_status",
    "local_expected_count_status",
]

# Direct identifiers omitted from optional full-header JSON exports.
PHI_KEYWORDS = {
    "PatientName", "PatientID", "IssuerOfPatientID", "PatientBirthDate",
    "PatientBirthTime", "PatientSex", "PatientAddress", "PatientTelephoneNumbers",
    "OtherPatientIDs", "OtherPatientNames", "AccessionNumber",
    "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName",
    "InstitutionAddress", "StudyID",
}

BINARY_VRS = {"OB", "OW", "OF", "OD", "OL", "OV", "UN"}

# Transparent baseline only; it is not used as ground truth.
# v4.2 separates explicit DCE/multiphase evidence from vendor sequence-family hints.
# VIBRANT/VIBE/THRIVE/TWIST/DISCO can occur in a single pre/post volume and therefore
# must not, by themselves, justify automatic DCE acceptance.
POSITIVE_DYNAMIC_TERMS = (
    "dynamic", " dyn", "dyn ", "dce",
)
VENDOR_DCE_SEQUENCE_TERMS = (
    "vibrant", "disco", "vibe", "twist", "thrive", "dynaviews",
)
NEGATIVE_TERMS = (
    "subtraction", "sub_", " sub ", "mip", "maximum intensity", "dwi", "diffusion",
    "adc", "t2", "stir", "localizer", "locator", "scout", "survey", "screen save",
    "reformat", "mpr", "cad", "sag ", "sagittal", "cor ", "coronal",
)
