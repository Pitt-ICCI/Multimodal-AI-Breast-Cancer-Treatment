"""Execute the historical Stage 1 steps in their recorded order."""
from __future__ import annotations

import json
import hashlib
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
import sys

import pandas as pd

from dce_curation.inventory.csv_utils import read_csv_preserve_ids
from dce_curation.inventory.instances import scan
from dce_curation.inventory.metadata_extraction import extract_metadata, save_tables
from dce_curation.stage1.qwen import PROMPT_VERSION, SYSTEM_PROMPT, run_selection

LAYOUTS = {"generic": "generic", "mdacc": "mdacc_xnat", "duke": "duke", "upmc": "upmc_recursive"}


def run_stage1(output, *, profile, root, verify, series_metadata, workers, model_path,
               device, replay_path):
    layout = LAYOUTS[profile]
    logs = output / "logs"
    logs.mkdir()
    metadata_dir = output / "01_metadata"
    metadata_dir.mkdir()
    if series_metadata:
        metadata = series_metadata
    else:
        metadata = metadata_dir / "series_metadata.csv"
        if profile == "generic":
            scan(root, metadata_dir, build_series=True)
        else:
            tables = extract_metadata(root, verify_csv=verify, workers=workers, dataset_layout=layout)
            save_tables(*tables, metadata_dir, write_excel=False)

    meta = read_csv_preserve_ids(metadata, low_memory=False)
    required = {"session", "study_instance_uid", "series_instance_uid", "dicom_folder",
                "modality", "data_status", "data_quality_status", "num_dicom_effective"}
    if not required.issubset(meta.columns) or meta.empty:
        raise ValueError("Series metadata is empty or missing fields required by Stage 1")
    valid = meta.loc[meta["study_instance_uid"].ne("") & meta["series_instance_uid"].ne("")]
    if valid.groupby("series_instance_uid")["study_instance_uid"].nunique().gt(1).any():
        raise ValueError("A SeriesInstanceUID appears under multiple StudyInstanceUID values in this cohort")
    source_layout = meta.get("source_layout", pd.Series(dtype=str))
    if set(source_layout.dropna()) - {layout}:
        raise ValueError("Series metadata source_layout disagrees with the selected profile")

    def step(name, **options):
        argv = []
        if profile == "mdacc" and name in {"resolve_temporal_cases", "validate_temporal_resolution", "finalize_orientation"}:
            argv.append("--mdacc-direct-sagittal")
        for key, value in options.items():
            argv.extend([f"--{key.replace('_', '-')}", str(value)])
        with (logs / f"{name}.log").open("x", encoding="utf-8") as log:
            try:
                with redirect_stdout(log), redirect_stderr(log):
                    import_module(f"dce_curation.stage1.steps.{name}").main(argv)
            except (Exception, SystemExit):
                import traceback
                traceback.print_exc(file=log)
                raise RuntimeError(f"Stage 1 step {name} failed. See the run's private logs directory.")

    initial = output / "02_initial_llm_selection"
    predictions, initial_csv = run_selection(
        metadata, initial, provider="local", model_path=model_path, device=device, replay_path=replay_path
    )
    guards = output / "03_deterministic_guardrails"
    guard_csv = guards / "dce_predictions_local_v42.csv"
    step("apply_deterministic_guardrails", metadata_csv=metadata, predictions_csv=initial_csv, out_dir=guards)
    step("validate_guardrails", predictions_csv=guard_csv, metadata_csv=metadata)
    temporal = output / "04_temporal_header_profiles"
    temporal_csv = temporal / "temporal_profiles_v43.csv"
    step("profile_temporal_headers", metadata_csv=metadata, manual_csv=guards / "manual_review_cases_v42.csv",
         out_dir=temporal)
    templates = output / "05_temporal_resolution" / "templates"
    step("build_protocol_templates", metadata_csv=metadata, automatic_csv=guards / "automatic_selection_cases_v42.csv",
         out_dir=templates)
    recovered = output / "05_temporal_resolution" / "predictions"
    recovered_csv = recovered / "dce_predictions_local_v43.csv"
    step("resolve_temporal_cases", metadata_csv=metadata, v42_predictions=guard_csv,
         profiles_csv=temporal_csv, templates_csv=templates / "protocol_templates_v43.csv", out_dir=recovered)
    step("validate_temporal_resolution", metadata_csv=metadata, predictions_csv=recovered_csv,
         profiles_csv=temporal_csv)
    groups = output / "06_group_resolution"
    groups_csv = groups / "dce_predictions_local_v44.csv"
    step("resolve_dixon_and_phase_groups", metadata_csv=metadata, v43_predictions=recovered_csv,
         profiles_csv=temporal_csv, out_dir=groups)
    step("validate_group_resolution", metadata_csv=metadata, profiles_csv=temporal_csv,
         v43_predictions=recovered_csv, v44_predictions=groups_csv)
    orientation = output / "07_orientation_finalization"
    orientation_csv = orientation / "dce_predictions_local_v45.csv"
    step("finalize_orientation", metadata_csv=metadata, v44_predictions=groups_csv,
         profiles_csv=temporal_csv, out_dir=orientation)
    step("validate_orientation", v44_predictions=groups_csv, v45_predictions=orientation_csv,
         profiles_csv=temporal_csv)
    phase = output / "08_phase_characterization"
    step("characterize_phases", predictions_csv=orientation_csv, metadata_csv=metadata, out_dir=phase, workers=workers)
    step("validate_phase_characterization", predictions_csv=orientation_csv, out_dir=phase)
    final = output / "final"
    step("summarize_final", metadata_csv=metadata, predictions_csv=orientation_csv, phase_dir=phase,
         final_dir=final, dataset_name=profile, dataset_layout=layout)

    path = final / "dce_results.csv"
    export = pd.read_csv(path, dtype=str, keep_default_na=False)
    audit = read_csv_preserve_ids(final / "dce_results_full_audit.csv", low_memory=False)
    inference = predictions.set_index("exam_key")["inference_status"]
    export.insert(0, "ExamKey", audit["exam_key"])
    export.insert(1, "StudyInstanceUID", audit["study_instance_uid_local"])
    export["Inference status"] = audit["exam_key"].map(inference)
    failures = export["Inference status"].eq("FAILED")
    export.loc[failures, "Final status"] = "Failed execution"
    export.to_csv(path, index=False)
    export.loc[failures].to_csv(final / "failed_exams.csv", index=False)
    export.loc[export["Final status"].eq("Manual review")].to_csv(final / "manual_review_cases.csv", index=False)
    model_files = ("config.json", "generation_config.json", "tokenizer_config.json",
                   "model.safetensors.index.json")
    model_hashes = {name: hashlib.sha256((model_path / name).read_bytes()).hexdigest()
                    for name in model_files if model_path and (model_path / name).is_file()}
    (output / "run_manifest.json").write_text(json.dumps({
        "profile": profile, "layout": layout, "python": sys.version, "workers": workers,
        "prompt_version": PROMPT_VERSION,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "inference_mode": "response_replay" if replay_path else "local",
        "replay_sha256": hashlib.sha256(replay_path.read_bytes()).hexdigest() if replay_path else None,
        "local_model_file_hashes": model_hashes,
        "device": device, "model_path": str(model_path) if model_path else None,
        "series_metadata": str(metadata), "selection_failures": int(failures.sum()),
        "final_status_counts": {str(k): int(v) for k, v in export["Final status"].value_counts().items()},
    }, indent=2) + "\n")
    return path, final / "selected_series_phase_profiles.csv"
