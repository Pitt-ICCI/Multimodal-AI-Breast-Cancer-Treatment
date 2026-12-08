"""Command-line interface for breast DCE-MRI curation."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path

import yaml

PROFILES = ("generic", "mdacc", "duke", "upmc")


def build_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("inventory", "stage1", "stage2", "run"):
        command = commands.add_parser(name)
        command.add_argument("--profile", choices=PROFILES)
        command.add_argument("--config", type=Path)
        command.add_argument("--output-dir", required=True, type=Path)
        if name in ("inventory", "stage1", "run"):
            command.add_argument("--dicom-root", type=Path, required=name == "inventory")
        if name != "inventory":
            command.add_argument("--workers", type=int)
        if name in ("stage1", "run"):
            command.add_argument("--verify-csv", type=Path)
            command.add_argument("--series-metadata", type=Path)
            command.add_argument("--device", choices=("auto", "cuda", "cpu"))
            inference = command.add_mutually_exclusive_group(required=True)
            inference.add_argument("--model-path", type=Path)
            inference.add_argument("--replay", type=Path, help="Replay caller-supplied, request-bound response text")
        if name in ("stage2", "run"):
            command.add_argument("--inventory", type=Path, required=name == "stage2")
            path_map = command.add_mutually_exclusive_group()
            path_map.add_argument("--path-alias-map", type=Path)
            path_map.add_argument("--path-roots", nargs=2, metavar=("OLD", "CURRENT"))
            command.add_argument("--inventory-key", default="FilePath", choices=("FilePath", "OriginalFilePath"),
                                 help="Column whose exact values become the exported FilePath keys")
            command.add_argument("--upmc-shortened-series-uids", action="store_true")
            command.add_argument("--chunksize", type=int, default=500_000)
        if name == "stage2":
            selection = command.add_mutually_exclusive_group(required=True)
            selection.add_argument("--selection", type=Path)
            selection.add_argument("--final-xlsx", type=Path, nargs="+")
            command.add_argument("--series-profiles", type=Path)
    return cli


def main(argv=None):
    cli = build_parser()
    args = cli.parse_args(argv)
    config = files("dce_curation.configs").joinpath(f"{args.profile or 'generic'}.yaml")
    config = args.config or config
    try:
        options = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        cli.error(f"Cannot read configuration ({type(exc).__name__})")
    if not isinstance(options, dict) or set(options) - {"profile", "workers", "device"}:
        cli.error("Config accepts profile, workers, and device")
    profile = args.profile or options.get("profile", "generic")
    workers = getattr(args, "workers", None)
    workers = options.get("workers", 4) if workers is None else workers
    device = getattr(args, "device", None) or options.get("device", "cuda")
    if profile not in PROFILES or type(workers) is not int or workers < 1 or device not in ("auto", "cuda", "cpu"):
        cli.error("Invalid profile, worker count or device")
    root = getattr(args, "dicom_root", None)
    if root:
        root = root.resolve()
        if not root.is_dir():
            cli.error("DICOM root must be an existing directory")
    if args.command in ("run", "stage1"):
        if not (root or args.series_metadata):
            cli.error("Stage 1 requires --dicom-root or --series-metadata")
        if profile == "mdacc" and not args.series_metadata and not args.verify_csv:
            cli.error("MDACC raw extraction requires --verify-csv")
        if args.model_path and not args.model_path.is_dir():
            cli.error("The local model directory does not exist")
        if args.command == "run" and not (root or args.inventory):
            cli.error("Full execution requires a raw DICOM root or a per-DICOM inventory")
    if args.command == "stage2" and args.selection and not args.series_profiles:
        cli.error("--selection requires --series-profiles from the same Stage 1 run")
    if getattr(args, "upmc_shortened_series_uids", False) and profile != "upmc":
        cli.error("Legacy shortened SeriesInstanceUID recovery requires the UPMC profile")
    if getattr(args, "chunksize", 1) < 1:
        cli.error("Chunk size must be positive")
    for field in ("verify_csv", "series_metadata", "replay", "inventory", "path_alias_map",
                  "selection", "series_profiles"):
        value = getattr(args, field, None)
        if isinstance(value, Path) and not value.is_file():
            cli.error(f"{field.replace('_', '-')} must reference an existing file")
    if any(not path.is_file() for path in (getattr(args, "final_xlsx", None) or [])):
        cli.error("Each workbook must reference an existing file")

    output = args.output_dir.resolve()
    if root and output.is_relative_to(root):
        cli.error("Output must be outside the DICOM input tree")
    try:
        output.mkdir(mode=0o700, parents=True, exist_ok=False)
    except FileExistsError:
        cli.error("Output already exists. Choose a new run directory.")

    # Historical diagnostic output can contain case identifiers. Keep it within the local run.
    with (output / "execution.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            _execute(args, output, root, profile, workers, device)
        except Exception as exc:
            import traceback
            traceback.print_exc(file=log)
            failure = type(exc).__name__
        else:
            failure = None
    if failure:
        cli.exit(1, f"Run failed ({failure}). Details are in the run's private execution.log.\n")
    print(f"{args.command} completed. Results are in {output}.")


def _execute(args, output, root, profile, workers, device):
    from dce_curation.inventory.instances import scan
    from dce_curation.stage1.run import run_stage1
    from dce_curation.stage2.run import run_stage2

    if args.command == "inventory":
        scan(root, output, build_series=True)
        return

    selection, series_profiles = getattr(args, "selection", None), getattr(args, "series_profiles", None)
    if args.command in ("stage1", "run"):
        stage1 = output / "stage1" if args.command == "run" else output
        stage1.mkdir(exist_ok=True)
        selection, series_profiles = run_stage1(
            stage1, profile=profile, root=root, verify=args.verify_csv, series_metadata=args.series_metadata,
            workers=workers, model_path=args.model_path, device=device, replay_path=args.replay
        )
        if args.command == "stage1":
            return

    stage2 = output / "stage2" if args.command == "run" else output
    stage2.mkdir(exist_ok=True)
    inventory = args.inventory
    if inventory is None:
        created = stage1 / "01_metadata" / "instance_metadata.csv"
        if not created.exists():
            tables = output / "inventory"
            tables.mkdir()
            scan(root, tables)
            created = tables / "instance_metadata.csv"
        inventory = created
    run_stage2(stage2, inventory, workers=workers, selection=selection, series_profiles=series_profiles,
               workbooks=getattr(args, "final_xlsx", None), alias_path=args.path_alias_map,
               path_roots=args.path_roots, shortened_uid=args.upmc_shortened_series_uids, chunksize=args.chunksize,
               inventory_key=args.inventory_key)


if __name__ == "__main__":
    main()
