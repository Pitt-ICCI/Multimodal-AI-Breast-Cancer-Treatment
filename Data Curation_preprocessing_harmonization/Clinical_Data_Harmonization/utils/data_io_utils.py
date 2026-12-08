"""Shared path validation for clinical files. Never overwrite inputs or existing outputs."""
from pathlib import Path
import pandas as pd

PROTECTED = {"studyid", "studyid/vonda_sassigneddeidentifiednumber", "vonda_sassigneddeidentifiednumber", "subjectid", "patientid", "sequencenumber", "facilityid", "cohort", "source_file", "event", "time_days", "date1strecurrence", "type1strecurrence", "type1strecurrence_desc", "vitalstatus_desc", "cancerstatus", "cancerstatus_desc", "dateoflastcontact", "recurrence_date", "recurrence_type", "recurrence_site"}

def is_protected(name):
    return str(name).strip().lower() in PROTECTED

def load_table(path):
    path = Path(path)
    if path.suffix.lower() == '.xlsx':
        df = pd.read_excel(path, engine='openpyxl')
    elif path.suffix.lower() == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError('Use .xlsx or .csv input.')
    df.columns = df.columns.astype(str).str.strip()
    if df.columns.duplicated().any():
        raise ValueError('Duplicate column names after trimming.')
    return df

def new_output(path, *inputs):
    path = Path(path)
    if any(path.resolve() == Path(p).resolve() for p in inputs):
        raise ValueError('Output must not overwrite an input.')
    if path.exists():
        raise FileExistsError('Output already exists; choose a new path: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

def workbook_output(path, *inputs):
    if Path(path).suffix.lower() != '.xlsx':
        raise ValueError('Output must be .xlsx.')
    return new_output(path, *inputs)

def input_output_args(description):
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    return p.parse_args()
