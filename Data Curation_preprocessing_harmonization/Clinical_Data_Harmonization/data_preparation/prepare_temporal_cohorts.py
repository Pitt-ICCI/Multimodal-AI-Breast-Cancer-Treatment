"""Merge the shared columns of already curated Main and Pilot cohort files."""
import argparse
import pandas as pd
from pathlib import Path
from utils.data_io_utils import load_table, workbook_output

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--main', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.main.resolve() == args.pilot.resolve():
        p.error('Main and Pilot inputs must differ.')
    output = workbook_output(args.output, args.main, args.pilot)
    pilot = load_table(args.pilot)
    main = load_table(args.main)
    common_cols = sorted(set(pilot.columns) & set(main.columns))
    if not common_cols:
        raise ValueError('No shared columns.')
    if pilot.empty or main.empty:
        raise ValueError('Both cohorts must contain records.')
    for df, label in [(pilot, 'pilot'), (main, 'main')]:
        for key in ('cohort', 'source_file'):
            if key in df and not df[key].astype(str).str.strip().str.lower().eq(label).all():
                raise ValueError('Existing cohort labels conflict with ' + label)
    pilot_common = pilot[common_cols].copy()
    main_common = main[common_cols].copy()
    pilot_common['cohort'] = 'pilot'
    main_common['cohort'] = 'main'
    df = pd.concat([pilot_common, main_common], ignore_index=True)
    df.to_excel(output, index=False)
    print(df['cohort'].value_counts())

if __name__ == '__main__':
    main()
