"""Ingest a downloaded Kaggle crop-yield dataset and produce a production CSV

Usage examples:
  # single CSV input
  python -m src.ingest_kaggle --input /path/to/Crop_production.csv --out_dir data/processed --year 2019

  # directory input (will scan CSV files)
  python -m src.ingest_kaggle --input /path/to/kaggle-dataset-dir --out_dir data/processed

The script attempts to detect common column names used for state/district/crop/area/production/yield
and will aggregate values by district & crop. Output columns match the project's synthetic_production.csv:
  district,crop,area_ha,yield_per_ha,annual_production
"""
from pathlib import Path
import argparse
import pandas as pd
import sys
import warnings


COMMON_COLS = {
    'district': ['district', 'District', 'DISTRICT', 'distric', 'tehsil', 'block'],
    'state': ['state', 'State', 'STATE'],
    'crop': ['crop', 'Crop', 'CROP', 'Crop_Year', 'CropName'],
    'year': ['year', 'Year', 'YEAR'],
    'area': ['area', 'Area', 'AREA', 'Area (ha)', 'Area (Ha)', 'Area_Ha', 'area_ha'],
    'production': ['production', 'Production', 'PRODUCTION', 'Production (t)', 'Production_t', 'Prod'],
    'yield': ['yield', 'Yield', 'YIELD', 'Yield (kg/ha)', 'Yield_per_ha'],
}


def find_col(df_cols, candidates):
    for c in candidates:
        if c in df_cols:
            return c
    # case-insensitive fallback
    lower = {c.lower(): c for c in df_cols}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def harmonize_df(df: pd.DataFrame):
    cols = list(df.columns)
    mapped = {}
    for key, cand in COMMON_COLS.items():
        found = find_col(cols, cand)
        if found:
            mapped[key] = found

    # minimal required: district, crop and at least one of production/area/yield
    # If dataset doesn't have district but has state, use state as a proxy for district
    if 'district' not in mapped and 'state' in mapped:
        # create a district column from state values so downstream logic can proceed
        df['district'] = df[mapped['state']].astype(str)
        mapped['district'] = 'district'
        import warnings as _w
        _w.warn('Input missing district column; using State values as district proxy')

    if 'district' not in mapped or 'crop' not in mapped:
        return None, mapped

    # rename to canonical names for easier processing
    rename = {mapped[k]: k for k in mapped}
    df = df.rename(columns=rename)

    # Attempt to coerce numeric columns
    for numeric in ['area', 'production', 'yield']:
        if numeric in df.columns:
            df[numeric] = pd.to_numeric(df[numeric], errors='coerce')

    return df, mapped


def process_files(paths, year=None):
    parts = []
    for p in paths:
        try:
            df = pd.read_csv(p)
        except Exception:
            try:
                df = pd.read_csv(p, encoding='latin1')
            except Exception:
                warnings.warn(f"Could not read {p}; skipping")
                continue

        df2, mapped = harmonize_df(df)
        if df2 is None:
            warnings.warn(f"Skipping {p}: required columns not found (need district & crop)")
            continue

        if year and 'year' in df2.columns:
            df2 = df2[df2['year'].astype(str) == str(year)]

        # compute production if missing but yield and area present
        if 'production' not in df2.columns and ('yield' in df2.columns and 'area' in df2.columns):
            df2['production'] = df2['yield'] * df2['area']

        # compute yield if missing but production and area present
        if 'yield' not in df2.columns and ('production' in df2.columns and 'area' in df2.columns):
            df2['yield'] = df2['production'] / df2['area']

        # standardize names
        df2 = df2.rename(columns={
            'district': 'district',
            'crop': 'crop',
            'area': 'area_ha',
            'production': 'production',
            'yield': 'yield_per_ha',
        })

        # keep only relevant columns
        keep = ['district', 'crop', 'area_ha', 'production', 'yield_per_ha']
        use = [c for c in keep if c in df2.columns]
        df3 = df2[use].copy()

        # normalize district/crop strings
        df3['district'] = df3['district'].astype(str).str.strip()
        df3['crop'] = df3['crop'].astype(str).str.strip()

        parts.append(df3)

    if not parts:
        raise RuntimeError('No usable CSV files processed')

    all_df = pd.concat(parts, ignore_index=True)

    # fill missing numeric values with zeros where appropriate
    if 'area_ha' in all_df.columns:
        all_df['area_ha'] = pd.to_numeric(all_df['area_ha'], errors='coerce')
    if 'production' in all_df.columns:
        all_df['production'] = pd.to_numeric(all_df['production'], errors='coerce')
    if 'yield_per_ha' in all_df.columns:
        all_df['yield_per_ha'] = pd.to_numeric(all_df['yield_per_ha'], errors='coerce')

    # compute missing values where possible
    if 'production' not in all_df.columns and 'yield_per_ha' in all_df.columns and 'area_ha' in all_df.columns:
        all_df['production'] = all_df['yield_per_ha'] * all_df['area_ha']
    if 'yield_per_ha' not in all_df.columns and 'production' in all_df.columns and 'area_ha' in all_df.columns:
        all_df['yield_per_ha'] = all_df['production'] / all_df['area_ha']

    # group by district & crop
    agg = all_df.groupby(['district', 'crop'], dropna=False).agg(
        area_ha=pd.NamedAgg(column='area_ha', aggfunc='sum') if 'area_ha' in all_df.columns else pd.NamedAgg(column='production', aggfunc='sum')*0,
        annual_production=pd.NamedAgg(column='production', aggfunc='sum') if 'production' in all_df.columns else pd.NamedAgg(column='area_ha', aggfunc='sum')*0,
    ).reset_index()

    # compute yield
    agg['yield_per_ha'] = agg['annual_production'] / agg['area_ha']

    # ensure numeric
    agg['area_ha'] = agg['area_ha'].fillna(0).astype(float)
    agg['annual_production'] = agg['annual_production'].fillna(0).astype(float)
    agg['yield_per_ha'] = agg['yield_per_ha'].replace([float('inf'), float('-inf')], 0).fillna(0).astype(float)

    return agg


def main():
    p = argparse.ArgumentParser(description='Ingest Kaggle crop-yield dataset into project production CSV')
    p.add_argument('--input', '-i', required=True, help='CSV file or directory containing CSV files from Kaggle download')
    p.add_argument('--out_dir', '-o', default='data/processed', help='Output directory for processed CSV')
    p.add_argument('--out_file', default='kaggle_production.csv', help='Output filename (in out_dir)')
    p.add_argument('--year', type=int, help='Optional: filter to a specific year if dataset includes year column')
    args = p.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        print('Input path does not exist:', inp)
        sys.exit(2)

    if inp.is_dir():
        csvs = list(inp.glob('**/*.csv'))
    else:
        csvs = [inp]

    if not csvs:
        print('No CSV files found under', inp)
        sys.exit(2)

    agg = process_files(csvs, year=args.year)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_file
    agg.to_csv(out_path, index=False)
    print('Wrote:', out_path)


if __name__ == '__main__':
    main()
