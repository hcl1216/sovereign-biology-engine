"""
TRACK 1a: Process Shorthouse 2022 metabolomics
- Map cell lines to DepMap IDs
- Map metabolites to names
- Find overlap with our expression + mutation data
- Harmonise metabolite names with CCLE
- Save processed data ready for training
"""
from google.colab import drive
drive.mount('/content/drive')

import os, zipfile, gc
import pandas as pd
import numpy as np

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
SHORE_DIR = f'{DRIVE_DIR}/external_metabolomics/shorthouse'
REPO = f'{SHORE_DIR}/CellLine_metabolomics_analysis-main'

# ============================================================
# 1. LOAD AND EXPLORE THE RAW DATA
# ============================================================
print('='*60)
print('1. LOADING SHORTHOUSE DATA')
print('='*60)

# Sample info (has DepMap_ID)
sample_info = pd.read_csv(f'{REPO}/ID_assignments/sample_info.csv')
print(f'Sample info: {sample_info.shape}')
print(f'Columns: {list(sample_info.columns)}')
print(f'First 3 rows:')
print(sample_info.head(3).to_string())

# Check for DepMap_ID
depmap_col = None
for c in sample_info.columns:
    if 'depmap' in c.lower() or 'ach-' in str(sample_info[c].iloc[0]).lower():
        depmap_col = c
        break
print(f'\nDepMap ID column: {depmap_col}')
if depmap_col:
    n_depmap = sample_info[depmap_col].dropna().nunique()
    print(f'Unique DepMap IDs: {n_depmap}')
    print(f'Sample IDs: {sample_info[depmap_col].dropna().head(5).tolist()}')

# Metabolomics matrix
metab_data = pd.read_csv(f'{REPO}/Pathway_ranking_score/Mean_metaboliteexpressionbycellline.csv',
                         index_col=0)
print(f'\nMetabolomics matrix: {metab_data.shape}')
print(f'Rows (metabolites): {metab_data.shape[0]}')
print(f'Columns (cell lines): {metab_data.shape[1]}')
print(f'Sample cell line names: {list(metab_data.columns[:5])}')
print(f'Sample metabolite index: {list(metab_data.index[:5])}')

# Metabolite reference table
metab_ref = pd.read_csv(f'{REPO}/ID_assignments/Metabolite_reference_table.csv')
print(f'\nMetabolite reference: {metab_ref.shape}')
print(f'Columns: {list(metab_ref.columns)}')
print(f'First 5:')
print(metab_ref.head(5).to_string())

# Name map (HMDB, PubChem, etc.)
name_map = pd.read_csv(f'{REPO}/ID_assignments/name_map.csv')
print(f'\nName map: {name_map.shape}')
print(f'Columns: {list(name_map.columns)}')
print(f'First 5:')
print(name_map.head(5).to_string())

# ============================================================
# 2. MAP CELL LINES TO DEPMAP IDS
# ============================================================
print('\n' + '='*60)
print('2. CELL LINE MAPPING')
print('='*60)

# Build cell line name → DepMap ID mapping
cl_to_depmap = {}
if depmap_col:
    for _, row in sample_info.iterrows():
        depmap_id = str(row.get(depmap_col, '')).strip()
        if not depmap_id or depmap_id == 'nan':
            continue
        # Try multiple name columns
        for name_col in ['cell_line_name', 'stripped_cell_line_name', 'CCLE_Name', 'alias']:
            if name_col in sample_info.columns:
                name = str(row.get(name_col, '')).strip()
                if name and name != 'nan':
                    cl_to_depmap[name] = depmap_id
                    cl_to_depmap[name.upper()] = depmap_id
                    cl_to_depmap[name.replace('-', '').replace(' ', '')] = depmap_id

print(f'Cell line name mappings: {len(cl_to_depmap)}')

# Map metabolomics column names to DepMap IDs
mapped_cls = {}
unmapped_cls = []
for cl_name in metab_data.columns:
    clean = cl_name.strip()
    if clean in cl_to_depmap:
        mapped_cls[cl_name] = cl_to_depmap[clean]
    elif clean.upper() in cl_to_depmap:
        mapped_cls[cl_name] = cl_to_depmap[clean.upper()]
    elif clean.replace('-','').replace(' ','') in cl_to_depmap:
        mapped_cls[cl_name] = cl_to_depmap[clean.replace('-','').replace(' ','')]
    else:
        unmapped_cls.append(cl_name)

print(f'Mapped to DepMap ID: {len(mapped_cls)}/{len(metab_data.columns)}')
print(f'Unmapped: {len(unmapped_cls)}')
if unmapped_cls[:10]:
    print(f'Sample unmapped: {unmapped_cls[:10]}')

# ============================================================
# 3. MAP METABOLITES TO NAMES
# ============================================================
print('\n' + '='*60)
print('3. METABOLITE NAME MAPPING')
print('='*60)

# Check if rows are already named or need mapping from ionIdx
sample_idx = list(metab_data.index[:10])
print(f'Row index type: {type(metab_data.index[0])}')
print(f'Sample indices: {sample_idx}')

# Check if indices are ionIdx numbers or metabolite names
if all(isinstance(x, (int, np.integer)) or str(x).isdigit() for x in metab_data.index[:10]):
    print('Indices are ionIdx — need to map to metabolite names')
    # Map using reference table
    if 'ionIdx' in metab_ref.columns:
        id_col = 'ionIdx'
    else:
        id_col = metab_ref.columns[0]

    name_col_ref = None
    for c in metab_ref.columns:
        if 'name' in c.lower() or c == 'id' or 'metabolite' in c.lower():
            name_col_ref = c
            break
    if not name_col_ref:
        name_col_ref = metab_ref.columns[-1]  # Last column often has names

    print(f'ID column: {id_col}, Name column: {name_col_ref}')
    idx_to_name = dict(zip(metab_ref[id_col].astype(str), metab_ref[name_col_ref].astype(str)))
    print(f'Mappings: {len(idx_to_name)}')
    print(f'Sample: {list(idx_to_name.items())[:5]}')
else:
    print('Indices appear to be metabolite names already')
    idx_to_name = {str(x): str(x) for x in metab_data.index}

# Get all unique metabolite names
shore_metab_names = set(idx_to_name.values()) - {'nan', ''}
print(f'\nUnique metabolite names: {len(shore_metab_names)}')
print(f'Sample names: {list(shore_metab_names)[:15]}')

# ============================================================
# 4. OVERLAP WITH OUR DATA
# ============================================================
print('\n' + '='*60)
print('4. OVERLAP ANALYSIS')
print('='*60)

# Load our expression cell line IDs
for src, dest in [('depmap_raw.zip','/content/depmap_raw'),
                  ('depmap_bcn.zip','/content/depmap_bcn'),
                  ('metabolic_engine_data.zip','/content/metabolic_engine')]:
    sp = f'{DRIVE_DIR}/{src}'
    if os.path.exists(sp) and (not os.path.exists(dest) or len(os.listdir(dest))<1):
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(sp,'r') as z: z.extractall(dest)

expr_ids = set(pd.read_csv([os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_raw')
    for f in fs if 'expression' in f.lower()][0], usecols=[0]).iloc[:,0])

# Load CCLE metabolite names
metab_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
    for f in fs if 'metabolomics' in f.lower() and f.endswith('.csv')][0]
ccle_metab = pd.read_csv(metab_path, index_col=0)
ccle_names = set(c for c in ccle_metab.columns if c not in ['DepMap_ID','CCLE_ID'])

# Mutation coverage
old_mut = pd.read_csv([os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_bcn')
    for f in fs if 'cell_line_mutations' in f.lower()][0], usecols=['model_id'], low_memory=False)
old_mut_ids = set(old_mut['model_id'].dropna().astype(str).str.strip())
new_mut_ids = set(pd.read_csv(f'{DRIVE_DIR}/OmicsSomaticMutations.csv',
    usecols=['ModelID'], low_memory=False)['ModelID'].dropna().astype(str))
all_mut_ids = old_mut_ids | new_mut_ids

shore_depmap_ids = set(mapped_cls.values())

print(f'Shorthouse cell lines with DepMap IDs: {len(shore_depmap_ids)}')
print(f'DepMap expression: {len(expr_ids)}')
print(f'DepMap mutations (old+new): {len(all_mut_ids)}')

overlap_expr = shore_depmap_ids & expr_ids
overlap_mut = shore_depmap_ids & all_mut_ids
overlap_both = shore_depmap_ids & expr_ids & all_mut_ids

print(f'\nOverlap with expression: {len(overlap_expr)}')
print(f'Overlap with mutations: {len(overlap_mut)}')
print(f'Overlap with BOTH (trainable): {len(overlap_both)}')

# Also check: how many are ALREADY in CCLE metabolomics?
ccle_metab_remapped = ccle_metab.copy()
for col in ccle_metab.columns:
    if 'depmap' in col.lower():
        ccle_depmap_ids = set(ccle_metab[col].dropna().astype(str))
        break
already_in_ccle = shore_depmap_ids & ccle_depmap_ids
new_cls = overlap_both - ccle_depmap_ids

print(f'\nAlready in CCLE metabolomics: {len(already_in_ccle)}')
print(f'NEW cell lines (not in CCLE): {len(new_cls)}')
print(f'Cell lines with BOTH datasets: {len(already_in_ccle)} (can compare/validate)')

# ============================================================
# 5. METABOLITE NAME HARMONISATION
# ============================================================
print('\n' + '='*60)
print('5. METABOLITE NAME HARMONISATION')
print('='*60)

# Simple case-insensitive matching
ccle_lower = {n.lower().strip(): n for n in ccle_names}
shore_lower = {n.lower().strip(): n for n in shore_metab_names}

exact_matches = set(ccle_lower.keys()) & set(shore_lower.keys())
print(f'CCLE metabolites: {len(ccle_names)}')
print(f'Shorthouse metabolites: {len(shore_metab_names)}')
print(f'Exact name matches (case-insensitive): {len(exact_matches)}')

if exact_matches:
    print(f'\nMatched metabolites (first 20):')
    for m in sorted(exact_matches)[:20]:
        print(f'  CCLE: {ccle_lower[m]:<35} Shorthouse: {shore_lower[m]}')

# Also try matching via HMDB IDs if available
if 'HMDB' in name_map.columns:
    shore_hmdb = dict(zip(name_map['Query'].astype(str), name_map['HMDB'].astype(str)))
    shore_hmdb = {k: v for k, v in shore_hmdb.items() if v and v != 'nan'}
    print(f'\nShorthouse metabolites with HMDB IDs: {len(shore_hmdb)}')

ccle_only = set(ccle_lower.keys()) - set(shore_lower.keys())
shore_only = set(shore_lower.keys()) - set(ccle_lower.keys())
print(f'\nCCLE-only metabolites: {len(ccle_only)}')
print(f'Shorthouse-only metabolites: {len(shore_only)}')
print(f'Combined unique metabolites: {len(ccle_only) + len(shore_only) + len(exact_matches)}')

# ============================================================
# 6. SAVE PROCESSED DATA
# ============================================================
print('\n' + '='*60)
print('6. SAVING PROCESSED DATA')
print('='*60)

# Create processed Shorthouse matrix: DepMap_ID × metabolite_name
# Transpose so rows=cell lines, columns=metabolites
metab_t = metab_data.T  # Now rows=cell lines, columns=metabolites (ionIdx)

# Rename columns using metabolite names
if idx_to_name:
    new_cols = []
    for c in metab_t.columns:
        name = idx_to_name.get(str(c), str(c))
        new_cols.append(name)
    metab_t.columns = new_cols

# Add DepMap_ID as index
depmap_indices = []
valid_rows = []
for i, cl_name in enumerate(metab_t.index):
    if cl_name in mapped_cls:
        depmap_indices.append(mapped_cls[cl_name])
        valid_rows.append(i)
    else:
        depmap_indices.append(None)

metab_t['DepMap_ID'] = depmap_indices
metab_processed = metab_t[metab_t['DepMap_ID'].notna()].copy()
metab_processed = metab_processed.set_index('DepMap_ID')

# Remove duplicate DepMap IDs (average replicates)
if metab_processed.index.duplicated().any():
    n_dup = metab_processed.index.duplicated().sum()
    print(f'Averaging {n_dup} duplicate DepMap IDs (biological replicates)')
    metab_processed = metab_processed.groupby(level=0).mean()

print(f'Processed matrix: {metab_processed.shape[0]} cell lines × {metab_processed.shape[1]} metabolites')

# Save
save_path = f'{DRIVE_DIR}/shorthouse_metabolomics_processed.csv'
metab_processed.to_csv(save_path)
print(f'Saved to: {save_path} ({os.path.getsize(save_path)/1e6:.1f} MB)')

# ============================================================
# 7. TRAINING STRATEGY SUMMARY
# ============================================================
print('\n' + '='*60)
print('TRAINING STRATEGY')
print('='*60)

print(f'''
OPTION A — Combined training (same cell lines, more metabolites):
  {len(already_in_ccle)} cell lines have BOTH CCLE (225) and Shorthouse (1,099) metabolomics
  Train on union of metabolites: ~{len(exact_matches)} shared + {len(shore_only)} Shorthouse-only
  = predict {len(exact_matches) + len(shore_only)} metabolites instead of 225

OPTION B — Expanded training (more cell lines):
  {len(new_cls)} NEW cell lines from Shorthouse (not in CCLE)
  These have expression + mutations but no CCLE metabolomics
  Train on Shorthouse metabolites only for these cell lines

OPTION C — Multi-dataset training (batch-corrected):
  Use all {len(overlap_both)} Shorthouse cell lines + all 912 CCLE cell lines
  Shared metabolites ({len(exact_matches)}) trained across both datasets
  Dataset-specific metabolites trained on their respective samples
  Requires batch correction between CCLE and Shorthouse

Current v10: 912 samples × 225 metabolites → 160/41
Expected with Shorthouse: ~{len(overlap_both) + 912 - len(already_in_ccle)} samples × ~{len(exact_matches) + len(shore_only)} metabolites
''')
