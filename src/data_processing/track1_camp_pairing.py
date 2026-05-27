"""
CAMP expression-metabolomics pairing + combined training data preparation
Uses MasterMapping to correctly pair samples across datasets
"""
from google.colab import drive
drive.mount('/content/drive')

import os, zipfile, gc
import pandas as pd
import numpy as np

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
CAMP_DIR = f'{DRIVE_DIR}/external_metabolomics/camp/pancancer_metabolomics/data'
OUT_DIR = f'{DRIVE_DIR}/external_metabolomics/processed'
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. LOAD MASTER MAPPING
# ============================================================
print('='*60)
print('1. MASTER MAPPING')
print('='*60)

master = pd.read_csv(f'{CAMP_DIR}/MasterMapping_MetImmune_03_16_2022_release.csv')
print(f'Master mapping: {master.shape[0]} samples')
print(f'Columns: {list(master.columns)}')
print(f'\nDatasets: {master["Dataset"].value_counts().to_dict()}')
print(f'\nTissue types: {master["Histology"].value_counts().to_dict()}')
print(f'\nTumor/Normal: {master["TN"].value_counts().to_dict()}')

# ============================================================
# 2. LIST ALL EXPRESSION FILES
# ============================================================
print('\n' + '='*60)
print('2. AVAILABLE EXPRESSION FILES')
print('='*60)

trans_dir = f'{CAMP_DIR}/transcriptomics_processed'
expr_files = {}
for f in sorted(os.listdir(trans_dir)):
    if not f.endswith('.csv'): continue
    fp = os.path.join(trans_dir, f)
    size = os.path.getsize(fp) / 1e6
    # Quick peek at shape
    peek = pd.read_csv(fp, index_col=0, nrows=0)
    n_samples = len(peek.columns)
    expr_files[f] = {'path': fp, 'n_samples': n_samples, 'size_mb': size}
    print(f'  {f:<65} {n_samples:>4} samples ({size:.1f} MB)')

# ============================================================
# 3. PAIR EACH DATASET — metabolomics + expression
# ============================================================
print('\n' + '='*60)
print('3. PAIRING METABOLOMICS + EXPRESSION')
print('='*60)

# Group master mapping by dataset
datasets_paired = {}

for dataset_name, group in master.groupby('Dataset'):
    n_samples = len(group)
    metab_file = group['MetabFile'].iloc[0]
    rna_file = group['RNAFile'].iloc[0] if 'RNAFile' in group.columns else None
    
    # Get metabolomics
    metab_path = f'{CAMP_DIR}/metabolomics_processed/{metab_file}'
    has_metab = os.path.exists(metab_path)
    
    # Get expression — match from master mapping
    has_expr = False
    expr_path = None
    if rna_file and isinstance(rna_file, str) and rna_file != 'nan':
        expr_path_candidate = f'{trans_dir}/{rna_file}'
        if os.path.exists(expr_path_candidate):
            has_expr = True
            expr_path = expr_path_candidate
        else:
            # Try partial match
            for ef in expr_files:
                if rna_file.replace('.csv','') in ef:
                    has_expr = True
                    expr_path = expr_files[ef]['path']
                    break
    
    # Count paired samples
    n_paired = 0
    metab_ids = set()
    expr_ids = set()
    
    if has_metab:
        try:
            mdf = pd.read_excel(metab_path, index_col=0, nrows=0)
            metab_ids = set(str(c) for c in mdf.columns)
        except:
            pass
    
    if has_expr and expr_path:
        try:
            edf = pd.read_csv(expr_path, index_col=0, nrows=0)
            expr_ids = set(str(c) for c in edf.columns)
        except:
            pass
    
    # Try to match via master mapping
    metab_col = group['MetabID'].astype(str).tolist() if 'MetabID' in group.columns else []
    rna_col = group['RNAID'].astype(str).tolist() if 'RNAID' in group.columns else []
    
    # Check how many master mapping samples have both metab and expr IDs
    paired_rows = []
    for _, row in group.iterrows():
        mid = str(row.get('MetabID', '')).strip()
        rid = str(row.get('RNAID', '')).strip()
        if mid and mid != 'nan' and rid and rid != 'nan':
            # Check if metab ID is in metabolomics columns and RNA ID is in expression columns
            if (mid in metab_ids or not metab_ids) and (rid in expr_ids or not expr_ids):
                paired_rows.append(row)
    
    n_paired = len(paired_rows)
    
    datasets_paired[dataset_name] = {
        'n_total': n_samples,
        'n_paired': n_paired,
        'has_metab': has_metab,
        'has_expr': has_expr,
        'metab_file': metab_file,
        'expr_path': expr_path,
        'rna_file': rna_file,
        'n_metab_samples': len(metab_ids),
        'n_expr_samples': len(expr_ids),
        'histology': group['Histology'].iloc[0] if 'Histology' in group.columns else 'unknown',
    }
    
    status = '✓' if (has_metab and has_expr) else '✗'
    print(f'  {status} {dataset_name:<20} {group["Histology"].iloc[0]:<12} '
          f'metab: {len(metab_ids):>4} | expr: {len(expr_ids):>4} | '
          f'paired: {n_paired:>4} | expr_file: {rna_file}')

# ============================================================
# 4. LOAD AND PAIR USABLE DATASETS
# ============================================================
print('\n' + '='*60)
print('4. LOADING PAIRED DATA')
print('='*60)

# Load CCLE metabolite names for the 79 shared metabolites
for src, dest in [('metabolic_engine_data.zip','/content/metabolic_engine')]:
    sp = f'{DRIVE_DIR}/{src}'
    if os.path.exists(sp) and (not os.path.exists(dest) or len(os.listdir(dest))<1):
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(sp,'r') as z: z.extractall(dest)

metab_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
    for f in fs if 'metabolomics' in f.lower() and f.endswith('.csv')][0]
ccle_metab = pd.read_csv(metab_path, index_col=0)
ccle_names = set(c for c in ccle_metab.columns if c not in ['DepMap_ID','CCLE_ID']
                 and pd.to_numeric(ccle_metab[c], errors='coerce').notna().sum() > 0)
ccle_lower = {n.lower().strip(): n for n in ccle_names}

total_paired = 0
camp_combined_metab = []
camp_combined_expr = []
camp_combined_meta = []

for dataset_name, info in datasets_paired.items():
    if not info['has_metab'] or not info['has_expr'] or not info['expr_path']:
        continue
    
    try:
        # Load metabolomics (rows=metabolites, cols=samples) → transpose
        mdf = pd.read_excel(f'{CAMP_DIR}/metabolomics_processed/{info["metab_file"]}', index_col=0)
        mdf_t = mdf.T  # Now rows=samples, cols=metabolites
        
        # Load expression (rows=genes, cols=samples) → transpose
        edf = pd.read_csv(info['expr_path'], index_col=0)
        edf_t = edf.T  # Now rows=samples, cols=genes
        
        # Match samples via master mapping
        ds_group = master[master['Dataset'] == dataset_name]
        
        paired_metab_rows = []
        paired_expr_rows = []
        paired_meta_rows = []
        
        for _, row in ds_group.iterrows():
            mid = str(row.get('MetabID', '')).strip()
            rid = str(row.get('RNAID', '')).strip()
            tn = str(row.get('TN', '')).strip()
            hist = str(row.get('Histology', '')).strip()
            
            if mid == 'nan' or rid == 'nan': continue
            
            # Find metab sample
            metab_match = None
            if mid in mdf_t.index:
                metab_match = mid
            else:
                for idx in mdf_t.index:
                    if mid in str(idx):
                        metab_match = idx; break
            
            # Find expr sample
            expr_match = None
            if rid in edf_t.index:
                expr_match = rid
            else:
                for idx in edf_t.index:
                    if rid in str(idx):
                        expr_match = idx; break
            
            if metab_match and expr_match:
                paired_metab_rows.append(mdf_t.loc[metab_match])
                paired_expr_rows.append(edf_t.loc[expr_match])
                paired_meta_rows.append({
                    'dataset': dataset_name,
                    'histology': hist,
                    'tumor_normal': tn,
                    'sample_id': str(row.get('CommonID', mid)),
                })
        
        n = len(paired_metab_rows)
        if n > 0:
            # Find shared metabolites with CCLE
            camp_metab_names = set(str(c).lower().strip() for c in mdf_t.columns)
            shared = camp_metab_names & set(ccle_lower.keys())
            
            print(f'  {dataset_name:<20} {n:>4} paired samples, {len(shared):>3} shared metabolites with CCLE')
            
            camp_combined_metab.extend(paired_metab_rows)
            camp_combined_expr.extend(paired_expr_rows)
            camp_combined_meta.extend(paired_meta_rows)
            total_paired += n
        else:
            print(f'  {dataset_name:<20}    0 paired (sample ID mismatch)')
            
    except Exception as e:
        print(f'  {dataset_name:<20} Error: {e}')

print(f'\nTotal paired CAMP samples: {total_paired}')

# ============================================================
# 5. BUILD COMBINED CAMP MATRICES
# ============================================================
print('\n' + '='*60)
print('5. BUILDING CAMP MATRICES')
print('='*60)

if total_paired > 0:
    camp_metab_df = pd.DataFrame(camp_combined_metab).reset_index(drop=True)
    camp_expr_df = pd.DataFrame(camp_combined_expr).reset_index(drop=True)
    camp_meta_df = pd.DataFrame(camp_combined_meta).reset_index(drop=True)
    
    print(f'CAMP metabolomics: {camp_metab_df.shape}')
    print(f'CAMP expression: {camp_expr_df.shape}')
    print(f'CAMP metadata: {camp_meta_df.shape}')
    
    # Find shared metabolites with CCLE (case-insensitive)
    camp_metab_lower = {str(c).lower().strip(): c for c in camp_metab_df.columns}
    shared_with_ccle = []
    ccle_to_camp_name = {}
    for ccle_low, ccle_name in ccle_lower.items():
        if ccle_low in camp_metab_lower:
            camp_name = camp_metab_lower[ccle_low]
            shared_with_ccle.append(camp_name)
            ccle_to_camp_name[ccle_name] = camp_name
    
    print(f'\nShared metabolites with CCLE: {len(shared_with_ccle)}')
    
    # Save
    camp_metab_df.to_csv(f'{OUT_DIR}/camp_paired_metabolomics.csv', index=False)
    camp_expr_df.to_csv(f'{OUT_DIR}/camp_paired_expression.csv', index=False)
    camp_meta_df.to_csv(f'{OUT_DIR}/camp_paired_metadata.csv', index=False)
    
    # Save the metabolite name mapping
    name_mapping = pd.DataFrame([
        {'ccle_name': k, 'camp_name': v} for k, v in ccle_to_camp_name.items()
    ])
    name_mapping.to_csv(f'{OUT_DIR}/ccle_camp_metabolite_mapping.csv', index=False)
    
    print(f'\nSaved:')
    for f in ['camp_paired_metabolomics.csv', 'camp_paired_expression.csv', 
              'camp_paired_metadata.csv', 'ccle_camp_metabolite_mapping.csv']:
        fp = f'{OUT_DIR}/{f}'
        if os.path.exists(fp):
            print(f'  {f} ({os.path.getsize(fp)/1e6:.1f} MB)')
else:
    print('No paired samples found. Checking if expression IDs match differently...')
    
    # Debug: show sample IDs from each source
    for dataset_name, info in datasets_paired.items():
        if not info['has_expr'] or not info['expr_path']: continue
        ds_group = master[master['Dataset'] == dataset_name]
        
        mdf = pd.read_excel(f'{CAMP_DIR}/metabolomics_processed/{info["metab_file"]}', 
                           index_col=0, nrows=0)
        edf = pd.read_csv(info['expr_path'], index_col=0, nrows=0)
        
        print(f'\n{dataset_name}:')
        print(f'  Master MetabIDs: {ds_group["MetabID"].head(3).tolist()}')
        print(f'  Metab columns:   {list(mdf.columns[:3])}')
        print(f'  Master RNAIDs:   {ds_group["RNAID"].head(3).tolist()}')
        print(f'  Expr columns:    {list(edf.columns[:3])}')

# ============================================================
# 6. GRAND SUMMARY
# ============================================================
print('\n' + '='*60)
print('GRAND SUMMARY — TRAINING-READY DATA')
print('='*60)

print(f'''
AVAILABLE FOR COMBINED TRAINING:

Source 1: CCLE (current v10)
  912 cell lines × 225 metabolites
  Has: expression, mutations, ESM embeddings, GNN features

Source 2: CAMP patient tumors (paired)
  {total_paired} samples × {len(shared_with_ccle) if total_paired > 0 else '?'} shared metabolites with CCLE
  Has: expression (paired transcriptomics)
  Missing: mutations, ESM (use expression-only pathway)

Source 3: Shorthouse cell lines
  152 overlapping cell lines × 28 shared metabolites with CCLE
  Has: expression, mutations (via DepMap)
  Better for: metabolite expansion (1,095 new metabolites)

RECOMMENDED NEXT STEP:
  Combined training on CCLE + CAMP for the {len(shared_with_ccle) if total_paired > 0 else 79} shared metabolites
  Expression encoder handles both cell lines and tumors
  Mutation features: cell lines only (zero for tumors = valid biological signal)
  Total samples: 912 + {total_paired} = {912 + total_paired}

FILES SAVED:
''')
for f in sorted(os.listdir(OUT_DIR)):
    size = os.path.getsize(f'{OUT_DIR}/{f}') / 1e6
    print(f'  {f} ({size:.1f} MB)')
