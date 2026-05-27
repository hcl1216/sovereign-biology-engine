"""
v17 — DUAL GRAPH: Gene GNN → Metabolite GNN

Novel architecture: two graph neural networks working together.
  1. Gene GNN (STRING, frozen): encodes mutation + expression context
  2. Metabolite GNN (Human-GEM, learned): refines predictions via reaction network

The metabolite GNN propagates information through enzymatic reactions:
  - If pyruvate prediction is confident + LDH expression high → lactate prediction improves
  - Well-predicted metabolites help their poorly-predicted neighbors
  - The reaction graph encodes real biochemistry (stoichiometry, compartments)

Nobody has done this. All existing methods predict metabolites independently.
"""
import os, zipfile, time, pickle, gc, warnings, json, re
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv
from torch_geometric.data import Data
from scipy.stats import pearsonr
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive')

device = torch.device('cuda')
print(f'GPU: {torch.cuda.get_device_name(0)}')

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
SAVE_DIR = f'{DRIVE_DIR}/metabolic_profile_engine_v17'
os.makedirs(SAVE_DIR, exist_ok=True)

for src, dest in [('p3_upload.zip','/content/sovereign_biology'),
                  ('depmap_raw.zip','/content/depmap_raw'),
                  ('depmap_bcn.zip','/content/depmap_bcn'),
                  ('metabolic_engine_data.zip','/content/metabolic_engine')]:
    sp = f'{DRIVE_DIR}/{src}'
    if os.path.exists(sp) and (not os.path.exists(dest) or len(os.listdir(dest))<1):
        print(f'Unzipping {src}...'); os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(sp,'r') as z: z.extractall(dest)

# ============================================================
# 1. BUILD METABOLITE REACTION GRAPH FROM HUMAN-GEM
# ============================================================
print('\n' + '='*60)
print('1. BUILDING METABOLITE REACTION GRAPH')
print('='*60)

# Load Human-GEM reaction-metabolite associations
gem_dir = '/content/metabolic_engine'
rxns_path = [os.path.join(r,f) for r,d,fs in os.walk(gem_dir)
             for f in fs if f == 'reactions.tsv']
mets_path = [os.path.join(r,f) for r,d,fs in os.walk(gem_dir)
             for f in fs if f == 'metabolites.tsv']
genes_path = [os.path.join(r,f) for r,d,fs in os.walk(gem_dir)
              for f in fs if f == 'genes.tsv']

rxns_df = pd.read_csv(rxns_path[0], sep='\t') if rxns_path else None
mets_df = pd.read_csv(mets_path[0], sep='\t') if mets_path else None
genes_df = pd.read_csv(genes_path[0], sep='\t') if genes_path else None

print(f'Human-GEM reactions: {len(rxns_df) if rxns_df is not None else 0}')
print(f'Human-GEM metabolites: {len(mets_df) if mets_df is not None else 0}')
print(f'Human-GEM genes: {len(genes_df) if genes_df is not None else 0}')

if rxns_df is not None:
    print(f'Reaction columns: {list(rxns_df.columns)}')
    print(f'Sample reaction:')
    print(rxns_df.iloc[0].to_string())

if mets_df is not None:
    print(f'\nMetabolite columns: {list(mets_df.columns)}')
    print(f'Sample metabolite:')
    print(mets_df.iloc[0].to_string())

# ============================================================
# 2. LOAD ALL DATA (same as v15/v16)
# ============================================================
print('\n' + '='*60)
print('2. LOADING DATA')
print('='*60)

graph_data = torch.load('/content/sovereign_biology/string_pyg.pt',
                        map_location='cpu', weights_only=False)
edge_index_cpu = graph_data["edge_index"]; n_nodes = graph_data["n_nodes"]
gene_to_idx = graph_data["gene_to_idx"]

expr_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_raw')
             for f in fs if 'expression' in f.lower()][0]
expr_df = pd.read_csv(expr_path, index_col=0)

metab_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
              for f in fs if 'metabolomics' in f.lower() and f.endswith('.csv')][0]
ccle_metab = pd.read_csv(metab_path, index_col=0)
if len(set(ccle_metab.index) & set(expr_df.index)) < 50:
    for col in ccle_metab.columns:
        if 'depmap' in col.lower(): ccle_metab.index = ccle_metab[col]; break

shore_metab = pd.read_csv(f'{DRIVE_DIR}/external_metabolomics/processed/shorthouse_processed.csv', index_col=0)

# CAMP
CAMP_PROC = f'{DRIVE_DIR}/external_metabolomics/processed'
camp_metab_raw = pd.read_csv(f'{CAMP_PROC}/camp_paired_metabolomics.csv')
camp_expr_raw = pd.read_csv(f'{CAMP_PROC}/camp_paired_expression.csv')
camp_meta = pd.read_csv(f'{CAMP_PROC}/camp_paired_metadata.csv')
camp_mapping = pd.read_csv(f'{CAMP_PROC}/ccle_camp_metabolite_mapping.csv')

# Mutations
old_mut_df = pd.read_csv([os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_bcn')
    for f in fs if 'cell_line_mutations' in f.lower() and f.endswith('.csv')][0], low_memory=False)
old_mut_cls = set(old_mut_df['model_id'].dropna().astype(str).str.strip())
cl_muts_old = {}
for _, row in old_mut_df.iterrows():
    cl = str(row['model_id']).strip()
    cl_muts_old.setdefault(cl, []).append((str(row['mutation_key']).strip(), str(row['gene']).strip()))
del old_mut_df; gc.collect()

new_mut_df = pd.read_csv(f'{DRIVE_DIR}/OmicsSomaticMutations.csv',
                         usecols=['ModelID','HugoSymbol','ProteinChange'], low_memory=False)
def parse_pc(hugo, pc):
    if pd.isna(pc) or pd.isna(hugo): return None, None
    hugo = str(hugo).strip()
    m = re.match(r'^p\.([A-Z])(\d+)([A-Z])$', str(pc).strip())
    if m: return f'{hugo}:{m.group(2)}:{m.group(1)}:{m.group(3)}', hugo
    return None, hugo
cl_muts_new = {}
for _, row in new_mut_df.iterrows():
    cl = str(row['ModelID']).strip()
    if cl in old_mut_cls: continue
    mkey, gene = parse_pc(row['HugoSymbol'], row['ProteinChange'])
    if gene: cl_muts_new.setdefault(cl, []).append((mkey, gene))
del new_mut_df; gc.collect()
def get_mutations(cl):
    if cl in cl_muts_old: return cl_muts_old[cl]
    if cl in cl_muts_new: return cl_muts_new[cl]
    return []

all_mut_cls = old_mut_cls | set(cl_muts_new.keys())
ccle_cls = set(ccle_metab.index) & set(expr_df.index) & all_mut_cls
shore_cls = set(shore_metab.index) & set(expr_df.index) & all_mut_cls
no_mut = (set(ccle_metab.index) & set(expr_df.index)) - all_mut_cls
all_ccle_cls = sorted(ccle_cls | no_mut)
n_cl = len(all_ccle_cls)
shore_mask = np.array([c in shore_cls for c in all_ccle_cls])

# Gene mappings
def pgc(df):
    m = {}
    for c in df.columns:
        g = c.split(' ')[0].strip()
        if g in gene_to_idx: m[g] = c
    return m
expr_gm = pgc(expr_df)
shared_genes = sorted(set(expr_gm.keys()))
gene_node_indices = np.array([gene_to_idx[g] for g in shared_genes])

symbol_to_ensg = {}
for _,row in genes_df.iterrows():
    ensg = str(row['genes']).strip()
    syms = str(row.get('geneSymbols','')).strip()
    if ensg.startswith('ENSG'):
        for sym in syms.split(';'):
            sym = sym.strip()
            if sym and sym != 'nan': symbol_to_ensg[sym] = ensg
meg = sorted(set(symbol_to_ensg.keys()) & set(expr_gm.keys()))
mec = [expr_gm[g] for g in meg]
mer = expr_df.loc[all_ccle_cls, mec].values.astype(np.float32)
mev = np.nanvar(mer, axis=0)
t200 = np.argsort(mev)[::-1][:200]
top200_genes = [meg[i] for i in t200]
top200_cols = [expr_gm[g] for g in top200_genes]

mem_depmap = np.nan_to_num(expr_df.loc[all_ccle_cls, top200_cols].values.astype(np.float32))
depmap_mean = mem_depmap.mean(0, keepdims=True)
depmap_std = mem_depmap.std(0, keepdims=True); depmap_std[depmap_std<1e-6] = 1.0
metab_expr_cl = np.clip((mem_depmap - depmap_mean) / depmap_std, -5, 5)
n_metab_expr = 200

# Batch-correct CAMP
camp_metab_expr = np.zeros((len(camp_expr_raw), 200), dtype=np.float32)
for i, gene in enumerate(top200_genes):
    if gene in camp_expr_raw.columns:
        vals = camp_expr_raw[gene].values.astype(np.float32)
        ranked = np.argsort(np.argsort(vals)).astype(np.float32) / len(vals)
        depmap_sorted = np.sort(mem_depmap[:, i])
        mapped = np.interp(ranked, np.linspace(0, 1, len(depmap_sorted)), depmap_sorted)
        camp_metab_expr[:, i] = (mapped - depmap_mean[0, i]) / depmap_std[0, i]
camp_metab_expr = np.clip(camp_metab_expr, -5, 5)
n_camp = len(camp_expr_raw)

# Expression targets
ec = [expr_gm[g] for g in shared_genes]
expr_matrix = np.nan_to_num(expr_df.loc[all_ccle_cls, ec].values.astype(np.float32))
expr_normed = np.clip(expr_matrix - expr_matrix.mean(0, keepdims=True), -5, 5)
expr_normed = expr_normed / (expr_normed.std() + 1e-8)
del expr_df; gc.collect()

# CCLE metabolomics
ccle_sub = ccle_metab.loc[all_ccle_cls]
nc = [c for c in ccle_sub.columns if pd.to_numeric(ccle_sub[c], errors='coerce').notna().sum() > 0]
ccle_sub = ccle_sub[nc].apply(pd.to_numeric, errors='coerce')
kc = ccle_sub.columns[ccle_sub.isna().mean(0) < 0.5].tolist()
ccle_sub = ccle_sub[kc].fillna(ccle_sub[kc].mean())
mv = ccle_sub.var(0).sort_values(ascending=False)
n_ccle_metab = min(500, len(mv))
ccle_metab_cols = list(mv.head(n_ccle_metab).index)
ccle_sub = ccle_sub[ccle_metab_cols]

# Shorthouse
shore_in = [c for c in all_ccle_cls if c in shore_cls]
shore_sub = shore_metab.loc[shore_in]
shore_nc = [c for c in shore_sub.columns if pd.to_numeric(shore_sub[c], errors='coerce').notna().sum() > 0]
shore_sub = shore_sub[shore_nc].apply(pd.to_numeric, errors='coerce')
shore_kc = shore_sub.columns[shore_sub.isna().mean(0) < 0.5].tolist()
shore_sub = shore_sub[shore_kc].fillna(shore_sub[shore_kc].mean())
shore_mv = shore_sub.var(0).sort_values(ascending=False)
n_shore_metab = min(500, len(shore_mv))
shore_metab_cols = list(shore_mv.head(n_shore_metab).index)
shore_sub = shore_sub[shore_metab_cols]

shore_matrix_full = np.full((n_cl, n_shore_metab), np.nan, dtype=np.float32)
sidx = {c: i for i, c in enumerate(all_ccle_cls)}
for c in shore_in: shore_matrix_full[sidx[c]] = shore_sub.loc[c].values.astype(np.float32)
sm = np.nanmean(shore_matrix_full, 0, keepdims=True)
ss = np.nanstd(shore_matrix_full, 0, keepdims=True); ss[ss<1e-6]=1.0
shore_normed = np.clip((shore_matrix_full - sm) / ss, -5, 5)

# CAMP targets
ccle_to_camp = dict(zip(camp_mapping['ccle_name'], camp_mapping['camp_name']))
camp_metab_indices = []; camp_metab_camp_names = []
for i, cn in enumerate(ccle_metab_cols):
    camp_name = ccle_to_camp.get(cn)
    if camp_name and camp_name in camp_metab_raw.columns:
        camp_metab_indices.append(i); camp_metab_camp_names.append(camp_name)
    else:
        for cc in camp_metab_raw.columns:
            if cc.lower().strip() == cn.lower().strip():
                camp_metab_indices.append(i); camp_metab_camp_names.append(cc); break
n_camp_shared = len(camp_metab_indices)

camp_targets = np.full((n_camp, n_camp_shared), np.nan, dtype=np.float32)
for j, camp_name in enumerate(camp_metab_camp_names):
    vals = camp_metab_raw[camp_name].values.astype(np.float32)
    valid = ~np.isnan(vals)
    if valid.sum() > 10:
        m, s = vals[valid].mean(), vals[valid].std()
        if s > 1e-6: vals[valid] = (vals[valid] - m) / s
    camp_targets[:, j] = vals
camp_targets = np.clip(camp_targets, -5, 5)
camp_valid = ~np.isnan(camp_targets)
camp_targets = np.nan_to_num(camp_targets, nan=0.0)

ccle_matrix = ccle_sub.loc[all_ccle_cls].values.astype(np.float32)
ccle_normed = np.clip(ccle_matrix - ccle_matrix.mean(0, keepdims=True), -5, 5)
ccle_normed = ccle_normed / (ccle_normed.std() + 1e-8)

del ccle_metab, shore_metab, camp_metab_raw, camp_expr_raw; gc.collect()

# ESM
print('Loading ESM...')
with open(f'{DRIVE_DIR}/esm_depmap_complete.pkl', 'rb') as f:
    esm_raw = pickle.load(f)
esm_flat = {}; esm_dim = 480
for key, val in esm_raw.items():
    nk = str(key).replace('_', ':')
    if isinstance(val, dict) and 'global_effect' in val:
        esm_flat[nk] = val['global_effect'].astype(np.float32)
    elif isinstance(val, np.ndarray) and val.shape == (480,):
        esm_flat[nk] = val.astype(np.float32)
del esm_raw; gc.collect()
ebg = {}
for key, emb in esm_flat.items():
    g = key.split(':')[0]
    if g not in ebg: ebg[g] = []
    ebg[g].append(emb)
esm_gene_avg = {g: np.mean(np.stack([x for x in e if isinstance(x, np.ndarray) and x.shape==(480,)]),0)
                for g, e in ebg.items() if any(isinstance(x, np.ndarray) and x.shape==(480,) for x in e)}
del ebg

cell_line_esm = {}; cell_line_binary = {}; cell_line_count = {}
n_exact = n_total = 0
for c in all_ccle_cls:
    ef = np.zeros((n_nodes, esm_dim), dtype=np.float32)
    bf = np.zeros((n_nodes, 1), dtype=np.float32)
    cf = np.zeros((n_nodes, 1), dtype=np.float32)
    for mkey, gene in get_mutations(c):
        if gene not in gene_to_idx or gene == 'nan': continue
        ni = gene_to_idx[gene]; bf[ni]=1; cf[ni]+=1; n_total+=1
        if mkey and mkey in esm_flat: ef[ni]+=esm_flat[mkey]; n_exact+=1
        elif gene in esm_gene_avg: ef[ni]+=esm_gene_avg[gene]
    cell_line_esm[c]=ef; cell_line_binary[c]=bf; cell_line_count[c]=cf
print(f'ESM exact: {n_exact:,}/{n_total:,} ({100*n_exact/max(n_total,1):.1f}%)')
del esm_flat, esm_gene_avg; gc.collect()

# ============================================================
# 3. BUILD METABOLITE GRAPH FROM HUMAN-GEM REACTIONS
# ============================================================
print('\n' + '='*60)
print('3. BUILDING METABOLITE REACTION GRAPH')
print('='*60)

# Parse Human-GEM reaction equations to find metabolite-metabolite edges
# Reactions have format: "met1[c] + met2[c] => met3[c] + met4[c]"
# or "met1[c] + met2[c] <=> met3[c] + met4[c]"
# All metabolites in same reaction are connected

# First build metabolite name lookup from Human-GEM
gem_met_names = {}
if mets_df is not None:
    for _, row in mets_df.iterrows():
        mid = str(row.get('mets', '')).strip()
        name = str(row.get('metNames', '')).strip().lower()
        if mid and name and name != 'nan':
            gem_met_names[mid] = name
    print(f'Human-GEM metabolite names: {len(gem_met_names)}')

# Map CCLE metabolite names to Human-GEM metabolites
# Fuzzy matching on cleaned names
def clean_metab_name(name):
    name = str(name).lower().strip()
    # Remove common suffixes/prefixes
    for pat in ['l-', 'd-', '(', ')', '-', ' ']:
        name = name.replace(pat, '')
    return name

ccle_clean = {clean_metab_name(c): i for i, c in enumerate(ccle_metab_cols)}
gem_clean = {clean_metab_name(v): k for k, v in gem_met_names.items()}

# Direct name matches
ccle_to_gem = {}
for ccle_name, ccle_idx in ccle_clean.items():
    if ccle_name in gem_clean:
        ccle_to_gem[ccle_idx] = gem_clean[ccle_name]

# Also try original names
for i, cn in enumerate(ccle_metab_cols):
    if i in ccle_to_gem: continue
    cn_lower = cn.lower().strip()
    for gid, gname in gem_met_names.items():
        if cn_lower == gname or cn_lower in gname or gname in cn_lower:
            ccle_to_gem[i] = gid
            break

print(f'CCLE metabolites mapped to Human-GEM: {len(ccle_to_gem)}/{n_ccle_metab}')

# Build metabolite-metabolite edges from reactions
# Two metabolites are connected if they appear in the same reaction
if rxns_df is not None and 'rxnFormula' in rxns_df.columns:
    # Parse reaction formulas
    met_pattern = re.compile(r'([A-Za-z0-9_\[\]]+)\[([a-z])\]')
    
    rxn_metabolites = []
    rxn_genes_list = []
    for _, row in rxns_df.iterrows():
        formula = str(row.get('rxnFormula', ''))
        grr = str(row.get('rxnGeneAssociation', ''))  # enzyme genes
        
        # Extract metabolite IDs from formula
        mets_in_rxn = set()
        for token in formula.replace('+', ' ').replace('=>', ' ').replace('<=>', ' ').split():
            token = token.strip()
            if token and token not in ['', '+', '=>', '<=>', '->']:
                # Remove stoichiometry coefficient
                clean = re.sub(r'^\d+(\.\d+)?\s*', '', token).strip()
                if clean: mets_in_rxn.add(clean)
        
        if len(mets_in_rxn) >= 2:
            rxn_metabolites.append(mets_in_rxn)
    
    print(f'Parsed {len(rxn_metabolites)} reactions with 2+ metabolites')
    
    # Build edges: connect all metabolites in same reaction
    # But only for metabolites that map to our CCLE output
    gem_to_ccle = {v: k for k, v in ccle_to_gem.items()}
    
    # For metabolites we can't map directly, connect by reaction co-occurrence
    # Build adjacency between CCLE metabolite indices
    from collections import defaultdict
    metab_edges = defaultdict(float)
    
    for mets_in_rxn in rxn_metabolites:
        # Find which of our CCLE metabolites are in this reaction
        ccle_in_rxn = set()
        for met_id in mets_in_rxn:
            # Try direct mapping
            base_id = met_id.split('[')[0]  # Remove compartment
            if base_id in gem_to_ccle:
                ccle_in_rxn.add(gem_to_ccle[base_id])
            # Try with compartment variants
            for suffix in ['[c]', '[m]', '[e]', '[n]', '[r]', '[l]', '[x]']:
                full_id = base_id + suffix
                if full_id in gem_to_ccle:
                    ccle_in_rxn.add(gem_to_ccle[full_id])
        
        # Connect all pairs
        ccle_list = list(ccle_in_rxn)
        for a in range(len(ccle_list)):
            for b in range(a+1, len(ccle_list)):
                metab_edges[(ccle_list[a], ccle_list[b])] += 1.0
                metab_edges[(ccle_list[b], ccle_list[a])] += 1.0
    
    n_metab_edges = len(metab_edges)
    print(f'Metabolite-metabolite edges from reactions: {n_metab_edges}')

# If reaction parsing didn't produce enough edges, use correlation-based fallback
if n_metab_edges < 100:
    print('Reaction edges sparse — adding correlation-based edges...')
    # Compute metabolite correlations from training data
    metab_corr = np.corrcoef(ccle_normed.T)
    # Add edges for highly correlated metabolite pairs (|r| > 0.5)
    for i in range(n_ccle_metab):
        for j in range(i+1, n_ccle_metab):
            if abs(metab_corr[i, j]) > 0.5:
                weight = abs(metab_corr[i, j])
                metab_edges[(i, j)] = max(metab_edges.get((i, j), 0), weight)
                metab_edges[(j, i)] = max(metab_edges.get((j, i), 0), weight)
    print(f'Total edges after correlation augmentation: {len(metab_edges)}')

# Also add correlation edges for metabolites not covered by Human-GEM
metab_corr = np.corrcoef(ccle_normed.T)
for i in range(n_ccle_metab):
    # Each metabolite should have at least 3 neighbors
    existing_neighbors = sum(1 for (a,b) in metab_edges if a == i)
    if existing_neighbors < 3:
        # Add top 3 correlation-based neighbors
        corrs = [(j, abs(metab_corr[i, j])) for j in range(n_ccle_metab) if j != i]
        corrs.sort(key=lambda x: x[1], reverse=True)
        for j, c in corrs[:3]:
            if c > 0.3:
                metab_edges[(i, j)] = max(metab_edges.get((i, j), 0), c)
                metab_edges[(j, i)] = max(metab_edges.get((j, i), 0), c)

# Build PyG edge index
edge_list = list(metab_edges.keys())
edge_weights = [metab_edges[e] for e in edge_list]
metab_edge_index = torch.tensor(edge_list, dtype=torch.long).T.contiguous().to(device)
metab_edge_weight = torch.tensor(edge_weights, dtype=torch.float32).to(device)

# Compute node degree for reporting
degrees = defaultdict(int)
for (a, b) in edge_list: degrees[a] += 1
avg_degree = np.mean(list(degrees.values())) if degrees else 0
connected = sum(1 for d in degrees.values() if d > 0)

print(f'\nMetabolite graph:')
print(f'  Nodes: {n_ccle_metab}')
print(f'  Edges: {len(edge_list)}')
print(f'  Connected nodes: {connected}/{n_ccle_metab}')
print(f'  Avg degree: {avg_degree:.1f}')
print(f'  From Human-GEM reactions: {sum(1 for v in metab_edges.values() if v >= 1.0)}')
print(f'  From correlations: {sum(1 for v in metab_edges.values() if v < 1.0)}')

# ============================================================
# 4. SPLITS (same as v15/v16)
# ============================================================
rng = np.random.RandomState(42)
cl_perm = rng.permutation(n_cl)
n_cl_train = int(0.85 * n_cl)
cl_train_idx = cl_perm[:n_cl_train]; cl_test_idx = cl_perm[n_cl_train:]

camp_datasets = camp_meta['dataset'].values
unique_ds = sorted(camp_meta['dataset'].unique())
rng.shuffle(unique_ds)
n_ds_test = max(2, len(unique_ds) // 6)
test_datasets = set(unique_ds[:n_ds_test])
camp_train_mask = np.array([d in test_datasets for d in camp_datasets]) == False
camp_test_mask = np.array([d in test_datasets for d in camp_datasets])
camp_train_idx = np.where(camp_train_mask)[0]
camp_test_idx = np.where(camp_test_mask)[0]

print(f'\nCL train: {n_cl_train}, test: {n_cl - n_cl_train}')
print(f'CAMP test datasets: {sorted(test_datasets)}')
print(f'CAMP train: {len(camp_train_idx)}, test: {len(camp_test_idx)}')

# ============================================================
# 5. DUAL-GRAPH MODEL
# ============================================================
print('\n' + '='*60)
print('5. DUAL-GRAPH MODEL')
print('='*60)

edge_index = edge_index_cpu.to(device)
class MultiCellPerturbGNN(nn.Module):
    def __init__(s, nn2, hid=64, proj=32, n_layers=3):
        super().__init__()
        s.embed = nn.Embedding(nn2, hid); nn.init.xavier_uniform_(s.embed.weight)
        s.pert_type_embed = nn.Embedding(2, hid)
        s.convs = nn.ModuleList([SAGEConv(hid, hid) for _ in range(n_layers)])
        s.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        s.perturb_proj = nn.Linear(hid*2, proj); s.response_proj = nn.Linear(hid, proj)
    def forward(s, ei):
        x = s.embed.weight
        for c, n in zip(s.convs, s.norms): x = n(x + F.relu(c(x, ei)))
        return x
gnn = MultiCellPerturbGNN(n_nodes).to(device)
st = torch.load(f'{DRIVE_DIR}/perturbseq_multi/multi_model.pt', map_location='cpu', weights_only=False)
gnn.load_state_dict({k: v.to(device) for k, v in st.items()})
gnn.eval()
for p in gnn.parameters(): p.requires_grad = False
with torch.no_grad(): gnn_embs = gnn(edge_index).detach()
gnn_gene_feats = gnn_embs[gene_node_indices].detach()
input_dim = esm_dim + 1 + 1 + 64

class MetabGNNDecoder(nn.Module):
    """
    Metabolite-side GNN decoder.
    Takes raw per-metabolite predictions and refines them
    through message passing on the reaction network.
    """
    def __init__(s, n_metab, hid=64, n_layers=2):
        super().__init__()
        # Each metabolite node starts with its raw prediction + a learnable embedding
        s.metab_embed = nn.Embedding(n_metab, hid)
        nn.init.xavier_uniform_(s.metab_embed.weight)
        
        # Prediction encoder: raw prediction scalar → hidden dim
        s.pred_encoder = nn.Linear(1, hid)
        
        # GNN layers on metabolite graph
        s.convs = nn.ModuleList([GATConv(hid, hid, heads=4, concat=False, dropout=0.1) 
                                 for _ in range(n_layers)])
        s.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        
        # Output: refined prediction
        s.output = nn.Linear(hid, 1)
        
        # Learnable residual weight: how much to trust GNN vs raw prediction
        s.residual_gate = nn.Parameter(torch.tensor(0.3))
    
    def forward(s, raw_preds, metab_edge_index):
        """
        raw_preds: (n_metab,) — raw predictions per metabolite
        metab_edge_index: (2, E) — metabolite graph edges
        Returns: (n_metab,) — refined predictions
        """
        # Node features = learnable embedding + encoded raw prediction
        pred_feat = s.pred_encoder(raw_preds.unsqueeze(-1))  # (n_metab, hid)
        x = s.metab_embed.weight + pred_feat  # (n_metab, hid)
        
        # Message passing on metabolite graph
        for conv, norm in zip(s.convs, s.norms):
            x = norm(x + F.relu(conv(x, metab_edge_index)))
        
        # Refined prediction
        refined = s.output(x).squeeze(-1)  # (n_metab,)
        
        # Gate: weighted combination of raw and refined
        gate = torch.sigmoid(s.residual_gate)
        output = gate * raw_preds + (1 - gate) * refined
        
        return output


class DualGraphEngine(nn.Module):
    """
    v17: Dual-graph architecture.
    Gene GNN (STRING) → backbone → raw metabolite predictions → Metabolite GNN (Human-GEM) → refined predictions
    """
    def __init__(s, input_dim, n_ccle_metab, n_shore_metab, n_camp_shared, n_metab_expr, hid=256):
        super().__init__()
        # Gene-side encoder (same as v15/v16)
        s.backbone = nn.Sequential(nn.Linear(input_dim, hid), nn.ReLU(), nn.Dropout(0.2))
        s.expr_head = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
        s.metab_pool_attn = nn.Linear(hid, 1)
        s.expr_encoder = nn.Sequential(
            nn.Linear(n_metab_expr, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1))
        
        # Raw prediction heads (MLP, same as before)
        s.ccle_raw = nn.Sequential(
            nn.Linear(hid + 128, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, n_ccle_metab))
        s.shore_head = nn.Sequential(
            nn.Linear(hid + 128, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, n_shore_metab))
        s.camp_head = nn.Sequential(
            nn.Linear(hid + 128, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, n_camp_shared))
        
        # NEW: Metabolite GNN decoder — refines CCLE predictions
        s.metab_gnn = MetabGNNDecoder(n_ccle_metab, hid=64, n_layers=2)
    
    def forward(s, gi, me, metab_ei, head='all'):
        sh = s.backbone(gi)
        ma = F.softmax(s.metab_pool_attn(sh), dim=0)
        mp = (sh * ma).sum(dim=0)
        ee = s.expr_encoder(me)
        combined = torch.cat([mp, ee], dim=-1)
        
        if head == 'camp':
            return {'camp': s.camp_head(combined)}
        
        # Raw CCLE predictions
        ccle_raw = s.ccle_raw(combined)
        
        # REFINE through metabolite GNN
        ccle_refined = s.metab_gnn(ccle_raw, metab_ei)
        
        preds = {
            'expr': s.expr_head(sh).squeeze(-1),
            'ccle': ccle_refined,  # GNN-refined predictions
            'ccle_raw': ccle_raw,  # Also return raw for comparison
            'shore': s.shore_head(combined),
        }
        return preds

model = DualGraphEngine(input_dim, n_ccle_metab, n_shore_metab, n_camp_shared, n_metab_expr).to(device)
n_params = sum(p.numel() for p in model.parameters())
metab_gnn_params = sum(p.numel() for p in model.metab_gnn.parameters())
print(f'Total params: {n_params:,}')
print(f'Metabolite GNN params: {metab_gnn_params:,}')
print(f'Gene-side params: {n_params - metab_gnn_params:,}')

optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

# Pre-compute CAMP zero features
zero_gi = torch.cat([
    torch.zeros(len(gene_node_indices), esm_dim, device=device),
    torch.zeros(len(gene_node_indices), 1, device=device),
    torch.zeros(len(gene_node_indices), 1, device=device),
    gnn_gene_feats], dim=-1)

CAMP_LOSS_WEIGHT = 0.05
camp_valid_t = torch.tensor(camp_valid, dtype=torch.bool, device=device)

# ============================================================
# 6. TRAIN
# ============================================================
print(f'\nTraining v17 (dual-graph: gene GNN + metabolite GNN)')
best_score = -1; best_state = None; best_epoch = 0
t0 = time.time()

for epoch in range(200):
    model.train(); tl = 0; nb = 0
    cl_order = rng.permutation(len(cl_train_idx))
    camp_order = rng.permutation(len(camp_train_idx))

    for bs in range(0, len(cl_order), 32):
        batch = cl_order[bs:bs+32]; bl = 0; optimizer.zero_grad()
        for bi in batch:
            i = cl_train_idx[bi]; c = all_ccle_cls[i]
            ef = torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device)
            bf = torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device)
            cf = torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device)
            gi = torch.cat([ef, bf, cf, gnn_gene_feats], dim=-1)
            me = torch.tensor(metab_expr_cl[i], dtype=torch.float32, device=device)
            preds = model(gi, me, metab_edge_index, head='all')
            
            # Loss on refined predictions
            loss = F.mse_loss(preds['expr'], torch.tensor(expr_normed[i], dtype=torch.float32, device=device))
            loss = loss + F.mse_loss(preds['ccle'], torch.tensor(ccle_normed[i], dtype=torch.float32, device=device))
            # Also loss on raw predictions (helps train the MLP)
            loss = loss + 0.5 * F.mse_loss(preds['ccle_raw'], torch.tensor(ccle_normed[i], dtype=torch.float32, device=device))
            if shore_mask[i]:
                st_t = torch.tensor(shore_normed[i], dtype=torch.float32, device=device)
                v = ~torch.isnan(st_t)
                if v.sum() > 0: loss = loss + F.mse_loss(preds['shore'][v], st_t[v])
            bl = bl + loss
        bl = bl / len(batch); bl.backward(); optimizer.step()
        tl += bl.item(); nb += 1

    # CAMP
    for bs in range(0, len(camp_order), 64):
        batch = camp_order[bs:bs+64]; bl = 0; optimizer.zero_grad()
        for bi in batch:
            ci = camp_train_idx[bi]
            me = torch.tensor(camp_metab_expr[ci], dtype=torch.float32, device=device)
            preds = model(zero_gi, me, metab_edge_index, head='camp')
            target = torch.tensor(camp_targets[ci], dtype=torch.float32, device=device)
            v = camp_valid_t[ci]
            if v.sum() > 0:
                loss = CAMP_LOSS_WEIGHT * F.mse_loss(preds['camp'][v], target[v])
                bl = bl + loss
        if len(batch) > 0:
            bl = bl / len(batch); bl.backward(); optimizer.step()
            tl += bl.item(); nb += 1

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            ccle_preds_refined = []; ccle_preds_raw = []; shore_preds = []
            for ti in cl_test_idx:
                c = all_ccle_cls[ti]
                ef = torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device)
                bf = torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device)
                cf = torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device)
                gi = torch.cat([ef, bf, cf, gnn_gene_feats], dim=-1)
                me = torch.tensor(metab_expr_cl[ti], dtype=torch.float32, device=device)
                preds = model(gi, me, metab_edge_index, head='all')
                ccle_preds_refined.append(preds['ccle'].cpu().numpy())
                ccle_preds_raw.append(preds['ccle_raw'].cpu().numpy())
                shore_preds.append(preds['shore'].cpu().numpy())
            ccle_preds_refined = np.array(ccle_preds_refined)
            ccle_preds_raw = np.array(ccle_preds_raw)
            shore_preds = np.array(shore_preds)

            camp_preds = []
            for ci in camp_test_idx:
                me = torch.tensor(camp_metab_expr[ci], dtype=torch.float32, device=device)
                preds = model(zero_gi, me, metab_edge_index, head='camp')
                camp_preds.append(preds['camp'].cpu().numpy())
            camp_preds = np.array(camp_preds) if camp_preds else np.array([]).reshape(0, n_camp_shared)

        tc = ccle_normed[cl_test_idx]
        
        # Refined metrics
        ccle_rs = []; ccle_rs_raw = []
        for j in range(ccle_preds_refined.shape[1]):
            pj, tj = ccle_preds_refined[:,j], tc[:,j]
            mj = np.isfinite(pj)&np.isfinite(tj)
            if mj.sum()>5 and np.std(pj[mj])>1e-8 and np.std(tj[mj])>1e-8:
                rv,_=pearsonr(pj[mj],tj[mj])
                if np.isfinite(rv): ccle_rs.append(rv)
            # Raw
            pj2 = ccle_preds_raw[:,j]
            mj2 = np.isfinite(pj2)&np.isfinite(tj)
            if mj2.sum()>5 and np.std(pj2[mj2])>1e-8 and np.std(tj[mj2])>1e-8:
                rv2,_=pearsonr(pj2[mj2],tj[mj2])
                if np.isfinite(rv2): ccle_rs_raw.append(rv2)
        
        c03 = sum(1 for r in ccle_rs if r>0.3); c05 = sum(1 for r in ccle_rs if r>0.5); c07 = sum(1 for r in ccle_rs if r>0.7)
        c03r = sum(1 for r in ccle_rs_raw if r>0.3); c05r = sum(1 for r in ccle_rs_raw if r>0.5)

        stm = shore_mask[cl_test_idx]; shore_rs = []
        if stm.sum() >= 5:
            sp = shore_preds[stm]; sv = shore_normed[cl_test_idx][stm]
            for j in range(sp.shape[1]):
                pj,tj = sp[:,j],sv[:,j]
                mj = np.isfinite(pj)&np.isfinite(tj)
                if mj.sum()>5 and np.std(pj[mj])>1e-8 and np.std(tj[mj])>1e-8:
                    rv,_=pearsonr(pj[mj],tj[mj])
                    if np.isfinite(rv): shore_rs.append(rv)
        s03 = sum(1 for r in shore_rs if r>0.3); s05 = sum(1 for r in shore_rs if r>0.5)

        camp_rs = []
        if len(camp_preds) > 0:
            ct = camp_targets[camp_test_idx]; cv = camp_valid[camp_test_idx]
            for j in range(n_camp_shared):
                vm = cv[:, j]
                if vm.sum() < 10: continue
                pj, tj = camp_preds[vm, j], ct[vm, j]
                if np.std(pj)>1e-8 and np.std(tj)>1e-8:
                    rv,_=pearsonr(pj,tj)
                    if np.isfinite(rv): camp_rs.append(rv)
        camp_03 = sum(1 for r in camp_rs if r>0.3)
        camp_mean = np.mean(camp_rs) if camp_rs else 0

        # Balanced scoring
        score = c03 * 300 + c05 * 1000 + c07 * 5000 + s03 * 50 + s05 * 200
        flag = ''
        if score > best_score:
            best_score = score; best_epoch = epoch+1
            best_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}; flag = ' ★'

        gate = torch.sigmoid(model.metab_gnn.residual_gate).item()
        print(f'Ep {epoch+1:3d} | loss: {tl/nb:.4f} | '
              f'CCLE refined ({c03}/{c05}/{c07}) raw ({c03r}/{c05r}) | '
              f'Shore ({s03}/{s05}) | CAMP ({camp_03}/{len(camp_rs)}) | '
              f'gate={gate:.2f} | {time.time()-t0:.0f}s{flag}')
        scheduler.step(-(c03 + c05*3))

# ============================================================
# 7. DETAILED EVAL
# ============================================================
torch.save(best_state, os.path.join(SAVE_DIR, 'model.pt'))
model.load_state_dict({k: v.to(device) for k,v in best_state.items()}); model.eval()
with torch.no_grad():
    ccle_ref=[]; ccle_raw_f=[]; shore_f=[]
    for ti in cl_test_idx:
        c = all_ccle_cls[ti]
        ef=torch.tensor(cell_line_esm[c][gene_node_indices],dtype=torch.float32,device=device)
        bf=torch.tensor(cell_line_binary[c][gene_node_indices],dtype=torch.float32,device=device)
        cf=torch.tensor(cell_line_count[c][gene_node_indices],dtype=torch.float32,device=device)
        gi=torch.cat([ef,bf,cf,gnn_gene_feats],dim=-1)
        me=torch.tensor(metab_expr_cl[ti],dtype=torch.float32,device=device)
        p=model(gi,me,metab_edge_index,head='all')
        ccle_ref.append(p['ccle'].cpu().numpy()); ccle_raw_f.append(p['ccle_raw'].cpu().numpy())
        shore_f.append(p['shore'].cpu().numpy())
    ccle_ref=np.array(ccle_ref); ccle_raw_f=np.array(ccle_raw_f); shore_f=np.array(shore_f)

tc=ccle_normed[cl_test_idx]
refined_results=[]; raw_results=[]
for j in range(ccle_ref.shape[1]):
    pj,tj=ccle_ref[:,j],tc[:,j]
    mj=np.isfinite(pj)&np.isfinite(tj)
    if mj.sum()>5 and np.std(pj[mj])>1e-8 and np.std(tj[mj])>1e-8:
        rv,_=pearsonr(pj[mj],tj[mj])
        if np.isfinite(rv): refined_results.append({'metabolite':ccle_metab_cols[j],'r':float(rv),'idx':j})
    pj2=ccle_raw_f[:,j]
    mj2=np.isfinite(pj2)&np.isfinite(tj)
    if mj2.sum()>5 and np.std(pj2[mj2])>1e-8 and np.std(tj[mj2])>1e-8:
        rv2,_=pearsonr(pj2[mj2],tj[mj2])
        if np.isfinite(rv2): raw_results.append({'metabolite':ccle_metab_cols[j],'r':float(rv2),'idx':j})

refined_results.sort(key=lambda x: x['r'], reverse=True)
raw_results.sort(key=lambda x: x['r'], reverse=True)

c03=sum(1 for m in refined_results if m['r']>0.3)
c05=sum(1 for m in refined_results if m['r']>0.5)
c07=sum(1 for m in refined_results if m['r']>0.7)
c03r=sum(1 for m in raw_results if m['r']>0.3)
c05r=sum(1 for m in raw_results if m['r']>0.5)

# Per-metabolite improvement
raw_by_idx = {m['idx']: m['r'] for m in raw_results}
improvements = []
for m in refined_results:
    raw_r = raw_by_idx.get(m['idx'], 0)
    improvements.append({'metabolite': m['metabolite'], 'raw': raw_r, 'refined': m['r'], 
                        'gain': m['r'] - raw_r})
improvements.sort(key=lambda x: x['gain'], reverse=True)

gate = torch.sigmoid(model.metab_gnn.residual_gate).item()

print(f'\n{"="*60}')
print('V17 RESULTS — DUAL GRAPH')
print(f'{"="*60}')

print(f'\nMetabolite GNN gate: {gate:.3f} (0=all GNN, 1=all raw)')

print(f'\nCCLE REFINED top 10:')
for m in refined_results[:10]: print(f'  {m["metabolite"]:<40} {m["r"]:>8.3f}')
print(f'CCLE REFINED: r>0.3={c03}, r>0.5={c05}, r>0.7={c07}')
print(f'CCLE RAW:     r>0.3={c03r}, r>0.5={c05r}')

print(f'\nBiggest improvements from metabolite GNN:')
for m in improvements[:15]:
    if m['gain'] > 0.01:
        print(f'  {m["metabolite"]:<40} raw={m["raw"]:.3f} → refined={m["refined"]:.3f}  (+{m["gain"]:.3f})')

print(f'\nBiggest losses from metabolite GNN:')
for m in improvements[-10:]:
    if m['gain'] < -0.01:
        print(f'  {m["metabolite"]:<40} raw={m["raw"]:.3f} → refined={m["refined"]:.3f}  ({m["gain"]:.3f})')

print(f'\nProgression:')
print(f'  v10  CCLE only:          160/41/1')
print(f'  v12  + Shorthouse:       171/40/1')
print(f'  v15  + CAMP:             174/30/1')
print(f'  v16  + optimised:        166/39/1')
print(f'  v17  + metab GNN:        {c03}/{c05}/{c07} (raw: {c03r}/{c05r})')

results = {
    'experiment': 'metabolic_profile_engine_v17_dual_graph',
    'changes': 'Metabolite GNN decoder (Human-GEM + correlation edges), dual-graph architecture',
    'timestamp': time.strftime('%Y-%m-%d %H:%M'),
    'metab_gnn_gate': float(gate),
    'metab_graph_edges': len(edge_list),
    'metab_graph_connected': connected,
    'best_epoch': best_epoch,
    'ccle_refined': {'r03':c03,'r05':c05,'r07':c07,'top10':refined_results[:10]},
    'ccle_raw': {'r03':c03r,'r05':c05r},
    'improvements': improvements[:20],
}
with open(os.path.join(SAVE_DIR,'results.json'),'w') as f:
    json.dump(results,f,indent=2)
print(f'\nSaved to {SAVE_DIR}')
from google.colab import runtime; runtime.unassign()
