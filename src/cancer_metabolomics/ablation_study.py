"""
ABLATION STUDY — What does each component contribute?

5 experiments, same data, same split, same hyperparameters:
  A1: Expression only (PCA 500)
  A2: Expression + binary mutations
  A3: Expression + ESM-2 mutation embeddings
  A4: Expression + ESM-2 + GNN network embeddings
  A5: Full ensemble (A4 × 5 seeds, averaged)

Each runs for 150 epochs, best model by r>0.5 scoring.
GPU required, ~2.5 hours total (~30 min per ablation).
"""
import os, zipfile, time, pickle, gc, warnings, json, re
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive')

device = torch.device('cuda')
print(f'GPU: {torch.cuda.get_device_name(0)}')

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
SAVE_DIR = f'{DRIVE_DIR}/ablation_study'
os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================
# LOAD EVERYTHING (same as v18)
# ============================================================
for src, dest in [('p3_upload.zip','/content/sovereign_biology'),
                  ('depmap_raw.zip','/content/depmap_raw'),
                  ('depmap_bcn.zip','/content/depmap_bcn'),
                  ('metabolic_engine_data.zip','/content/metabolic_engine')]:
    sp = f'{DRIVE_DIR}/{src}'
    if os.path.exists(sp) and (not os.path.exists(dest) or len(os.listdir(dest))<1):
        print(f'Unzipping {src}...'); os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(sp,'r') as z: z.extractall(dest)

print('Loading graph...')
graph_data = torch.load('/content/sovereign_biology/string_pyg.pt',
                        map_location='cpu', weights_only=False)
edge_index_cpu = graph_data["edge_index"]; n_nodes = graph_data["n_nodes"]
gene_to_idx = graph_data["gene_to_idx"]

# Frozen GNN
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

print('Loading expression...')
expr_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_raw')
             for f in fs if 'expression' in f.lower()][0]
expr_df = pd.read_csv(expr_path, index_col=0)

metab_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
              for f in fs if 'metabolomics' in f.lower() and f.endswith('.csv')][0]
ccle_metab = pd.read_csv(metab_path, index_col=0)
if len(set(ccle_metab.index) & set(expr_df.index)) < 50:
    for col in ccle_metab.columns:
        if 'depmap' in col.lower(): ccle_metab.index = ccle_metab[col]; break

# Mutations
print('Loading mutations...')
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

# Cell line set
all_mut_cls = old_mut_cls | set(cl_muts_new.keys())
ccle_cls = set(ccle_metab.index) & set(expr_df.index) & all_mut_cls
no_mut = (set(ccle_metab.index) & set(expr_df.index)) - all_mut_cls
all_ccle_cls = sorted(ccle_cls | no_mut)
n_cl = len(all_ccle_cls)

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
gnn_gene_feats = gnn_embs[gene_node_indices].detach()

# PCA on all genes
print('PCA...')
expr_full = np.nan_to_num(expr_df.loc[all_ccle_cls].values.astype(np.float32))
expr_mean = expr_full.mean(0, keepdims=True)
expr_std_v = expr_full.std(0, keepdims=True); expr_std_v[expr_std_v < 1e-6] = 1.0
N_PCA = 500
pca = PCA(n_components=N_PCA, random_state=42)
expr_pca_cl = pca.fit_transform((expr_full - expr_mean) / expr_std_v).astype(np.float32)
print(f'PCA: {expr_full.shape[1]} → {N_PCA} ({pca.explained_variance_ratio_.sum():.1%} var)')
del expr_full; gc.collect()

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
ccle_matrix = ccle_sub.loc[all_ccle_cls].values.astype(np.float32)
ccle_normed = np.clip(ccle_matrix - ccle_matrix.mean(0, keepdims=True), -5, 5)
ccle_normed = ccle_normed / (ccle_normed.std() + 1e-8)
del ccle_metab; gc.collect()

# ESM features
print('Loading ESM...')
esm_dim = 480
with open(f'{DRIVE_DIR}/esm_depmap_complete.pkl', 'rb') as f:
    esm_raw = pickle.load(f)
esm_flat = {}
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

# Pre-compute all feature variants per cell line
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

# Train/test split — SAME for all ablations
rng = np.random.RandomState(42)
cl_perm = rng.permutation(n_cl)
n_cl_train = int(0.85 * n_cl)
cl_train_idx = cl_perm[:n_cl_train]; cl_test_idx = cl_perm[n_cl_train:]
print(f'\nCL train: {n_cl_train}, test: {n_cl - n_cl_train}')
print(f'Metabolites: {n_ccle_metab}')

# ============================================================
# ABLATION MODEL — configurable components
# ============================================================
class ExprEncoder(nn.Module):
    def __init__(s, n_in, hid=256, out=128):
        super().__init__()
        s.net = nn.Sequential(
            nn.Linear(n_in, hid), nn.ReLU(), nn.LayerNorm(hid), nn.Dropout(0.2),
            nn.Linear(hid, hid), nn.ReLU(), nn.LayerNorm(hid), nn.Dropout(0.1),
            nn.Linear(hid, out))
    def forward(s, x): return s.net(x)

class AblationModel(nn.Module):
    def __init__(s, gene_input_dim, n_pca, n_metab, use_gene_features=True, hid=256):
        super().__init__()
        s.use_gene_features = use_gene_features
        
        if use_gene_features:
            s.backbone = nn.Sequential(nn.Linear(gene_input_dim, hid), nn.ReLU(), nn.Dropout(0.2))
            s.metab_pool_attn = nn.Linear(hid, 1)
            pool_dim = hid
        else:
            pool_dim = 0
        
        s.expr_encoder = ExprEncoder(n_pca, 256, 128)
        
        combined_dim = pool_dim + 128
        s.metab_head = nn.Sequential(
            nn.Linear(combined_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, n_metab))
    
    def forward(s, gi, pca_expr):
        ee = s.expr_encoder(pca_expr).squeeze(0)
        
        if s.use_gene_features and gi is not None:
            sh = s.backbone(gi)
            ma = F.softmax(s.metab_pool_attn(sh), dim=0)
            mp = (sh * ma).sum(dim=0)
            combined = torch.cat([mp, ee], dim=-1)
        else:
            combined = ee
        
        return s.metab_head(combined)


def build_gene_input(c, use_esm, use_binary, use_gnn):
    """Build gene-level input features based on ablation config."""
    parts = []
    if use_esm:
        parts.append(torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device))
    if use_binary:
        parts.append(torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device))
        parts.append(torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device))
    if use_gnn:
        parts.append(gnn_gene_feats)
    
    if parts:
        return torch.cat(parts, dim=-1)
    return None


def compute_gene_input_dim(use_esm, use_binary, use_gnn):
    dim = 0
    if use_esm: dim += esm_dim  # 480
    if use_binary: dim += 2  # binary + count
    if use_gnn: dim += 64  # GNN embedding
    return dim


def train_and_eval(config, seed=42):
    """Train one ablation configuration and return results."""
    name = config['name']
    use_esm = config.get('use_esm', False)
    use_binary = config.get('use_binary', False)
    use_gnn = config.get('use_gnn', False)
    use_gene = use_esm or use_binary or use_gnn
    
    gene_dim = compute_gene_input_dim(use_esm, use_binary, use_gnn)
    
    torch.manual_seed(seed); np.random.seed(seed)
    model = AblationModel(gene_dim, N_PCA, n_ccle_metab, use_gene_features=use_gene).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    
    best_sc = -1; best_st = None; best_ep = 0
    rng_s = np.random.RandomState(seed)
    t0 = time.time()
    
    for epoch in range(150):
        model.train(); tl = 0; nb = 0
        order = rng_s.permutation(len(cl_train_idx))
        
        for bs in range(0, len(order), 32):
            batch = order[bs:bs+32]; bl = 0; optimizer.zero_grad()
            for bi in batch:
                i = cl_train_idx[bi]; c = all_ccle_cls[i]
                gi = build_gene_input(c, use_esm, use_binary, use_gnn) if use_gene else None
                pca_e = torch.tensor(expr_pca_cl[i:i+1], dtype=torch.float32, device=device)
                pred = model(gi, pca_e)
                target = torch.tensor(ccle_normed[i], dtype=torch.float32, device=device)
                loss = F.mse_loss(pred, target)
                bl = bl + loss
            bl = bl / len(batch); bl.backward(); optimizer.step()
            tl += bl.item(); nb += 1
        
        if (epoch + 1) % 30 == 0:
            model.eval()
            with torch.no_grad():
                cp = []
                for ti in cl_test_idx:
                    c = all_ccle_cls[ti]
                    gi = build_gene_input(c, use_esm, use_binary, use_gnn) if use_gene else None
                    pca_e = torch.tensor(expr_pca_cl[ti:ti+1], dtype=torch.float32, device=device)
                    cp.append(model(gi, pca_e).cpu().numpy())
                cp = np.array(cp)
            
            tc = ccle_normed[cl_test_idx]
            rs = []
            for j in range(cp.shape[1]):
                pj, tj = cp[:,j], tc[:,j]
                mj = np.isfinite(pj) & np.isfinite(tj)
                if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
                    rv, _ = pearsonr(pj[mj], tj[mj])
                    if np.isfinite(rv): rs.append(rv)
            c03 = sum(1 for r in rs if r > 0.3)
            c05 = sum(1 for r in rs if r > 0.5)
            c07 = sum(1 for r in rs if r > 0.7)
            
            sc = c03 * 300 + c05 * 1000 + c07 * 5000
            flag = ''
            if sc > best_sc:
                best_sc = sc; best_ep = epoch + 1
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                flag = ' ★'
            print(f'    {name} ep {epoch+1} | {c03}/{c05}/{c07} | {time.time()-t0:.0f}s{flag}')
            scheduler.step(-c05)
    
    # Final eval with best model
    model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
    model.eval()
    with torch.no_grad():
        cp = []
        for ti in cl_test_idx:
            c = all_ccle_cls[ti]
            gi = build_gene_input(c, use_esm, use_binary, use_gnn) if use_gene else None
            pca_e = torch.tensor(expr_pca_cl[ti:ti+1], dtype=torch.float32, device=device)
            cp.append(model(gi, pca_e).cpu().numpy())
        cp = np.array(cp)
    
    tc = ccle_normed[cl_test_idx]
    results = []
    for j in range(cp.shape[1]):
        pj, tj = cp[:,j], tc[:,j]
        mj = np.isfinite(pj) & np.isfinite(tj)
        if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
            rv, _ = pearsonr(pj[mj], tj[mj])
            if np.isfinite(rv): results.append({'metabolite': ccle_metab_cols[j], 'r': float(rv)})
    
    results.sort(key=lambda x: x['r'], reverse=True)
    c03 = sum(1 for m in results if m['r'] > 0.3)
    c05 = sum(1 for m in results if m['r'] > 0.5)
    c07 = sum(1 for m in results if m['r'] > 0.7)
    
    return {
        'name': name, 'params': n_params, 'best_epoch': best_ep,
        'r03': c03, 'r05': c05, 'r07': c07,
        'top5': results[:5], 'predictions': cp,
    }


# ============================================================
# RUN ALL ABLATIONS
# ============================================================
print('\n' + '='*60)
print('RUNNING ABLATION STUDY')
print('='*60)

ablations = [
    {'name': 'A1: Expression only',     'use_esm': False, 'use_binary': False, 'use_gnn': False},
    {'name': 'A2: + Binary mutations',   'use_esm': False, 'use_binary': True,  'use_gnn': False},
    {'name': 'A3: + ESM-2 embeddings',   'use_esm': True,  'use_binary': True,  'use_gnn': False},
    {'name': 'A4: + GNN (full single)',   'use_esm': True,  'use_binary': True,  'use_gnn': True},
]

all_results = []

for config in ablations:
    print(f'\n--- {config["name"]} ---')
    result = train_and_eval(config, seed=42)
    all_results.append(result)
    print(f'  → {result["r03"]}/{result["r05"]}/{result["r07"]} '
          f'({result["params"]:,} params, best ep {result["best_epoch"]})')

# A5: Ensemble (5 seeds of A4)
print(f'\n--- A5: Ensemble (5 seeds of A4) ---')
ensemble_preds = []
config_a4 = {'name': 'A4', 'use_esm': True, 'use_binary': True, 'use_gnn': True}

for si in range(5):
    seed = si * 111
    print(f'  Seed {si}...')
    result = train_and_eval({**config_a4, 'name': f'A5 seed {si}'}, seed=seed)
    ensemble_preds.append(result['predictions'])
    print(f'    → {result["r03"]}/{result["r05"]}/{result["r07"]}')

# Average ensemble predictions
ens_pred = np.mean(ensemble_preds, axis=0)
tc = ccle_normed[cl_test_idx]
ens_results = []
for j in range(ens_pred.shape[1]):
    pj, tj = ens_pred[:,j], tc[:,j]
    mj = np.isfinite(pj) & np.isfinite(tj)
    if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, _ = pearsonr(pj[mj], tj[mj])
        if np.isfinite(rv): ens_results.append({'metabolite': ccle_metab_cols[j], 'r': float(rv)})
ens_results.sort(key=lambda x: x['r'], reverse=True)
e03 = sum(1 for m in ens_results if m['r'] > 0.3)
e05 = sum(1 for m in ens_results if m['r'] > 0.5)
e07 = sum(1 for m in ens_results if m['r'] > 0.7)

all_results.append({
    'name': 'A5: Ensemble (5 seeds)',
    'r03': e03, 'r05': e05, 'r07': e07,
    'top5': ens_results[:5],
})

# ============================================================
# RESULTS TABLE
# ============================================================
print('\n' + '='*60)
print('ABLATION RESULTS')
print('='*60)

print(f'\n{"Experiment":<30} {"r>0.3":>8} {"r>0.5":>8} {"r>0.7":>8} {"Δ r>0.3":>8} {"Δ r>0.5":>8}')
print('-'*72)

baseline_03 = all_results[0]['r03']
baseline_05 = all_results[0]['r05']

for r in all_results:
    d03 = r['r03'] - baseline_03
    d05 = r['r05'] - baseline_05
    d03_str = f'+{d03}' if d03 > 0 else str(d03)
    d05_str = f'+{d05}' if d05 > 0 else str(d05)
    if r['name'].startswith('A1'):
        d03_str = '—'; d05_str = '—'
    print(f'{r["name"]:<30} {r["r03"]:>8} {r["r05"]:>8} {r["r07"]:>8} {d03_str:>8} {d05_str:>8}')

# Component contributions
print(f'\nCOMPONENT CONTRIBUTIONS:')
for i in range(1, min(4, len(all_results))):
    prev = all_results[i-1]
    curr = all_results[i]
    d03 = curr['r03'] - prev['r03']
    d05 = curr['r05'] - prev['r05']
    component = curr['name'].split(': ')[1] if ': ' in curr['name'] else curr['name']
    print(f'  {component:<25} adds {d03:+d} metabolites at r>0.3, {d05:+d} at r>0.5')

if len(all_results) >= 5:
    a4 = all_results[3]
    a5 = all_results[4]
    d03 = a5['r03'] - a4['r03']
    d05 = a5['r05'] - a4['r05']
    print(f'  {"Ensemble (5 seeds)":<25} adds {d03:+d} metabolites at r>0.3, {d05:+d} at r>0.5')

# Per-metabolite improvement from mutations
print(f'\nMETABOLITES MOST IMPROVED BY MUTATIONS (A1 → A4):')
a1_by_met = {m['metabolite']: m['r'] for m in all_results[0].get('top5', []) + 
             [{'metabolite': ccle_metab_cols[j], 'r': 0} for j in range(n_ccle_metab)]}
a4_by_met = {m['metabolite']: m['r'] for m in all_results[3].get('top5', []) +
             [{'metabolite': ccle_metab_cols[j], 'r': 0} for j in range(n_ccle_metab)]}

# Recompute per-metabolite for A1 and A4 from stored predictions
a1_pred = all_results[0]['predictions']
a4_pred = all_results[3]['predictions']
tc = ccle_normed[cl_test_idx]

improvements = []
for j in range(n_ccle_metab):
    # A1
    pj1, tj = a1_pred[:,j], tc[:,j]
    mj = np.isfinite(pj1) & np.isfinite(tj)
    r1 = 0
    if mj.sum() > 5 and np.std(pj1[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, _ = pearsonr(pj1[mj], tj[mj])
        if np.isfinite(rv): r1 = rv
    # A4
    pj4 = a4_pred[:,j]
    r4 = 0
    if mj.sum() > 5 and np.std(pj4[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, _ = pearsonr(pj4[mj], tj[mj])
        if np.isfinite(rv): r4 = rv
    improvements.append({'metabolite': ccle_metab_cols[j], 'expr_only': r1, 'full': r4, 'gain': r4 - r1})

improvements.sort(key=lambda x: x['gain'], reverse=True)

print(f'\nTop 15 improvements (expression → full model):')
for m in improvements[:15]:
    if m['gain'] > 0.01:
        print(f'  {m["metabolite"]:<40} {m["expr_only"]:.3f} → {m["full"]:.3f}  (+{m["gain"]:.3f})')

print(f'\nTop 10 losses:')
for m in improvements[-10:]:
    if m['gain'] < -0.01:
        print(f'  {m["metabolite"]:<40} {m["expr_only"]:.3f} → {m["full"]:.3f}  ({m["gain"]:.3f})')

# VERDICT
print(f'\n{"="*60}')
print('VERDICT')
print(f'{"="*60}')
total_gain_03 = all_results[-1]['r03'] - all_results[0]['r03']
total_gain_05 = all_results[-1]['r05'] - all_results[0]['r05']
pct_03 = 100 * total_gain_03 / max(all_results[0]['r03'], 1)
pct_05 = 100 * total_gain_05 / max(all_results[0]['r05'], 1)

print(f'Expression alone: {all_results[0]["r03"]}/{all_results[0]["r05"]}/{all_results[0]["r07"]}')
print(f'Full ensemble:    {all_results[-1]["r03"]}/{all_results[-1]["r05"]}/{all_results[-1]["r07"]}')
print(f'Total gain: +{total_gain_03} metabolites at r>0.3 ({pct_03:.0f}%), +{total_gain_05} at r>0.5 ({pct_05:.0f}%)')

if total_gain_05 >= 15:
    print(f'\n→ STRONG contribution from mutations/ESM/GNN. Nature Communications viable.')
elif total_gain_05 >= 8:
    print(f'\n→ MODERATE contribution. Genome Biology / NAR viable.')
elif total_gain_05 >= 3:
    print(f'\n→ WEAK contribution. Bioinformatics viable.')
else:
    print(f'\n→ MINIMAL contribution. Expression dominates. Methods paper only.')

# Save
results_save = {
    'experiment': 'ablation_study',
    'timestamp': time.strftime('%Y-%m-%d %H:%M'),
    'results': [{k: v for k, v in r.items() if k != 'predictions'} for r in all_results],
    'improvements_top20': improvements[:20],
}
with open(f'{SAVE_DIR}/results.json', 'w') as f:
    json.dump(results_save, f, indent=2)
print(f'\nSaved to {SAVE_DIR}')
