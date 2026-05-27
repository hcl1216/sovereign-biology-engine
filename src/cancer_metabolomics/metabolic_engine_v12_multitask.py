"""
v12 — Multi-task metabolic engine
- CCLE head: 912 cell lines × 225 metabolites (same as v10)
- Shorthouse head: 152 cell lines × top 500 metabolites (5x more targets)
- Shared backbone trained on all 912 samples
- Shorthouse head benefits from backbone trained on 912, even though only 152 have labels
"""
import os, zipfile, time, pickle, gc, warnings, json, re
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from scipy.stats import pearsonr
warnings.filterwarnings('ignore')

from google.colab import drive
drive.mount('/content/drive')

device = torch.device('cuda')
print(f'GPU: {torch.cuda.get_device_name(0)}')

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
SAVE_DIR = f'{DRIVE_DIR}/metabolic_profile_engine_v12'
os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================
# UNZIP
# ============================================================
for src, dest in [('p3_upload.zip','/content/sovereign_biology'),
                  ('depmap_raw.zip','/content/depmap_raw'),
                  ('depmap_bcn.zip','/content/depmap_bcn'),
                  ('metabolic_engine_data.zip','/content/metabolic_engine')]:
    sp = f'{DRIVE_DIR}/{src}'
    if os.path.exists(sp) and (not os.path.exists(dest) or len(os.listdir(dest))<1):
        print(f'Unzipping {src}...'); os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(sp,'r') as z: z.extractall(dest)

# ============================================================
# LOAD GRAPH + GNN
# ============================================================
print('\nLoading graph...')
graph_data = torch.load('/content/sovereign_biology/string_pyg.pt',
                        map_location='cpu', weights_only=False)
edge_index_cpu = graph_data["edge_index"]
n_nodes = graph_data["n_nodes"]
gene_to_idx = graph_data["gene_to_idx"]

# ============================================================
# LOAD EXPRESSION
# ============================================================
expr_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_raw')
             for f in fs if 'expression' in f.lower()][0]
expr_df = pd.read_csv(expr_path, index_col=0)

# ============================================================
# LOAD CCLE METABOLOMICS
# ============================================================
metab_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
              for f in fs if 'metabolomics' in f.lower() and f.endswith('.csv')][0]
ccle_metab = pd.read_csv(metab_path, index_col=0)
if len(set(ccle_metab.index) & set(expr_df.index)) < 50:
    for col in ccle_metab.columns:
        if 'depmap' in col.lower():
            ccle_metab.index = ccle_metab[col]; break

# ============================================================
# LOAD SHORTHOUSE METABOLOMICS
# ============================================================
print('\nLoading Shorthouse...')
shore_path = f'{DRIVE_DIR}/external_metabolomics/processed/shorthouse_processed.csv'
shore_metab = pd.read_csv(shore_path, index_col=0)
print(f'Shorthouse raw: {shore_metab.shape[0]} cell lines × {shore_metab.shape[1]} metabolites')

# ============================================================
# MERGED MUTATIONS (same as v10)
# ============================================================
print('\nLoading mutations...')
old_mut_df = pd.read_csv([os.path.join(r,f) for r,d,fs in os.walk('/content/depmap_bcn')
    for f in fs if 'cell_line_mutations' in f.lower() and f.endswith('.csv')][0], low_memory=False)
old_mut_cls = set(old_mut_df['model_id'].dropna().astype(str).str.strip())
cl_muts_old = {}
for _, row in old_mut_df.iterrows():
    cl = str(row['model_id']).strip()
    cl_muts_old.setdefault(cl, []).append(
        (str(row['mutation_key']).strip(), str(row['gene']).strip()))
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

# ============================================================
# BUILD OVERLAPS
# ============================================================
print('\n' + '='*60)
print('OVERLAP ANALYSIS')
print('='*60)

all_mut_cls = old_mut_cls | set(cl_muts_new.keys())
ccle_cls = set(ccle_metab.index) & set(expr_df.index) & all_mut_cls
shore_cls = set(shore_metab.index) & set(expr_df.index) & all_mut_cls
both_cls = ccle_cls & shore_cls

# Add cell lines with no mutations but have expr + metab
no_mut_ccle = (set(ccle_metab.index) & set(expr_df.index)) - all_mut_cls
all_ccle_cls = sorted(ccle_cls | no_mut_ccle)

print(f'CCLE trainable: {len(all_ccle_cls)}')
print(f'Shorthouse trainable: {len(shore_cls)}')
print(f'Both datasets: {len(both_cls)}')

# Use all CCLE cell lines as the master set
# Shorthouse is a subset — mark which ones have Shorthouse data
shore_mask = np.array([c in shore_cls for c in all_ccle_cls])
n_cl = len(all_ccle_cls)
n_shore = shore_mask.sum()
print(f'\nTotal cell lines: {n_cl}')
print(f'With Shorthouse data: {n_shore}')

# ============================================================
# PROCESS CCLE METABOLOMICS
# ============================================================
ccle_sub = ccle_metab.loc[all_ccle_cls]
nc = [c for c in ccle_sub.columns if pd.to_numeric(ccle_sub[c], errors='coerce').notna().sum() > 0]
ccle_sub = ccle_sub[nc].apply(pd.to_numeric, errors='coerce')
kc = ccle_sub.columns[ccle_sub.isna().mean(0) < 0.5].tolist()
ccle_sub = ccle_sub[kc].fillna(ccle_sub[kc].mean())
mv = ccle_sub.var(0).sort_values(ascending=False)
n_ccle_metab = min(500, len(mv))
ccle_metab_cols = list(mv.head(n_ccle_metab).index)
ccle_sub = ccle_sub[ccle_metab_cols]
print(f'CCLE metab targets: {n_ccle_metab}')

# ============================================================
# PROCESS SHORTHOUSE METABOLOMICS
# ============================================================
# Only keep cell lines that are in our master set
shore_in_master = [c for c in all_ccle_cls if c in shore_cls]
shore_sub = shore_metab.loc[shore_in_master]

# Filter metabolites: numeric, low missing
shore_nc = [c for c in shore_sub.columns if pd.to_numeric(shore_sub[c], errors='coerce').notna().sum() > 0]
shore_sub = shore_sub[shore_nc].apply(pd.to_numeric, errors='coerce')
shore_kc = shore_sub.columns[shore_sub.isna().mean(0) < 0.5].tolist()
shore_sub = shore_sub[shore_kc].fillna(shore_sub[shore_kc].mean())
shore_mv = shore_sub.var(0).sort_values(ascending=False)
n_shore_metab = min(500, len(shore_mv))
shore_metab_cols = list(shore_mv.head(n_shore_metab).index)
shore_sub = shore_sub[shore_metab_cols]
print(f'Shorthouse metab targets: {n_shore_metab} (from {len(shore_kc)} valid)')

# Build Shorthouse matrix aligned with master cell line list
# Non-Shorthouse cell lines get NaN (won't contribute to Shorthouse loss)
shore_matrix_full = np.full((n_cl, n_shore_metab), np.nan, dtype=np.float32)
shore_idx_map = {c: i for i, c in enumerate(all_ccle_cls)}
for c in shore_in_master:
    shore_matrix_full[shore_idx_map[c]] = shore_sub.loc[c].values.astype(np.float32)

# Normalize Shorthouse (only on non-NaN values)
shore_means = np.nanmean(shore_matrix_full, axis=0, keepdims=True)
shore_stds = np.nanstd(shore_matrix_full, axis=0, keepdims=True)
shore_stds[shore_stds < 1e-6] = 1.0
shore_normed = np.clip((shore_matrix_full - shore_means) / shore_stds, -5, 5)

del ccle_metab, shore_metab; gc.collect()

# ============================================================
# GENE MAPPINGS + EXPRESSION
# ============================================================
def pgc(df):
    m = {}
    for c in df.columns:
        g = c.split(' ')[0].strip()
        if g in gene_to_idx: m[g] = c
    return m
expr_gm = pgc(expr_df)
shared_genes = sorted(set(expr_gm.keys()))
gene_node_indices = np.array([gene_to_idx[g] for g in shared_genes])

# Metabolic expression input (top 200 Human-GEM genes)
genes_path = [os.path.join(r,f) for r,d,fs in os.walk('/content/metabolic_engine')
              for f in fs if f == 'genes.tsv'][0]
gt = pd.read_csv(genes_path, sep='\t')
symbol_to_ensg = {}
for _,row in gt.iterrows():
    ensg = str(row['genes']).strip()
    syms = str(row.get('geneSymbols','')).strip()
    if ensg.startswith('ENSG'):
        for sym in syms.split(';'):
            sym = sym.strip()
            if sym and sym != 'nan': symbol_to_ensg[sym] = ensg
mgs = set(symbol_to_ensg.keys())
meg = sorted(mgs & set(expr_gm.keys()))
mec = [expr_gm[g] for g in meg]
mer = expr_df.loc[all_ccle_cls, mec].values.astype(np.float32)
mev = np.nanvar(mer, axis=0)
t200 = np.argsort(mev)[::-1][:200]
mec_top = [expr_gm[meg[i]] for i in t200]
mem = np.nan_to_num(expr_df.loc[all_ccle_cls, mec_top].values.astype(np.float32))
mm = mem.mean(0, keepdims=True); ms = mem.std(0, keepdims=True); ms[ms<1e-6] = 1.0
metab_expr_normed = np.clip((mem-mm)/ms, -5, 5)
n_metab_expr = metab_expr_normed.shape[1]

# Expression targets
ec = [expr_gm[g] for g in shared_genes]
expr_matrix = np.nan_to_num(expr_df.loc[all_ccle_cls, ec].values.astype(np.float32))
expr_normed = np.clip(expr_matrix - expr_matrix.mean(0, keepdims=True), -5, 5)
expr_normed = expr_normed / expr_normed.std()
del expr_df; gc.collect()

# CCLE metabolomics targets
ccle_matrix = ccle_sub.loc[all_ccle_cls].values.astype(np.float32)
ccle_normed = np.clip(ccle_matrix - ccle_matrix.mean(0, keepdims=True), -5, 5)
ccle_normed = ccle_normed / ccle_normed.std()

# ============================================================
# ESM + VARIANT FEATURES
# ============================================================
print('\nLoading ESM...')
with open(f'{DRIVE_DIR}/esm_depmap_complete.pkl', 'rb') as f:
    esm_raw = pickle.load(f)
esm_flat = {}; esm_dim = 480
for key, val in esm_raw.items():
    nk = str(key).replace('_', ':')
    if isinstance(val, dict) and 'global_effect' in val:
        esm_flat[nk] = val['global_effect'].astype(np.float32)
    elif isinstance(val, np.ndarray) and val.shape == (480,):
        esm_flat[nk] = val.astype(np.float32)
print(f'ESM entries: {len(esm_flat):,}')
del esm_raw; gc.collect()

ebg = {}
for key, emb in esm_flat.items():
    g = key.split(':')[0]
    if g not in ebg: ebg[g] = []
    ebg[g].append(emb)
esm_gene_avg = {}
for g, e in ebg.items():
    valid = [x for x in e if isinstance(x, np.ndarray) and x.shape == (480,)]
    if valid: esm_gene_avg[g] = np.mean(np.stack(valid), axis=0)
del ebg

print('Building variant features...')
n_exact = n_total = 0
cell_line_esm = {}; cell_line_binary = {}; cell_line_count = {}
for c in all_ccle_cls:
    ef = np.zeros((n_nodes, esm_dim), dtype=np.float32)
    bf = np.zeros((n_nodes, 1), dtype=np.float32)
    cf = np.zeros((n_nodes, 1), dtype=np.float32)
    for mkey, gene in get_mutations(c):
        if gene not in gene_to_idx or gene == 'nan': continue
        ni = gene_to_idx[gene]; bf[ni, 0] = 1.0; cf[ni, 0] += 1.0; n_total += 1
        if mkey is not None and mkey in esm_flat:
            ef[ni] += esm_flat[mkey]; n_exact += 1
        elif gene in esm_gene_avg:
            ef[ni] += esm_gene_avg[gene]
    cell_line_esm[c] = ef; cell_line_binary[c] = bf; cell_line_count[c] = cf
print(f'ESM exact: {n_exact:,}/{n_total:,} ({100*n_exact/max(n_total,1):.1f}%)')
del esm_flat, esm_gene_avg; gc.collect()

# Train/test split
rng = np.random.RandomState(42)
perm = rng.permutation(n_cl)
n_train = int(0.85 * n_cl)
train_idx = perm[:n_train]; test_idx = perm[n_train:]
shore_test_mask = shore_mask[test_idx]
print(f'\nTrain: {n_train}, Test: {n_cl - n_train}')
print(f'Shorthouse in test: {shore_test_mask.sum()}')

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
gnn_gene_feats = gnn_embs[gene_node_indices].detach()
input_dim = esm_dim + 1 + 1 + 64

# ============================================================
# MODEL — dual metabolomics heads
# ============================================================
class MetabProfileEngineV12(nn.Module):
    def __init__(s, input_dim, n_ccle_metab, n_shore_metab, n_metab_expr, hid=256):
        super().__init__()
        s.backbone = nn.Sequential(nn.Linear(input_dim, hid), nn.ReLU(), nn.Dropout(0.2))
        s.expr_head = nn.Sequential(nn.Linear(hid, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
        s.metab_pool_attn = nn.Linear(hid, 1)
        s.expr_encoder = nn.Sequential(
            nn.Linear(n_metab_expr, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1))
        # CCLE head (225 metabolites, all 912 samples)
        s.ccle_head = nn.Sequential(
            nn.Linear(hid + 128, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, n_ccle_metab))
        # Shorthouse head (500 metabolites, 152 samples)
        s.shore_head = nn.Sequential(
            nn.Linear(hid + 128, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, n_shore_metab))

    def forward(s, gi, me):
        sh = s.backbone(gi)
        preds = {'expr': s.expr_head(sh).squeeze(-1)}
        ma = F.softmax(s.metab_pool_attn(sh), dim=0)
        mp = (sh * ma).sum(dim=0)
        ee = s.expr_encoder(me)
        combined = torch.cat([mp, ee], dim=-1)
        preds['ccle'] = s.ccle_head(combined)
        preds['shore'] = s.shore_head(combined)
        return preds

model = MetabProfileEngineV12(input_dim, n_ccle_metab, n_shore_metab, n_metab_expr).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
print(f'\nParams: {sum(p.numel() for p in model.parameters()):,}')
print(f'CCLE head: {n_ccle_metab} targets (all {n_cl} samples)')
print(f'Shorthouse head: {n_shore_metab} targets ({n_shore} samples)')

# ============================================================
# TRAIN
# ============================================================
print(f'\nTraining v12 (multi-task: CCLE + Shorthouse)')
best_score = -1; best_state = None; best_epoch = 0
best_ccle_03 = 0; best_ccle_05 = 0; best_shore_03 = 0; best_shore_05 = 0
t0 = time.time()

for epoch in range(200):
    model.train(); tl = 0; nb = 0
    to2 = rng.permutation(len(train_idx))
    for bs in range(0, len(to2), 32):
        batch = to2[bs:bs+32]; bl = 0; optimizer.zero_grad()
        for bi in batch:
            i = train_idx[bi]; c = all_ccle_cls[i]
            ef = torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device)
            bf = torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device)
            cf = torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device)
            gi = torch.cat([ef, bf, cf, gnn_gene_feats], dim=-1)
            me = torch.tensor(metab_expr_normed[i], dtype=torch.float32, device=device)
            preds = model(gi, me)
            # Expression loss (all samples)
            loss = F.mse_loss(preds['expr'], torch.tensor(expr_normed[i], dtype=torch.float32, device=device))
            # CCLE metabolomics loss (all samples)
            loss = loss + F.mse_loss(preds['ccle'], torch.tensor(ccle_normed[i], dtype=torch.float32, device=device))
            # Shorthouse loss (only if this sample has Shorthouse data)
            if shore_mask[i]:
                shore_target = torch.tensor(shore_normed[i], dtype=torch.float32, device=device)
                valid = ~torch.isnan(shore_target)
                if valid.sum() > 0:
                    loss = loss + F.mse_loss(preds['shore'][valid], shore_target[valid])
            bl = bl + loss
        bl = bl / len(batch); bl.backward(); optimizer.step()
        tl += bl.item(); nb += 1

    if (epoch + 1) % 10 == 0:
        model.eval()
        with torch.no_grad():
            ccle_preds = []; shore_preds = []
            for ti in test_idx:
                c = all_ccle_cls[ti]
                ef = torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device)
                bf = torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device)
                cf = torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device)
                gi = torch.cat([ef, bf, cf, gnn_gene_feats], dim=-1)
                me = torch.tensor(metab_expr_normed[ti], dtype=torch.float32, device=device)
                preds = model(gi, me)
                ccle_preds.append(preds['ccle'].cpu().numpy())
                shore_preds.append(preds['shore'].cpu().numpy())
            ccle_preds = np.array(ccle_preds); shore_preds = np.array(shore_preds)

        # Evaluate CCLE head
        tc = ccle_normed[test_idx]
        ccle_rs = []
        for j in range(ccle_preds.shape[1]):
            pj, tj = ccle_preds[:, j], tc[:, j]
            mj = np.isfinite(pj) & np.isfinite(tj)
            if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
                rv, _ = pearsonr(pj[mj], tj[mj])
                if np.isfinite(rv): ccle_rs.append(rv)
        c03 = sum(1 for r in ccle_rs if r > 0.3)
        c05 = sum(1 for r in ccle_rs if r > 0.5)

        # Evaluate Shorthouse head (only on test samples with Shorthouse data)
        ts = shore_normed[test_idx]
        shore_test_has = shore_mask[test_idx]
        shore_rs = []
        if shore_test_has.sum() >= 5:
            sp = shore_preds[shore_test_has]
            st_vals = ts[shore_test_has]
            for j in range(sp.shape[1]):
                pj, tj = sp[:, j], st_vals[:, j]
                mj = np.isfinite(pj) & np.isfinite(tj)
                if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
                    rv, _ = pearsonr(pj[mj], tj[mj])
                    if np.isfinite(rv): shore_rs.append(rv)
        s03 = sum(1 for r in shore_rs if r > 0.3)
        s05 = sum(1 for r in shore_rs if r > 0.5)
        s07 = sum(1 for r in shore_rs if r > 0.7)

        score = c03 * 1000 + c05 + s03 * 100 + s05 * 10
        flag = ''
        if score > best_score:
            best_score = score; best_epoch = epoch + 1
            best_ccle_03 = c03; best_ccle_05 = c05
            best_shore_03 = s03; best_shore_05 = s05
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; flag = ' ★'

        print(f'Ep {epoch+1:3d} | loss: {tl/nb:.4f} | '
              f'CCLE (>0.3: {c03}, >0.5: {c05}) | '
              f'Shore (>0.3: {s03}, >0.5: {s05}, >0.7: {s07}) [n={shore_test_has.sum()}] | '
              f'{time.time()-t0:.0f}s{flag}')
        scheduler.step(-(c03 + s03))

torch.save(best_state, os.path.join(SAVE_DIR, 'model.pt'))
print(f'\nBest: ep {best_epoch}')
print(f'  CCLE: r>0.3={best_ccle_03}, r>0.5={best_ccle_05}')
print(f'  Shore: r>0.3={best_shore_03}, r>0.5={best_shore_05}')

# ============================================================
# DETAILED EVAL
# ============================================================
print('\n' + '='*60)
print('Detailed evaluation')
print('='*60)
model.load_state_dict({k: v.to(device) for k, v in best_state.items()}); model.eval()
with torch.no_grad():
    ccle_preds = []; shore_preds = []
    for ti in test_idx:
        c = all_ccle_cls[ti]
        ef = torch.tensor(cell_line_esm[c][gene_node_indices], dtype=torch.float32, device=device)
        bf = torch.tensor(cell_line_binary[c][gene_node_indices], dtype=torch.float32, device=device)
        cf = torch.tensor(cell_line_count[c][gene_node_indices], dtype=torch.float32, device=device)
        gi = torch.cat([ef, bf, cf, gnn_gene_feats], dim=-1)
        me = torch.tensor(metab_expr_normed[ti], dtype=torch.float32, device=device)
        preds = model(gi, me)
        ccle_preds.append(preds['ccle'].cpu().numpy())
        shore_preds.append(preds['shore'].cpu().numpy())
    ccle_preds = np.array(ccle_preds); shore_preds = np.array(shore_preds)

# CCLE results
tc = ccle_normed[test_idx]
ccle_results = []
for j in range(ccle_preds.shape[1]):
    pj, tj = ccle_preds[:, j], tc[:, j]
    mj = np.isfinite(pj) & np.isfinite(tj)
    if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, _ = pearsonr(pj[mj], tj[mj])
        if np.isfinite(rv): ccle_results.append({'metabolite': ccle_metab_cols[j], 'r': float(rv)})
ccle_results.sort(key=lambda x: x['r'], reverse=True)

print(f'\nCCLE top 20:')
for m in ccle_results[:20]: print(f'  {m["metabolite"][:38]:<40} {m["r"]:>8.3f}')
c03 = sum(1 for m in ccle_results if m['r'] > 0.3)
c05 = sum(1 for m in ccle_results if m['r'] > 0.5)
c07 = sum(1 for m in ccle_results if m['r'] > 0.7)
print(f'CCLE: r>0.3: {c03}, r>0.5: {c05}, r>0.7: {c07}')
print(f'(v10 had: 160/41/1)')

# Shorthouse results
ts = shore_normed[test_idx]
shore_test_has = shore_mask[test_idx]
shore_results = []
if shore_test_has.sum() >= 5:
    sp = shore_preds[shore_test_has]
    st_vals = ts[shore_test_has]
    for j in range(sp.shape[1]):
        pj, tj = sp[:, j], st_vals[:, j]
        mj = np.isfinite(pj) & np.isfinite(tj)
        if mj.sum() > 5 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
            rv, _ = pearsonr(pj[mj], tj[mj])
            if np.isfinite(rv): shore_results.append({'metabolite': shore_metab_cols[j], 'r': float(rv)})
shore_results.sort(key=lambda x: x['r'], reverse=True)

print(f'\nShorthouse top 30:')
for m in shore_results[:30]: print(f'  {m["metabolite"][:38]:<40} {m["r"]:>8.3f}')
s03 = sum(1 for m in shore_results if m['r'] > 0.3)
s05 = sum(1 for m in shore_results if m['r'] > 0.5)
s07 = sum(1 for m in shore_results if m['r'] > 0.7)
print(f'Shorthouse: r>0.3: {s03}/{n_shore_metab}, r>0.5: {s05}, r>0.7: {s07}')
print(f'(Tested on {shore_test_has.sum()} samples)')

results = {
    'experiment': 'metabolic_profile_engine_v12_multitask',
    'changes': 'Multi-task: CCLE (912×225) + Shorthouse (152×500), shared backbone',
    'timestamp': time.strftime('%Y-%m-%d %H:%M'),
    'n_cell_lines': n_cl, 'n_shorthouse': int(n_shore),
    'n_ccle_metab': n_ccle_metab, 'n_shore_metab': n_shore_metab,
    'train_size': n_train, 'test_size': n_cl - n_train,
    'shore_test_n': int(shore_test_has.sum()),
    'best_epoch': best_epoch,
    'ccle': {'r03': c03, 'r05': c05, 'r07': c07, 'top20': ccle_results[:20]},
    'shorthouse': {'r03': s03, 'r05': s05, 'r07': s07, 'top30': shore_results[:30]},
}
with open(os.path.join(SAVE_DIR, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nSaved to {SAVE_DIR}')
from google.colab import runtime; runtime.unassign()
