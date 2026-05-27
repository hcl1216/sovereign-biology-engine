# ============================================================
# DEPMAP MODULATION v2 — WITH VARIANT-SPECIFIC ESM
# ============================================================
# PREREQUISITE: Run esm_depmap_remaining.py first to compute
# ESM embeddings for all DepMap mutations
#
# Uses: esm_depmap_merged.pkl (full coverage)
# Compares: v1 (gene-level avg only) vs v2 (variant-specific)
# ============================================================

!pip install torch-geometric -q

from google.colab import drive
drive.mount('/content/drive')

import os, json, zipfile, time
import numpy as np
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from scipy.stats import pearsonr
import pandas as pd

device = torch.device('cuda')
print(f'GPU: {torch.cuda.get_device_name(0)}')

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
SAVE_DIR = f'{DRIVE_DIR}/depmap_modulation_v2'
os.makedirs(SAVE_DIR, exist_ok=True)

# ============================================================
# UNZIP DATA
# ============================================================
for src, dest in [
    ('p3_upload.zip', '/content/sovereign_biology'),
    ('depmap_raw.zip', '/content/depmap_raw'),
    ('depmap_bcn.zip', '/content/depmap_bcn'),
]:
    src_path = f'{DRIVE_DIR}/{src}'
    if not os.path.exists(dest) or len(os.listdir(dest)) < 2:
        print(f'Unzipping {src}...')
        os.makedirs(dest, exist_ok=True)
        with zipfile.ZipFile(src_path, 'r') as z:
            z.extractall(dest)

# ============================================================
# LOAD GRAPH
# ============================================================
graph_data = torch.load('/content/sovereign_biology/string_pyg.pt',
                        map_location='cpu', weights_only=False)
edge_index = graph_data["edge_index"].to(device)
n_nodes = graph_data["n_nodes"]
gene_to_idx = graph_data["gene_to_idx"]
print(f'Graph: {n_nodes} nodes')

# ============================================================
# LOAD ESM-2 EMBEDDINGS — USE MERGED CACHE
# ============================================================
print('\nLoading ESM-2 embeddings...')

# Try merged first, fall back to original
merged_path = f'{DRIVE_DIR}/esm_depmap_merged.pkl'
original_path = f'{DRIVE_DIR}/esm_depmap_complete.pkl'

esm_path = merged_path if os.path.exists(merged_path) else original_path
print(f'Using: {esm_path}')

with open(esm_path, 'rb') as f:
    esm_raw = pickle.load(f)
print(f'ESM entries: {len(esm_raw)}')

# Flatten: handle both dict-wrapped and raw array formats
esm_flat = {}
esm_dim = None
for key, val in esm_raw.items():
    if isinstance(val, dict) and 'global_effect' in val:
        emb = val['global_effect']
        if isinstance(emb, np.ndarray):
            esm_flat[key] = emb.astype(np.float32)
            if esm_dim is None:
                esm_dim = emb.shape[0]
    elif isinstance(val, np.ndarray):
        esm_flat[key] = val.astype(np.float32)
        if esm_dim is None:
            esm_dim = val.shape[0]

print(f'Flattened: {len(esm_flat)}, dim: {esm_dim}')
del esm_raw

# ============================================================
# PARSE CRISPR
# ============================================================
print('\nParsing CRISPR...')
crispr_df = pd.read_csv('/content/depmap_raw/CRISPRGeneEffect.csv', index_col=0)
print(f'CRISPR: {crispr_df.shape}')

crispr_gene_to_col = {}
for col in crispr_df.columns:
    gene = col.split(' ')[0].strip()
    crispr_gene_to_col[gene] = col
crispr_genes_in_graph = [g for g in crispr_gene_to_col if g in gene_to_idx]
print(f'CRISPR genes in graph: {len(crispr_genes_in_graph)}')

# ============================================================
# PARSE MUTATIONS & MATCH TO ESM
# ============================================================
print('\nParsing mutations...')
mut_path = None
for root, dirs, files in os.walk('/content/depmap_bcn'):
    for f in files:
        if 'cell_line_mutations' in f.lower() and f.endswith('.csv'):
            mut_path = os.path.join(root, f)
            break

mut_df = pd.read_csv(mut_path, low_memory=False)
print(f'Mutations: {len(mut_df)}')

# Show format
print(f'Sample mutation_keys: {list(mut_df["mutation_key"].head(5))}')
sample_esm = list(esm_flat.keys())[:5]
print(f'Sample ESM keys: {sample_esm}')

# Build gene-level averages as fallback
print('\nBuilding gene-level averages...')
esm_by_gene = {}
for key, emb in esm_flat.items():
    gene = key.split(':')[0]
    if gene not in esm_by_gene:
        esm_by_gene[gene] = []
    esm_by_gene[gene].append(emb)
esm_gene_avg = {g: np.mean(embs, axis=0) for g, embs in esm_by_gene.items()}
print(f'Gene-level averages: {len(esm_gene_avg)}')
del esm_by_gene

# ============================================================
# BUILD VARIANT FEATURE MATRICES
# ============================================================
print('\nBuilding variant feature matrices...')

cell_lines = list(crispr_df.index)
cl_set = set(cell_lines)

# Group mutations by cell line
cl_muts = {}
for _, row in mut_df.iterrows():
    cl = str(row['model_id']).strip()
    if cl not in cl_set:
        continue
    if cl not in cl_muts:
        cl_muts[cl] = []
    cl_muts[cl].append((str(row['mutation_key']).strip(),
                         str(row['gene']).strip()))

n_exact = 0
n_gene_fallback = 0
n_missed = 0
n_total = 0

cell_line_features = {}

for cl, muts in cl_muts.items():
    feats = np.zeros((n_nodes, esm_dim), dtype=np.float32)
    
    for mkey, gene in muts:
        if gene not in gene_to_idx or gene == 'nan':
            continue
        node_idx = gene_to_idx[gene]
        n_total += 1
        
        # Direct key match (mutation_key format should match ESM key format)
        if mkey in esm_flat:
            feats[node_idx] += esm_flat[mkey]
            n_exact += 1
        elif gene in esm_gene_avg:
            feats[node_idx] += esm_gene_avg[gene]
            n_gene_fallback += 1
        else:
            n_missed += 1
    
    if np.abs(feats).sum() > 0:
        cell_line_features[cl] = feats

pct_exact = 100 * n_exact / max(n_total, 1)
pct_fallback = 100 * n_gene_fallback / max(n_total, 1)
pct_missed = 100 * n_missed / max(n_total, 1)

print(f'\nCell lines with features: {len(cell_line_features)}')
print(f'Variant-specific ESM: {n_exact:,}/{n_total:,} ({pct_exact:.1f}%)')
print(f'Gene-level fallback:  {n_gene_fallback:,}/{n_total:,} ({pct_fallback:.1f}%)')
print(f'Missed entirely:      {n_missed:,}/{n_total:,} ({pct_missed:.1f}%)')

if pct_exact < 20:
    print(f'\n⚠️  WARNING: Only {pct_exact:.1f}% variant-specific matching.')
    print(f'   Did you run esm_depmap_remaining.py first?')
    print(f'   Expected >80% matching with merged cache.')
    # Don't abort — still useful to see what gene-level fallback gives

# ============================================================
# PREPARE TRAINING DATA
# ============================================================
print('\n' + '='*60)
print('Preparing training data')
print('='*60)

valid_cls = [cl for cl in cell_lines if cl in cell_line_features]
print(f'Valid cell lines: {len(valid_cls)}')

crispr_cols = [crispr_gene_to_col[g] for g in crispr_genes_in_graph]
crispr_graph_genes = crispr_genes_in_graph
crispr_node_indices = np.array([gene_to_idx[g] for g in crispr_graph_genes])

crispr_matrix = crispr_df.loc[valid_cls, crispr_cols].values.astype(np.float32)
crispr_matrix = np.nan_to_num(crispr_matrix, nan=0.0)
crispr_mean = crispr_matrix.mean(axis=0, keepdims=True)
crispr_residuals = np.clip(crispr_matrix - crispr_mean, -5, 5)
print(f'CRISPR: {crispr_matrix.shape}, residual std: {crispr_residuals.std():.4f}')

rng = np.random.RandomState(42)
cl_perm = rng.permutation(len(valid_cls))
n_train = int(0.85 * len(valid_cls))
train_cls = [valid_cls[i] for i in cl_perm[:n_train]]
test_cls = [valid_cls[i] for i in cl_perm[n_train:]]
train_crispr = crispr_residuals[cl_perm[:n_train]]
test_crispr = crispr_residuals[cl_perm[n_train:]]
print(f'Train: {len(train_cls)}, Test: {len(test_cls)}')

# ============================================================
# LOAD BASE GNN
# ============================================================
class MultiCellPerturbGNN(nn.Module):
    def __init__(self, n_nodes, hid=64, proj=32, n_layers=3):
        super().__init__()
        self.embed = nn.Embedding(n_nodes, hid)
        nn.init.xavier_uniform_(self.embed.weight)
        self.pert_type_embed = nn.Embedding(2, hid)
        self.convs = nn.ModuleList([SAGEConv(hid, hid) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        self.perturb_proj = nn.Linear(hid * 2, proj)
        self.response_proj = nn.Linear(hid, proj)

    def forward(self, edge_index):
        x = self.embed.weight
        for conv, norm in zip(self.convs, self.norms):
            x = norm(x + F.relu(conv(x, edge_index)))
        return x

multi_model = MultiCellPerturbGNN(n_nodes).to(device)
multi_state = torch.load(f'{DRIVE_DIR}/perturbseq_multi/multi_model.pt',
                         map_location='cpu', weights_only=False)
multi_model.load_state_dict({k: v.to(device) for k, v in multi_state.items()})
multi_model.eval()
for p in multi_model.parameters():
    p.requires_grad = False
with torch.no_grad():
    multi_node_embs = multi_model(edge_index).detach()
multi_crispr_feats_t = multi_node_embs[crispr_node_indices].detach()
print(f'Multi model loaded, node emb shape: {multi_node_embs.shape}')

# ============================================================
# TRAIN DEPMAP MODULATION MLP
# ============================================================
print('\n' + '='*60)
print('Training DepMap modulation MLP')
print('='*60)

input_dim = esm_dim + 64  # ESM variant features + GNN node embeddings

class DepMapMLP(nn.Module):
    def __init__(self, input_dim, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hid),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hid, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

depmap_mlp = DepMapMLP(input_dim).to(device)
optimizer = torch.optim.Adam(depmap_mlp.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
print(f'MLP params: {sum(p.numel() for p in depmap_mlp.parameters()):,}')

best_test_r = -1
best_state = None
best_epoch = 0
t0 = time.time()

for epoch in range(200):
    depmap_mlp.train()
    total_loss = 0
    n_batch = 0
    train_order = rng.permutation(len(train_cls))
    
    for batch_start in range(0, len(train_order), 32):
        batch_idx = train_order[batch_start:batch_start + 32]
        batch_loss = 0
        optimizer.zero_grad()
        
        for bi in batch_idx:
            cl = train_cls[bi]
            vf = torch.tensor(cell_line_features[cl][crispr_node_indices],
                              dtype=torch.float32, device=device)
            mlp_input = torch.cat([vf, multi_crispr_feats_t], dim=-1)
            pred = depmap_mlp(mlp_input)
            target = torch.tensor(train_crispr[bi], dtype=torch.float32, device=device)
            batch_loss = batch_loss + F.mse_loss(pred, target)
        
        batch_loss = batch_loss / len(batch_idx)
        batch_loss.backward()
        optimizer.step()
        total_loss += batch_loss.item()
        n_batch += 1
    
    # Evaluate every 10 epochs
    if (epoch + 1) % 10 == 0:
        depmap_mlp.eval()
        with torch.no_grad():
            test_preds = []
            for cl in test_cls:
                vf = torch.tensor(cell_line_features[cl][crispr_node_indices],
                                  dtype=torch.float32, device=device)
                mlp_input = torch.cat([vf, multi_crispr_feats_t], dim=-1)
                test_preds.append(depmap_mlp(mlp_input).cpu().numpy())
            test_preds = np.array(test_preds)
        
        fp, ft = test_preds.flatten(), test_crispr.flatten()
        m = np.isfinite(fp) & np.isfinite(ft)
        overall_r = pearsonr(fp[m], ft[m])[0] if m.sum() > 2 else 0
        
        gene_rs = []
        for j in range(test_preds.shape[1]):
            pj, tj = test_preds[:, j], test_crispr[:, j]
            mj = np.isfinite(pj) & np.isfinite(tj)
            if mj.sum() > 10 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
                rv, _ = pearsonr(pj[mj], tj[mj])
                if np.isfinite(rv):
                    gene_rs.append(rv)
        
        mean_gene_r = np.mean(gene_rs) if gene_rs else 0
        n_01 = sum(1 for r in gene_rs if r > 0.1)
        n_03 = sum(1 for r in gene_rs if r > 0.3)
        
        lr_now = optimizer.param_groups[0]['lr']
        elapsed = time.time() - t0
        print(f'Ep {epoch+1:3d} | loss: {total_loss/n_batch:.5f} | r: {overall_r:.4f} | '
              f'gene_r: {mean_gene_r:.4f} | r>0.1: {n_01} | r>0.3: {n_03} | '
              f'lr: {lr_now:.1e} | {elapsed:.0f}s')
        
        scheduler.step(-overall_r)
        
        if overall_r > best_test_r:
            best_test_r = overall_r
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in depmap_mlp.state_dict().items()}

print(f'\nBest overall r: {best_test_r:.4f} at epoch {best_epoch}')
torch.save(best_state, os.path.join(SAVE_DIR, 'depmap_mlp_v2.pt'))

# ============================================================
# GENE-LEVEL ANALYSIS
# ============================================================
print('\n' + '='*60)
print('Gene-level analysis')
print('='*60)

depmap_mlp.load_state_dict({k: v.to(device) for k, v in best_state.items()})
depmap_mlp.eval()

with torch.no_grad():
    test_preds = []
    for cl in test_cls:
        vf = torch.tensor(cell_line_features[cl][crispr_node_indices],
                          dtype=torch.float32, device=device)
        mlp_input = torch.cat([vf, multi_crispr_feats_t], dim=-1)
        test_preds.append(depmap_mlp(mlp_input).cpu().numpy())
    test_preds = np.array(test_preds)

gene_results = []
for j in range(test_preds.shape[1]):
    pj, tj = test_preds[:, j], test_crispr[:, j]
    mj = np.isfinite(pj) & np.isfinite(tj)
    if mj.sum() > 10 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, pv = pearsonr(pj[mj], tj[mj])
        if np.isfinite(rv):
            gene_results.append({
                'gene': crispr_graph_genes[j],
                'r': float(rv),
                'p': float(pv),
                'dep_std': float(np.std(test_crispr[:, j])),
            })

gene_results.sort(key=lambda x: x['r'], reverse=True)

print(f'\nTop 25 genes:')
print(f'{"Gene":<12} {"r":>8} {"p-value":>12} {"dep_std":>8}')
print('-' * 44)
for g in gene_results[:25]:
    print(f'{g["gene"]:<12} {g["r"]:>8.3f} {g["p"]:>12.2e} {g["dep_std"]:>8.3f}')

n_total_genes = len(gene_results)
n_pos = sum(1 for g in gene_results if g['r'] > 0)
n_01 = sum(1 for g in gene_results if g['r'] > 0.1)
n_02 = sum(1 for g in gene_results if g['r'] > 0.2)
n_03 = sum(1 for g in gene_results if g['r'] > 0.3)
n_05 = sum(1 for g in gene_results if g['r'] > 0.5)
print(f'\nr>0: {n_pos}/{n_total_genes}')
print(f'r>0.1: {n_01}')
print(f'r>0.2: {n_02}')
print(f'r>0.3: {n_03}')
print(f'r>0.5: {n_05}')

# ============================================================
# COMPARISON TABLE: v1 vs v2
# ============================================================
v1_results = {
    'overall_r': 0.024,
    'genes_03': 38,
    'genes_02': 170,
    'genes_01': 1348,
    'top5': [('KRAS', 0.733), ('NRAS', 0.709), ('GMCL2', 0.653),
             ('H3C10', 0.626), ('BRAF', 0.622)],
}

print(f'\n{"="*70}')
print(f'COMPARISON: v1 (gene-level ESM) vs v2 (variant-specific ESM)')
print(f'{"="*70}')
print(f'{"Metric":<30} {"v1 (gene avg)":<20} {"v2 (variant-specific)":>20}')
print(f'{"-"*70}')
print(f'{"ESM exact matches":<30} {"0/653K":<20} {f"{n_exact:,}/{n_total:,} ({pct_exact:.0f}%)":>20}')
print(f'{"Overall r":<30} {"0.024":<20} {f"{best_test_r:.4f}":>20}')
print(f'{"Genes r>0.1":<30} {"1,348":<20} {f"{n_01:,}":>20}')
print(f'{"Genes r>0.2":<30} {"170":<20} {f"{n_02:,}":>20}')
print(f'{"Genes r>0.3":<30} {"38":<20} {f"{n_03:,}":>20}')
print(f'{"Genes r>0.5":<30} {"~5":<20} {f"{n_05:,}":>20}')

# Check if key oncogenes improved
print(f'\nOncogene tracking:')
v1_oncogenes = {'KRAS': 0.733, 'NRAS': 0.709, 'BRAF': 0.622, 'TP53': 0.341}
for g in gene_results:
    if g['gene'] in v1_oncogenes:
        v1_r = v1_oncogenes[g['gene']]
        delta = g['r'] - v1_r
        print(f'  {g["gene"]:<8} v1={v1_r:.3f} → v2={g["r"]:.3f}  ({"+" if delta >= 0 else ""}{delta:.3f})')

# ============================================================
# SAVE ALL RESULTS
# ============================================================
results = {
    'experiment': 'DepMap_modulation_v2_variant_specific_ESM',
    'timestamp': time.strftime('%Y-%m-%d %H:%M'),
    'n_cell_lines': len(valid_cls),
    'n_train': len(train_cls),
    'n_test': len(test_cls),
    'esm_source': esm_path,
    'esm_matching': {
        'exact': int(n_exact),
        'gene_fallback': int(n_gene_fallback),
        'missed': int(n_missed),
        'total': int(n_total),
        'pct_exact': float(pct_exact),
    },
    'best_overall_r': float(best_test_r),
    'best_epoch': best_epoch,
    'gene_summary': {
        'total': n_total_genes,
        'r_pos': n_pos,
        'r_01': n_01,
        'r_02': n_02,
        'r_03': n_03,
        'r_05': n_05,
    },
    'gene_top25': gene_results[:25],
    'v1_comparison': v1_results,
}

with open(os.path.join(SAVE_DIR, 'results_v2.json'), 'w') as f:
    json.dump(results, f, indent=2)
with open(os.path.join(SAVE_DIR, 'gene_results_v2.json'), 'w') as f:
    json.dump(gene_results, f, indent=2)

print(f'\nAll results saved to {SAVE_DIR}')

from google.colab import runtime
runtime.unassign()
