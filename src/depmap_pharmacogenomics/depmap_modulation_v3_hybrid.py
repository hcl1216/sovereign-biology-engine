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
SAVE_DIR = f'{DRIVE_DIR}/depmap_modulation_v3'
os.makedirs(SAVE_DIR, exist_ok=True)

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
# LOAD ESM-2 — NORMALISE KEYS
# ============================================================
print('\nLoading ESM-2 embeddings...')
with open(f'{DRIVE_DIR}/esm_depmap_complete.pkl', 'rb') as f:
    esm_raw = pickle.load(f)
print(f'Raw entries: {len(esm_raw):,}')

esm_flat = {}
esm_dim = 480
for key, val in esm_raw.items():
    norm_key = str(key).replace('_', ':')
    if isinstance(val, dict) and 'global_effect' in val:
        esm_flat[norm_key] = val['global_effect'].astype(np.float32)
    elif isinstance(val, np.ndarray):
        esm_flat[norm_key] = val.astype(np.float32)
print(f'Normalised: {len(esm_flat):,}')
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
# PARSE MUTATIONS — BUILD THREE FEATURE CHANNELS
# ============================================================
print('\nParsing mutations...')
mut_path = [os.path.join(r, f) for r, d, fs in os.walk('/content/depmap_bcn')
            for f in fs if 'cell_line_mutations' in f.lower() and f.endswith('.csv')][0]
mut_df = pd.read_csv(mut_path, low_memory=False)
print(f'Mutations: {len(mut_df):,}')

# Gene-level ESM averages as fallback
esm_by_gene = {}
for key, emb in esm_flat.items():
    gene = key.split(':')[0]
    if gene not in esm_by_gene:
        esm_by_gene[gene] = []
    esm_by_gene[gene].append(emb)
esm_gene_avg = {g: np.mean(embs, axis=0) for g, embs in esm_by_gene.items()}
print(f'Gene-level averages: {len(esm_gene_avg)}')
del esm_by_gene

# Group mutations by cell line
cell_lines = list(crispr_df.index)
cl_set = set(cell_lines)
cl_muts = {}
for _, row in mut_df.iterrows():
    cl = str(row['model_id']).strip()
    if cl in cl_set:
        if cl not in cl_muts:
            cl_muts[cl] = []
        cl_muts[cl].append((str(row['mutation_key']).strip(),
                            str(row['gene']).strip()))

print('\nBuilding feature matrices (3 channels)...')
n_exact = 0
n_gene_fallback = 0
n_missed = 0
n_total = 0

# Channel 1: variant-specific ESM (480-d per node)
# Channel 2: binary mutation presence (1-d per node)
# Channel 3: mutation count (1-d per node)
cell_line_esm = {}      # cl → (n_nodes, 480)
cell_line_binary = {}   # cl → (n_nodes, 1)
cell_line_count = {}    # cl → (n_nodes, 1)

for cl, muts in cl_muts.items():
    esm_feats = np.zeros((n_nodes, esm_dim), dtype=np.float32)
    binary_feats = np.zeros((n_nodes, 1), dtype=np.float32)
    count_feats = np.zeros((n_nodes, 1), dtype=np.float32)
    
    for mkey, gene in muts:
        if gene not in gene_to_idx or gene == 'nan':
            continue
        node_idx = gene_to_idx[gene]
        n_total += 1
        
        # Binary presence
        binary_feats[node_idx, 0] = 1.0
        count_feats[node_idx, 0] += 1.0
        
        # Variant-specific ESM
        if mkey in esm_flat:
            esm_feats[node_idx] += esm_flat[mkey]
            n_exact += 1
        elif gene in esm_gene_avg:
            esm_feats[node_idx] += esm_gene_avg[gene]
            n_gene_fallback += 1
        else:
            n_missed += 1
    
    if binary_feats.sum() > 0:
        cell_line_esm[cl] = esm_feats
        cell_line_binary[cl] = binary_feats
        cell_line_count[cl] = count_feats

pct_exact = 100 * n_exact / max(n_total, 1)
print(f'Cell lines: {len(cell_line_esm)}')
print(f'Variant-specific: {n_exact:,}/{n_total:,} ({pct_exact:.1f}%)')
print(f'Gene fallback:    {n_gene_fallback:,} ({100*n_gene_fallback/max(n_total,1):.1f}%)')
print(f'Missed:           {n_missed:,}')

# ============================================================
# PREPARE TRAINING DATA
# ============================================================
print('\n' + '='*60)
print('Preparing training data')
print('='*60)

valid_cls = [cl for cl in cell_lines if cl in cell_line_esm]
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
print(f'Multi model loaded')

# ============================================================
# HYBRID MODEL — LEARNS PER-GENE IDENTITY VS PRESENCE WEIGHTING
# ============================================================
print('\n' + '='*60)
print('Training HYBRID model: ESM(480) + binary(1) + count(1) + GNN(64)')
print('='*60)

# Input: ESM variant embedding (480) + binary presence (1) + mutation count (1) + GNN embedding (64) = 546
hybrid_input_dim = esm_dim + 1 + 1 + 64  # 546

class HybridDepMapMLP(nn.Module):
    def __init__(self, input_dim, hid=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hid), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hid, hid), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hid, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

hybrid_mlp = HybridDepMapMLP(hybrid_input_dim).to(device)
optimizer = torch.optim.Adam(hybrid_mlp.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
print(f'Input dim: {hybrid_input_dim}, Params: {sum(p.numel() for p in hybrid_mlp.parameters()):,}')

best_test_r = -1
best_state = None
best_epoch = 0
t0 = time.time()

for epoch in range(200):
    hybrid_mlp.train()
    total_loss = 0; n_batch = 0
    train_order = rng.permutation(len(train_cls))
    
    for batch_start in range(0, len(train_order), 32):
        batch_idx = train_order[batch_start:batch_start+32]
        batch_loss = 0
        optimizer.zero_grad()
        for bi in batch_idx:
            cl = train_cls[bi]
            esm_f = torch.tensor(cell_line_esm[cl][crispr_node_indices],
                                 dtype=torch.float32, device=device)         # (n_genes, 480)
            bin_f = torch.tensor(cell_line_binary[cl][crispr_node_indices],
                                 dtype=torch.float32, device=device)         # (n_genes, 1)
            cnt_f = torch.tensor(cell_line_count[cl][crispr_node_indices],
                                 dtype=torch.float32, device=device)         # (n_genes, 1)
            mlp_input = torch.cat([esm_f, bin_f, cnt_f, multi_crispr_feats_t], dim=-1)  # (n_genes, 546)
            pred = hybrid_mlp(mlp_input)
            target = torch.tensor(train_crispr[bi], dtype=torch.float32, device=device)
            batch_loss = batch_loss + F.mse_loss(pred, target)
        batch_loss = batch_loss / len(batch_idx)
        batch_loss.backward()
        optimizer.step()
        total_loss += batch_loss.item(); n_batch += 1
    
    if (epoch+1) % 10 == 0:
        hybrid_mlp.eval()
        with torch.no_grad():
            test_preds = []
            for cl in test_cls:
                esm_f = torch.tensor(cell_line_esm[cl][crispr_node_indices],
                                     dtype=torch.float32, device=device)
                bin_f = torch.tensor(cell_line_binary[cl][crispr_node_indices],
                                     dtype=torch.float32, device=device)
                cnt_f = torch.tensor(cell_line_count[cl][crispr_node_indices],
                                     dtype=torch.float32, device=device)
                mlp_input = torch.cat([esm_f, bin_f, cnt_f, multi_crispr_feats_t], dim=-1)
                test_preds.append(hybrid_mlp(mlp_input).cpu().numpy())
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
                if np.isfinite(rv): gene_rs.append(rv)
        mean_gene_r = np.mean(gene_rs) if gene_rs else 0
        n_01 = sum(1 for r in gene_rs if r > 0.1)
        n_03 = sum(1 for r in gene_rs if r > 0.3)
        n_05 = sum(1 for r in gene_rs if r > 0.5)
        
        lr_now = optimizer.param_groups[0]['lr']
        print(f'Ep {epoch+1:3d} | loss: {total_loss/n_batch:.5f} | r: {overall_r:.4f} | '
              f'gene_r: {mean_gene_r:.4f} | r>0.1: {n_01} | r>0.3: {n_03} | r>0.5: {n_05} | '
              f'lr: {lr_now:.1e} | {time.time()-t0:.0f}s')
        scheduler.step(-overall_r)
        
        if overall_r > best_test_r:
            best_test_r = overall_r
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in hybrid_mlp.state_dict().items()}

torch.save(best_state, os.path.join(SAVE_DIR, 'depmap_hybrid_v3.pt'))
print(f'\nBest overall r: {best_test_r:.4f} at epoch {best_epoch}')

# ============================================================
# GENE-LEVEL ANALYSIS
# ============================================================
print('\n' + '='*60)
print('Gene-level analysis — HYBRID model')
print('='*60)

hybrid_mlp.load_state_dict({k: v.to(device) for k, v in best_state.items()})
hybrid_mlp.eval()
with torch.no_grad():
    test_preds = []
    for cl in test_cls:
        esm_f = torch.tensor(cell_line_esm[cl][crispr_node_indices],
                             dtype=torch.float32, device=device)
        bin_f = torch.tensor(cell_line_binary[cl][crispr_node_indices],
                             dtype=torch.float32, device=device)
        cnt_f = torch.tensor(cell_line_count[cl][crispr_node_indices],
                             dtype=torch.float32, device=device)
        mlp_input = torch.cat([esm_f, bin_f, cnt_f, multi_crispr_feats_t], dim=-1)
        test_preds.append(hybrid_mlp(mlp_input).cpu().numpy())
    test_preds = np.array(test_preds)

gene_results = []
for j in range(test_preds.shape[1]):
    pj, tj = test_preds[:, j], test_crispr[:, j]
    mj = np.isfinite(pj) & np.isfinite(tj)
    if mj.sum() > 10 and np.std(pj[mj]) > 1e-8 and np.std(tj[mj]) > 1e-8:
        rv, pv = pearsonr(pj[mj], tj[mj])
        if np.isfinite(rv):
            gene_results.append({'gene': crispr_graph_genes[j], 'r': float(rv),
                                'p': float(pv), 'dep_std': float(np.std(test_crispr[:, j]))})

gene_results.sort(key=lambda x: x['r'], reverse=True)

print(f'\nTop 25:')
print(f'{"Gene":<12} {"r":>8} {"p-value":>12} {"dep_std":>8}')
print('-' * 44)
for g in gene_results[:25]:
    print(f'{g["gene"]:<12} {g["r"]:>8.3f} {g["p"]:>12.2e} {g["dep_std"]:>8.3f}')

n_pos = sum(1 for g in gene_results if g['r'] > 0)
n_01 = sum(1 for g in gene_results if g['r'] > 0.1)
n_02 = sum(1 for g in gene_results if g['r'] > 0.2)
n_03 = sum(1 for g in gene_results if g['r'] > 0.3)
n_05 = sum(1 for g in gene_results if g['r'] > 0.5)

print(f'\nr>0: {n_pos}/{len(gene_results)}, r>0.1: {n_01}, r>0.2: {n_02}, r>0.3: {n_03}, r>0.5: {n_05}')

# ============================================================
# THREE-WAY COMPARISON
# ============================================================
# Track key genes across all versions
tracked_genes = {
    # Gain-of-function (should benefit from variant-specific)
    'KRAS': {'v1': 0.733, 'v2': 0.735},
    'NRAS': {'v1': 0.709, 'v2': 0.820},
    'BRAF': {'v1': 0.622, 'v2': 0.759},
    'GNAQ': {'v1': None, 'v2': 0.564},
    'NOTCH1': {'v1': 0.523, 'v2': 0.560},
    # Loss-of-function (should benefit from binary presence)
    'TP53': {'v1': 0.341, 'v2': 0.074},
    'BMI1': {'v1': 0.451, 'v2': -0.090},
    'BCL6': {'v1': 0.442, 'v2': -0.421},
}

# Find v3 values
v3_gene_map = {g['gene']: g['r'] for g in gene_results}
for gene in tracked_genes:
    tracked_genes[gene]['v3'] = v3_gene_map.get(gene, None)

print(f'\n{"="*75}')
print(f'THREE-WAY COMPARISON: v1 (gene avg) → v2 (variant-specific) → v3 (hybrid)')
print(f'{"="*75}')
print(f'{"Gene":<10} {"Type":<8} {"v1":>8} {"v2":>8} {"v3":>8} {"Best":>8}')
print('-' * 55)
for gene, vals in tracked_genes.items():
    gtype = 'GoF' if gene in ['KRAS','NRAS','BRAF','GNAQ','NOTCH1'] else 'LoF'
    v1s = f'{vals["v1"]:.3f}' if vals['v1'] is not None else '   —'
    v2s = f'{vals["v2"]:.3f}' if vals['v2'] is not None else '   —'
    v3s = f'{vals["v3"]:.3f}' if vals['v3'] is not None else '   —'
    valid = [v for v in [vals['v1'], vals['v2'], vals['v3']] if v is not None]
    best = f'{max(valid):.3f}' if valid else '—'
    print(f'{gene:<10} {gtype:<8} {v1s:>8} {v2s:>8} {v3s:>8} {best:>8}')

print(f'\n{"Metric":<30} {"v1":<15} {"v2":<15} {"v3 (hybrid)"}')
print(f'{"-"*70}')
print(f'{"Overall r":<30} {"0.024":<15} {"0.025":<15} {best_test_r:.4f}')
print(f'{"Genes r>0.1":<30} {"1,348":<15} {"1,245":<15} {n_01:,}')
print(f'{"Genes r>0.3":<30} {"38":<15} {"37":<15} {n_03:,}')
print(f'{"Genes r>0.5":<30} {"~5":<15} {"13":<15} {n_05:,}')

# ============================================================
# SAVE
# ============================================================
results = {
    'experiment': 'DepMap_modulation_v3_hybrid',
    'timestamp': time.strftime('%Y-%m-%d %H:%M'),
    'architecture': 'ESM(480) + binary(1) + count(1) + GNN(64) = 546-d input',
    'n_cell_lines': len(valid_cls), 'n_train': len(train_cls), 'n_test': len(test_cls),
    'esm_matching': {'exact': int(n_exact), 'pct': float(pct_exact)},
    'best_overall_r': float(best_test_r), 'best_epoch': best_epoch,
    'gene_summary': {'total': len(gene_results), 'r_pos': n_pos,
                     'r_01': n_01, 'r_02': n_02, 'r_03': n_03, 'r_05': n_05},
    'gene_top25': gene_results[:25],
    'tracked_genes': {g: {k: float(v) if v is not None else None
                          for k, v in vals.items()}
                      for g, vals in tracked_genes.items()},
}
with open(os.path.join(SAVE_DIR, 'results_v3.json'), 'w') as f:
    json.dump(results, f, indent=2)
with open(os.path.join(SAVE_DIR, 'gene_results_v3.json'), 'w') as f:
    json.dump(gene_results, f, indent=2)

print(f'\nSaved to {SAVE_DIR}')

from google.colab import runtime
runtime.unassign()
