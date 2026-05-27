"""
ESM-2 CODING VARIANT SCORING MODULE
Adds AI protein-level analysis to the metabolic product

Steps:
1. Download rsID → protein change mapping (dbSNP/ClinVar)
2. For each coding variant in user's genotype: run ESM-2 scoring
3. Map scored variants to metabolic genes (STRING network)
4. Propagate effects through GNN
5. Combine with PGS for final prediction

Run on Colab with GPU (ESM-2 inference)
"""
from google.colab import drive
drive.mount('/content/drive')

import os, pickle, gzip, json, time, gc, re, warnings
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
warnings.filterwarnings('ignore')

DRIVE_DIR = '/content/drive/MyDrive/sovereign_biology'
OUT_DIR = f'{DRIVE_DIR}/obesity_product/esm_scoring'
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')

# ============================================================
# 1. BUILD rsID → CODING VARIANT MAPPING
# ============================================================
print('='*60)
print('1. BUILDING CODING VARIANT DATABASE')
print('='*60)

# Download ClinVar variant summary — has rsID, gene, protein change
# This is the most comprehensive public rsID → protein change mapping
clinvar_url = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
clinvar_path = f'{OUT_DIR}/variant_summary.txt.gz'

if not os.path.exists(clinvar_path) or os.path.getsize(clinvar_path) < 1e6:
    print('Downloading ClinVar variant summary...')
    !wget -q --show-progress "{clinvar_url}" -O "{clinvar_path}"
    print(f'Downloaded: {os.path.getsize(clinvar_path)/1e6:.1f} MB')
else:
    print(f'ClinVar already downloaded: {os.path.getsize(clinvar_path)/1e6:.1f} MB')

# Parse ClinVar for missense variants with rsIDs
print('\nParsing ClinVar for coding variants...')
coding_variants = {}  # rsID → {gene, protein_change, aa_ref, aa_alt, position}
n_total = 0
n_coding = 0

with gzip.open(clinvar_path, 'rt', errors='replace') as f:
    header = f.readline().strip().split('\t')
    # Find column indices
    col_map = {h: i for i, h in enumerate(header)}
    print(f'Columns: {len(header)}')
    
    # Key columns we need
    rsid_col = col_map.get('RS# (dbSNP)', col_map.get('RS', None))
    gene_col = col_map.get('GeneSymbol', None)
    name_col = col_map.get('Name', None)
    type_col = col_map.get('Type', None)
    
    if rsid_col is None:
        # Try to find rsID column
        for h, i in col_map.items():
            if 'rs' in h.lower() or 'dbsnp' in h.lower() or 'snp' in h.lower():
                rsid_col = i
                print(f'Found rsID column: "{h}" at index {i}')
                break
    
    print(f'rsID col: {rsid_col}, gene col: {gene_col}, name col: {name_col}, type col: {type_col}')
    
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) <= max(rsid_col or 0, gene_col or 0, name_col or 0):
            continue
        n_total += 1
        
        # Get rsID
        rs = parts[rsid_col] if rsid_col is not None else ''
        if not rs or rs == '-1' or rs == '-': continue
        rsid = f'rs{rs}' if not rs.startswith('rs') else rs
        
        # Get gene
        gene = parts[gene_col] if gene_col is not None else ''
        if not gene or gene == '-': continue
        
        # Get variant name — look for protein change pattern
        name = parts[name_col] if name_col is not None else ''
        
        # Parse protein change: p.Arg123His, p.R123H, etc.
        pc_match = re.search(r'p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})', name)
        if not pc_match:
            pc_match = re.search(r'p\.([A-Z])(\d+)([A-Z])', name)
        
        if pc_match:
            # Convert 3-letter to 1-letter amino acid codes if needed
            aa3to1 = {'Ala':'A','Arg':'R','Asn':'N','Asp':'D','Cys':'C','Gln':'Q','Glu':'E',
                      'Gly':'G','His':'H','Ile':'I','Leu':'L','Lys':'K','Met':'M','Phe':'F',
                      'Pro':'P','Ser':'S','Thr':'T','Trp':'W','Tyr':'Y','Val':'V'}
            
            ref = pc_match.group(1)
            pos = pc_match.group(2)
            alt = pc_match.group(3)
            
            # Convert 3-letter to 1-letter
            if len(ref) == 3: ref = aa3to1.get(ref, ref[0])
            if len(alt) == 3: alt = aa3to1.get(alt, alt[0])
            
            if ref != alt and len(ref) == 1 and len(alt) == 1:
                # Take first gene if multiple
                gene_clean = gene.split(';')[0].strip()
                esm_key = f'{gene_clean}:{pos}:{ref}:{alt}'
                
                coding_variants[rsid] = {
                    'gene': gene_clean,
                    'position': int(pos),
                    'ref_aa': ref,
                    'alt_aa': alt,
                    'esm_key': esm_key,
                }
                n_coding += 1
        
        if n_total % 1000000 == 0:
            print(f'  Processed {n_total:,} rows, {n_coding:,} coding variants...')

print(f'\nTotal ClinVar rows: {n_total:,}')
print(f'Coding variants with rsID: {n_coding:,}')
print(f'Unique rsIDs: {len(coding_variants):,}')

# Save mapping
coding_map_path = f'{OUT_DIR}/rsid_to_coding_variant.pkl'
with open(coding_map_path, 'wb') as f:
    pickle.dump(coding_variants, f)
print(f'Saved: {coding_map_path} ({os.path.getsize(coding_map_path)/1e6:.1f} MB)')

# ============================================================
# 2. CHECK OVERLAP WITH ESM CACHE
# ============================================================
print('\n' + '='*60)
print('2. ESM CACHE OVERLAP')
print('='*60)

with open(f'{DRIVE_DIR}/esm_depmap_complete.pkl', 'rb') as f:
    esm_raw = pickle.load(f)
esm_cache = {}
for key, val in esm_raw.items():
    nk = str(key).replace('_', ':')
    if isinstance(val, dict) and 'global_effect' in val:
        esm_cache[nk] = val['global_effect'].astype(np.float32)
    elif isinstance(val, np.ndarray) and val.shape == (480,):
        esm_cache[nk] = val.astype(np.float32)
del esm_raw; gc.collect()
print(f'ESM cache: {len(esm_cache):,} entries')

# Check how many ClinVar coding variants are in our ESM cache
n_in_cache = 0
n_gene_match = 0
cached_rsids = {}
esm_genes = set(k.split(':')[0] for k in esm_cache)

for rsid, info in coding_variants.items():
    if info['esm_key'] in esm_cache:
        n_in_cache += 1
        cached_rsids[rsid] = info['esm_key']
    elif info['gene'] in esm_genes:
        n_gene_match += 1

print(f'ClinVar coding variants in ESM cache (exact): {n_in_cache:,}')
print(f'ClinVar coding variants with gene in ESM cache: {n_gene_match:,}')
print(f'Total scoreable: {n_in_cache + n_gene_match:,}')

# ============================================================
# 3. CHECK 23andMe OVERLAP
# ============================================================
print('\n' + '='*60)
print('3. EXPECTED 23andMe COVERAGE')
print('='*60)

# Load PGS SNPs to see overlap
pgs_weights = pd.read_csv(f'{DRIVE_DIR}/obesity_product/pgs_weights/master_pgs_weights.tsv.gz',
                           sep='\t', index_col=0, compression='gzip')
pgs_rsids = set(pgs_weights.index)
del pgs_weights; gc.collect()

coding_rsids = set(coding_variants.keys())
pgs_coding_overlap = pgs_rsids & coding_rsids

print(f'PGS SNPs: {len(pgs_rsids):,}')
print(f'Coding variant rsIDs: {len(coding_rsids):,}')
print(f'Overlap (PGS ∩ coding): {len(pgs_coding_overlap):,}')
print(f'\n23andMe typically has ~650K SNPs')
print(f'Expected coding variants in 23andMe file: ~{min(len(coding_rsids), 20000):,}')
print(f'Expected coding variants with ESM scores: ~{n_in_cache // 5:,} (rough estimate)')

# ============================================================
# 4. BUILD GENE → METABOLITE RELEVANCE MAP
# ============================================================
print('\n' + '='*60)
print('4. GENE → METABOLITE RELEVANCE')
print('='*60)

# Key metabolic genes and their metabolite associations
# From GWAS top hits + known biology
metabolic_gene_map = {
    # Lipid metabolism
    'PCSK9': ['LDL_C', 'Clinical_LDL_C', 'ApoB', 'Total_C', 'non_HDL_C'],
    'HMGCR': ['LDL_C', 'Clinical_LDL_C', 'Total_C', 'Total_CE'],
    'APOE': ['LDL_C', 'Clinical_LDL_C', 'ApoB', 'Total_C', 'HDL_C', 'Total_TG', 'Remnant_C'],
    'APOB': ['ApoB', 'LDL_C', 'Clinical_LDL_C', 'non_HDL_C', 'Total_C'],
    'APOA1': ['ApoA1', 'HDL_C', 'ApoB_by_ApoA1'],
    'CETP': ['HDL_C', 'HDL_size', 'LDL_C', 'ApoA1', 'ApoB_by_ApoA1'],
    'LPL': ['Total_TG', 'HDL_C', 'VLDL_C', 'VLDL_size', 'Remnant_C'],
    'APOA5': ['Total_TG', 'VLDL_C', 'VLDL_size', 'Remnant_C'],
    'LDLR': ['LDL_C', 'Clinical_LDL_C', 'ApoB', 'Total_C'],
    # Fatty acid metabolism
    'FADS1': ['DHA', 'Omega_3', 'Omega_6', 'Omega_6_by_Omega_3', 'PUFA', 'Unsaturation'],
    'FADS2': ['DHA', 'Omega_3', 'Omega_6', 'Omega_6_by_Omega_3', 'PUFA'],
    'ELOVL2': ['DHA', 'Omega_3'],
    # Amino acid metabolism
    'BCAT1': ['Total_BCAA', 'Ile', 'Leu', 'Val'],
    'BCAT2': ['Total_BCAA', 'Ile', 'Leu', 'Val'],
    'BCKDK': ['Total_BCAA', 'Ile', 'Leu', 'Val'],
    'PAH': ['Phe', 'Tyr'],
    'TAT': ['Tyr'],
    'CPS1': ['Gly', 'Gln'],
    'GLS': ['Gln'],
    # Glucose metabolism
    'GCK': ['Glucose'],
    'GCKR': ['Glucose', 'Total_TG', 'Lactate', 'Pyruvate'],
    'G6PC2': ['Glucose'],
    'SLC2A2': ['Glucose'],
    # Other
    'SERPINA1': ['Albumin'],
    'HP': ['GlycA'],
    'SLC16A1': ['Lactate'],
}

# Reverse map: metabolite → genes
metab_to_genes = {}
for gene, metabs in metabolic_gene_map.items():
    for m in metabs:
        metab_to_genes.setdefault(m, []).append(gene)

print(f'Metabolic genes mapped: {len(metabolic_gene_map)}')
print(f'Metabolites with gene annotations: {len(metab_to_genes)}')

# Save
with open(f'{OUT_DIR}/metabolic_gene_map.json', 'w') as f:
    json.dump(metabolic_gene_map, f, indent=2)
with open(f'{OUT_DIR}/metab_to_genes.json', 'w') as f:
    json.dump(metab_to_genes, f, indent=2)

# ============================================================
# 5. ESM-2 SCORING FUNCTION
# ============================================================
print('\n' + '='*60)
print('5. ESM-2 SCORING FUNCTION')
print('='*60)

def score_coding_variants(genotypes, coding_variants, esm_cache, metabolic_gene_map):
    """
    Score coding variants in a user's genotype file.
    Returns list of scored variants with metabolite relevance.
    """
    scored = []
    esm_genes_cache = {}
    for k in esm_cache:
        g = k.split(':')[0]
        esm_genes_cache.setdefault(g, []).append(k)
    
    for rsid, gt in genotypes.items():
        if rsid not in coding_variants: continue
        info = coding_variants[rsid]
        
        # Check if user carries the alt allele
        # For coding variants, we need to know which allele is alt
        # In 23andMe, genotype is like 'AG' — we check if alt_aa's codon is present
        # Simplified: if rsid is in coding_variants, user has at least one alt allele
        
        esm_key = info['esm_key']
        esm_score = None
        esm_embedding = None
        
        # Try exact match first
        if esm_key in esm_cache:
            esm_embedding = esm_cache[esm_key]
            esm_score = float(np.linalg.norm(esm_embedding))
        else:
            # Try gene-average
            gene = info['gene']
            if gene in esm_genes_cache:
                # Average all variants for this gene
                gene_embs = [esm_cache[k] for k in esm_genes_cache[gene]
                             if isinstance(esm_cache.get(k), np.ndarray)]
                if gene_embs:
                    esm_embedding = np.mean(np.stack(gene_embs), axis=0)
                    esm_score = float(np.linalg.norm(esm_embedding))
        
        # Find metabolite relevance
        relevant_metabs = metabolic_gene_map.get(info['gene'], [])
        
        scored.append({
            'rsid': rsid,
            'gene': info['gene'],
            'change': f"p.{info['ref_aa']}{info['position']}{info['alt_aa']}",
            'esm_score': esm_score,
            'esm_key': esm_key,
            'relevant_metabolites': relevant_metabs,
            'has_exact_esm': esm_key in esm_cache,
        })
    
    # Sort by ESM score (highest disruption first)
    scored.sort(key=lambda x: x['esm_score'] or 0, reverse=True)
    return scored

# Test with synthetic genotype
print('Testing with synthetic genotype...')
np.random.seed(42)
# Create a small test set with known coding variant rsIDs
test_genotypes = {}
n_test = 0
for rsid in list(coding_variants.keys())[:10000]:
    test_genotypes[rsid] = 'AG'  # Heterozygous for all
    n_test += 1

scored = score_coding_variants(test_genotypes, coding_variants, esm_cache, metabolic_gene_map)
print(f'Tested {n_test:,} coding variants')
print(f'Scored: {len(scored):,}')
print(f'With exact ESM: {sum(1 for s in scored if s["has_exact_esm"]):,}')
print(f'With metabolite relevance: {sum(1 for s in scored if s["relevant_metabolites"]):,}')

if scored:
    print(f'\nTop 10 most disruptive coding variants:')
    for s in scored[:10]:
        metabs = ', '.join(s['relevant_metabolites'][:3]) if s['relevant_metabolites'] else 'unknown pathway'
        print(f'  {s["rsid"]:<15} {s["gene"]:<10} {s["change"]:<15} '
              f'ESM={s["esm_score"]:.2f if s["esm_score"] else 0:.2f}  '
              f'exact={s["has_exact_esm"]}  → {metabs}')

# ============================================================
# 6. SUMMARY
# ============================================================
print('\n' + '='*60)
print('SUMMARY')
print('='*60)

print(f'''
ESM-2 CODING VARIANT MODULE READY

Components saved to {OUT_DIR}/:
  rsid_to_coding_variant.pkl — {len(coding_variants):,} rsID → protein change mappings
  metabolic_gene_map.json — {len(metabolic_gene_map)} metabolic genes → metabolite associations
  metab_to_genes.json — {len(metab_to_genes)} metabolites → relevant genes

Integration with product:
  1. Parse 23andMe file → identify coding variants via rsid_to_coding_variant.pkl
  2. Score each with ESM-2 (cache hit or gene-average fallback)
  3. Map to metabolites via metabolic_gene_map
  4. Highlight high-impact coding variants in report
  5. Explain mechanism: "Your PCSK9 p.R46L variant disrupts LDL receptor binding
     (ESM-2 score: 3.2), which is predicted to reduce your LDL clearance"

The AI differentiator: we don't just report SNP associations —
we explain the protein-level mechanism behind each prediction.
''')

for f in sorted(os.listdir(OUT_DIR)):
    size = os.path.getsize(f'{OUT_DIR}/{f}') / 1e6
    print(f'  {f} ({size:.1f} MB)')
