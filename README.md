# Sovereign Biology: Multi-task Cancer Prediction Engine

A graph neural network engine that predicts cancer cell phenotypes — perturbation responses, drug dependencies, and metabolomic profiles — from gene expression and somatic mutations on a protein interaction network.

![Architecture](figures/fig_architecture.png)

---

## Key Results

### 1. Pharmacogenomic Prediction (DepMap)

ESM-2 protein language model embeddings of somatic mutations, propagated through the STRING protein interaction network, predict cancer cell line drug dependencies across 1,208 cell lines.

![DepMap Results](figures/fig_depmap_top20.png)

| Gene | Pearson r | p-value | Biology |
|------|:---------:|:-------:|---------|
| KRAS | 0.733 | 9.5e-30 | RAS/MAPK oncogene addiction |
| NRAS | 0.709 | 4.2e-27 | RAS/MAPK oncogene addiction |
| BRAF | 0.622 | 1.9e-19 | RAF/MEK pathway |
| TP53 | 0.341 | 5.7e-06 | Tumour suppressor |

**183 genes** predicted at r > 0.3 across 14,483 tested.

### 2. Multi-cell Perturbation Prediction (Perturb-seq)

A single GNN backbone trained across 5 Perturb-seq datasets spanning 4 cell types and both CRISPRi/CRISPRa modalities.

![Perturb-seq Results](figures/fig_perturbseq_5datasets.png)

| Dataset | Cell Type | Modality | Perturbations | Mean r |
|---------|-----------|----------|:-------------:|:------:|
| K562 | Blood cancer | CRISPRi | 10,116 | 0.166 |
| RPE1 | Retinal epithelium | CRISPRi | 2,471 | 0.373 |
| Norman | Blood cancer | CRISPRa | 148 | 0.301 |
| Tian-Kampmann | iPSC neuron | CRISPRa | 99 | 0.417 |
| Tian-Kampmann | iPSC neuron | CRISPRi | 184 | 0.098 |
| **Multi-cell mean** | | | **13,018** | **0.273** |

**Cross-cell-type transfer:** r = 0.529 when fine-tuning on a held-out cell type (136% transfer efficiency).

### 3. Cancer Metabolomic Prediction

Predicts 225 cancer metabolite levels from gene expression + somatic mutations. Trained on 912 CCLE cell lines + 152 Shorthouse cell lines, validated on 988 patient tumour samples from the [Cancer Atlas of Metabolic Profiles](https://www.nature.com/articles/s42255-023-00817-8) (CAMP; Benedetti et al., *Nature Metabolism*, 2023).

| Metric | Expression only | + Mutations | + Ensemble (v18) |
|--------|:------:|:------:|:------:|
| Metabolites at r > 0.3 | 148 | 164 (+16) | **176** |
| Metabolites at r > 0.5 | 26 | 37 (+11) | **52** |

Ablation study confirms somatic mutations contribute +16 metabolites at r > 0.3 and +11 at r > 0.5 beyond expression alone. CAMP patient tumour validation: mean r = 0.70 on held-out cancer types (COAD, ccRCC).

---

## Architecture

**Encoder:** 3-layer SAGEConv GNN on the STRING v11 protein interaction network (19,488 genes, 929,472 edges). Per-gene input features:

| Feature | Dimension | Source |
|---------|:---------:|--------|
| ESM-2 variant embedding | 480 | Protein structural disruption from mutation |
| Mutation binary flag | 1 | Is this gene mutated? |
| Mutation count | 1 | How many mutations? |
| Learnable gene embedding | 64 | Gene identity (trained end-to-end) |

**Decoder:** Task-specific prediction heads share the GNN backbone:
- **Perturbation head:** Dot-product between perturbed gene and response gene embeddings
- **Metabolomics head:** Attention-pooled gene embedding + PCA(500) expression encoder → MLP
- **DepMap head:** Cell-line mutation profile → aggregated ESM-2 features → MLP

---

## Repository Structure

```
sovereign-biology-engine/
├── README.md
├── figures/
│   ├── fig_architecture.png          # System diagram
│   ├── fig_depmap_top20.png          # KRAS r=0.733 headline result
│   └── fig_perturbseq_5datasets.png  # Multi-cell perturbation results
├── src/
│   ├── cancer_metabolomics/
│   │   ├── metabolic_engine_v18_ensemble.py   # Champion (176/52) — PCA + CAMP pretrain + 5-seed ensemble
│   │   ├── metabolic_engine_v12_multitask.py  # Multi-task w/ Shorthouse (171/40)
│   │   ├── metabolic_engine_v17_dual_graph.py # Novel dual-graph: gene GNN + metabolite GNN decoder
│   │   └── ablation_study.py                  # Component contribution analysis (expression vs mutations vs ESM vs GNN)
│   ├── depmap_pharmacogenomics/
│   │   ├── depmap_modulation_v2.py            # ESM-2 variant → CRISPR dependency prediction
│   │   └── depmap_modulation_v3_hybrid.py     # Hybrid gene-level + variant-level approach
│   └── data_processing/
│       ├── track1_camp_pairing.py             # CAMP 988-sample expression-metabolomics pairing
│       ├── track1a_process_shorthouse.py      # Shorthouse 152 cell line processing
│       └── esm2_coding_variant_module.py      # ClinVar → ESM-2 variant embedding pipeline
└── results/
    ├── architecture_experiments.json  # 7 GNN architecture comparison
    ├── depmap_top20.json              # Per-gene pharmacogenomic results
    └── ablation_results.json          # Metabolomics ablation table
```

All scripts are self-contained Colab notebooks (mount Google Drive, load data, train, evaluate, save). Trained model weights and pre-computed embeddings stored on Google Drive (~2 GB total).

---

## Data Sources

| Dataset | Samples | Features | Source |
|---------|:-------:|----------|--------|
| Perturb-seq (5 datasets) | 13,018 perturbations | scRNA-seq responses | [Replogle et al. 2022](https://doi.org/10.1016/j.cell.2022.05.013), [Norman et al. 2019](https://doi.org/10.1126/science.aax4438) |
| DepMap CRISPR | 1,208 cell lines | 18,531 gene dependencies | [DepMap 23Q4](https://depmap.org) |
| ESM-2 embeddings | 373,524 variants | 480-dim protein embeddings | [ESM-2 650M](https://github.com/facebookresearch/esm) |
| STRING network | 19,488 nodes | 929,472 edges | [STRING v11](https://string-db.org) |
| CCLE metabolomics | 912 cell lines | 225 metabolites | [CCLE 2019](https://doi.org/10.1016/j.cell.2019.07.003) |
| Shorthouse metabolomics | 152 cell lines | 500 metabolites | [Shorthouse et al. 2022](https://doi.org/10.1016/j.cmet.2022.07.014) |
| CAMP patient tumours | 988 samples | 2,687 metabolites | [Benedetti et al. 2023](https://doi.org/10.1038/s42255-023-00817-8) |

---

## Architecture Experiments

Seven GNN architectures tested for perturbation prediction; the simplest consistently won:

| Architecture | Mean r | Finding |
|-------------|:------:|---------|
| **SAGEConv + STRING + learnable** | **0.273** | **Ceiling for this data scale** |
| + Geneformer gated embeddings | 0.266 | Gate chose 58% learnable over Geneformer |
| + TF regulatory edges | 0.272 | Additional edge types neutral |
| CompGCN + 7 edge types | 0.255 | PPI signal 2× all other edge types |
| CompGCN + Geneformer | 0.255 | Model ignores Geneformer (gate = 0.16) |
| Heterogeneous message passing | 0.184 | Over-parameterised |

Consistent with [Ahlmann-Eltze et al. 2025](https://doi.org/10.1038/s41592-024-02562-w) (*Nature Methods*): simple models with learnable embeddings match complex architectures for perturbation prediction at current data scales.

---

## Compute

All experiments run on Google Colab (T4/A100 GPU). Total compute: ~50 A100-hours.

---

## Author

Sole researcher — designed all architectures, implemented all experiments, computed all ESM-2 embeddings, assembled all datasets, analysed all results.

## License

Research code. Not yet published — please contact before citing or reusing.
