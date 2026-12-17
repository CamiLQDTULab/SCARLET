# SCARLET Datasets & Reference Label Documentation

This document details the origins, source publications, sample independence levels, reference label definitions, and zero-leakage preprocessing rules for all five spatial transcriptomics (ST) evaluation benchmarks used in **SCARLET**.

All train/test splits are defined strictly at the **whole-section / replicate level** so no cells or spots from the test tissue ever enter preprocessing, feature selection, model training, or validation threshold tuning.

---

## Summary of Standardized Clean Datasets (from Raw Integer Counts)

All five pairs are preprocessed uniformly in [`notebooks/01_audit_and_preprocess_raw_datasets.ipynb`](../notebooks/01_audit_and_preprocess_raw_datasets.ipynb) starting from **raw integer count matrices**:
1. Library-size normalization (`normalize_total(target_sum=1e4)`) + `log1p`.
2. Feature selection: **full targeted panel** for targeted ST technologies (CosMx 960 genes, Xenium 313 genes); **top 2,000 highly variable genes (HVGs)** fitted **strictly on the training section** for whole-transcriptome ST (Visium CRC, Slide-seqV2 RCC).
3. Feature standardization: **Z-score** fitted **strictly on the training section** with 99.5th-percentile outlier clipping applied identically to train and test.

| Dataset | Technology | Independence Level | Train → Test Sections | Input Genes | Train ($N$ / % Malignant) | Test ($N$ / % Malignant) | H&E Image |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Lung A** | NanoString CosMx | **Cross-patient** | `Lung13` → `Lung5_Rep1` | 960 | 76,536 (33.7%) | 93,206 (19.5%) | No |
| **Lung B** | NanoString CosMx | **Cross-patient** | `Lung13` → `Lung9_Rep2` | 960 | 76,536 (33.7%) | 115,675 (77.6%) | No |
| **Breast** | 10x Xenium | *Within-patient* (adjacent serial FFPE) | `Rep_1` → `Rep_2` | 313 | 163,565 (43.7%) | 118,215 (36.6%) | No |
| **CRC** | 10x Visium | **Cross-patient** | `A938797_Rep1` → `A121573_Rep1` | 2,000 | 2,119 (27.9%) | 2,200 (43.2%) | **Yes** |
| **RCC** | Slide-seqV2 | *Within-patient* (`donor_id = DAB-RCC`) | `Puck_200727_08` → `Puck_200727_10` | 2,000 | 18,851 (62.9%) | 15,366 (50.7%) | No |

---

## Dataset Details & Reference Label Provenance

### 1. Lung Cancer (Lung A & Lung B — Cross-Patient)
- **Source:** NanoString CosMx Human NSCLC (`nanostring_cosmx_human_nsclc`) — He et al., *Nature Biotechnology*, 2022 ([DOI: 10.1038/s41587-022-01483-z](https://doi.org/10.1038/s41587-022-01483-z)).
- **Splits:** `Lung13` (patient `Lung13`) serves as training; `Lung5_Rep1` (patient `Lung5`, **Lung A**) and `Lung9_Rep2` (patient `Lung9`, **Lung B**) serve as independent cross-patient test sections.
- **Reference Label:** `cancer_label = 1` iff `cell_type == "tumor"` (clearly separated from benign `epithelial`, `myeloid`, `fibroblast`, `NK/T cell`, `endothelial`, `B-cell`, `plasmablast`, `mast`, `neutrophil`).
- **Note on Lung B Prior Shift:** `Lung13` has 33.7% malignant cells whereas `Lung9_Rep2` has 77.6% malignant cells, creating a strong cross-patient class-prior shift.

### 2. Breast Cancer (Within-Patient Serial Replicates)
- **Source:** 10x Genomics Xenium Human Breast Cancer — Janesick et al., *Nature Communications*, 2023 ([DOI: 10.1038/s41467-023-43458-x](https://doi.org/10.1038/s41467-023-43458-x)).
- **Splits:** Adjacent serial FFPE sections from the same tumor block: `Replicate 1` (`Rep_1`) → `Replicate 2` (`Rep_2`). Results reflect **within-patient cross-section generalization**, not new-patient generalization.
- **Reference Label & Proxy Limitation:** `cancer_label = 1` iff `cell_type in {"Epithelial", "EMT"}`. Cross-tabulation against fine-grained `cell_states` confirms that `Epithelial` includes benign myoepithelial cells (`mgEpi_KRT14+`: 5,118 train cells / 4,491 test cells). This proxy limitation is explicitly disclosed in our audit (`docs/label_and_split_audit.md`).

### 3. Colorectal Cancer (CRC — Cross-Patient, with Paired H&E Images)
- **Source:** Valdeolivas et al., *npj Precision Oncology*, 2024 ([DOI: 10.1038/s41698-023-00488-4](https://doi.org/10.1038/s41698-023-00488-4)), Visium Spatial Gene Expression v1 (rectal carcinoma sections).
- **Splits:** `S6_Rec A938797 Rep1` (patient `A938797`) → `S5_Rec A121573 Rep1` (patient `A121573`). Both sections include paired high-resolution H&E images in `uns["spatial"]`, enabling multimodal evaluation (`SpaHDmap + MLP`).
- **Reference Label & Pathology Validation:** `cancer_label = 1` iff `cell_type == "malignant cell"`; ambiguous `unknown` spots (8 train, 3 test) are excluded prior to modeling. Independent cross-tabulation against pathologist H&E region annotations (`Pathologist_KH`) confirms **98/98 (100.0%)** train and **270/271 (99.6%)** test `tumor` spots are labeled `malignant cell`, while **0/14 (0.0%)** train and **3/184 (1.6%)** test `non neo epithelium` spots are labeled malignant — verifying malignancy specificity beyond epithelial identity.

### 4. Renal Cell Carcinoma (RCC — Within-Patient Pucks)
- **Source:** Liu et al., *Immunity*, 2022 ([DOI: 10.1016/j.immuni.2022.09.002](https://doi.org/10.1016/j.immuni.2022.09.002)), Slide-seqV2 / Slide-TCR-seq (`donor_id = DAB-RCC`).
- **Splits:** `Puck_200727_08` → `Puck_200727_10` (two distinct spatial pucks from the same donor `DAB-RCC`; within-patient cross-puck generalization).
- **Reference Label:** `cancer_label = 1` for malignant/tumor annotations vs non-malignant immune/stromal/parenchymal beads.
