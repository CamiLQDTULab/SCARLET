# SCARLET — Reference Label Audit & Sample Independence Table (Deliverables #2 & #3)

> Directly addresses **Reviewer 1 Major #2**, **Reviewer 1 Minor #2**, **Reviewer 2 Minor #1**, and `TODOs.docx` Items #2 & #3, verified directly from the `.obs` metadata of every `.h5ad` file in `main data` via `notebooks/01_audit_and_preprocess_raw_datasets.ipynb`.

---

## 1. Sample Independence & Split Design Audit

| Dataset | Platform | Train Sample | Test Sample | Independence Level (Verified from `.obs`) | Train N (C / N) | Test N (C / N) | Genes | H&E Image in `.h5ad` |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |
| **Lung A** | NanoString CosMx | `lung13` (`patient = Lung13`) | `lung5_rep1` (`patient = Lung5`) | **Cross-patient** (distinct NSCLC donors) | 47,328 (21,771 / 25,557) | 59,095 (15,448 / 43,647) | 196 | No |
| **Lung B** | NanoString CosMx | `lung13` (`patient = Lung13`) | `lung9_rep2` (`patient = Lung9`) | **Cross-patient** (distinct NSCLC donors) | 47,328 (21,771 / 25,557) | 62,813 (60,206 / 2,607) | 158 | No |
| **Breast** | 10x Xenium | `Replicate 1` (`Rep_1`) | `Replicate 2` (`Rep_2`) | **Same patient, adjacent serial FFPE sections** *(NOT independent patients!)* | 160,934 (71,293 / 89,641) | 117,062 (43,159 / 73,903) | 139 | No |
| **CRC** | 10x Visium | `processed_rectum_2` (`donor_id = A938797`, `SN123_A938797_Rep1`) | `processed_rectum_1` (`donor_id = A121573`, `Count_SN048_A121573_Rep1`) | **Cross-patient** (distinct rectal CRC donors) | 831 (355 / 476) | 1,275 (619 / 656) | 2,000 *(train-only top-var from 15,116 common)* | **Yes** (`hires`: 1983×2000 / 2000×1974) |
| **RCC** | Slide-seqV2 | `Puck_200727_08` (`donor_id = DAB-RCC`) | `Puck_200727_10` (`donor_id = DAB-RCC`) | **Same patient (`DAB-RCC`), separate serial spatial pucks** *(NOT independent patients!)* | 18,851 (11,856 / 6,995) | 15,366 (7,784 / 7,582) | 2,000 *(train-only top-var from 8,184)* | No |

> **Manuscript Claim Revision Required (Reviewer 1 Minor #2):**
> Replace blanket claims of *"independent biological specimens"* with exact stratification:
> - **Cross-patient generalization (3 settings):** Lung A (`Lung13 → Lung5`), Lung B (`Lung13 → Lung9`), CRC (`A938797 → A121573`).
> - **Within-patient cross-section / cross-puck transfer (2 settings):** Breast (`Rep_1 → Rep_2`, adjacent serial sections of the same FFPE tumor block) and RCC (`Puck_200727_08 → Puck_200727_10`, serial pucks from donor `DAB-RCC`).

---

## 2. Reference Label Definition, Malignancy vs. Epithelial Distinction & Pathology Evidence

| Dataset | Positive (`1`) Mapping | Negative (`0`) Mapping | Distinguishes Malignant from Normal Epithelial? | Supporting Evidence & Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Lung A & B** (He et al., *Nat Biotechnol* 2022) | `cell_type == "tumor"` | All 9 other classes, **including normal `epithelial`** (`23` in train, `2,924` in Lung A, `149` in Lung B) | **Yes** (`tumor` vs normal `epithelial` separated explicitly) | Derived from NanoString CosMx NSCLC study reference annotations (transcriptomic + morphological/IF markers via NicheCompass curated release). Limitation: QC filtering in `lung9_rep2` retained only 4.15% normal cells (`2,607 / 62,813`), making Lung B a **rare-normal**, not rare-malignant, test set. |
| **Breast** (Janesick et al., *Nat Commun* 2023) | `cell_type in {"Epithelial", "EMT"}` | Immune & stromal classes (`CD4+T`, `CD8+T`, `Fibroblast`, `Endothelial`, `B_cells`, `MØ`, `DC`, `Mast`, `NK/T`) | **No (Proxy Limitation — Must Disclose!)** | In the NicheCompass curated Xenium release, `cell_states` under `Epithelial` includes **`mgEpi_KRT14+`** (benign mammary myoepithelial cells: `5,118` in train, `4,491` in test) alongside tumor epithelial states (`Epi_ABCC11+`, `Epi_FOXA1+`, `Epi_CENPF+`, `Epi_AGR3+`) and `EMT` states (`EMT-Epi1/2_CEACAM6+`). Therefore, this benchmark evaluates **epithelial/EMT vs. stromal/immune separation** rather than pure malignant vs. benign epithelial discrimination; we explicitly report this limitation in Methods/Discussion. |
| **CRC** (Valdeolivas et al., *npj Precis Oncol* 2024) | `cell_type == "malignant cell"` (dominant `cell2location` spot annotation; `'unknown'` spots excluded) | `enterocyte`, `goblet cell`, `transit amplifying cell of colon`, `myofibroblast`, immune & stromal spots | **Yes — Validated Against Pathologist H&E Annotations!** | Cross-tabulating `cell_type` against independent pathologist H&E labels (`Pathologist_KH` / `Pathologist Annotations`) confirms strong concordance and clear separation from benign epithelium:<br>• **Pathologist `tumor`:** **98/98 (100.0%)** in train and **270/271 (99.6%)** in test are `malignant cell`.<br>• **Pathologist `non neo epithelium`:** **0/14 (0.0%)** in train and only **3/184 (1.6%)** in test are `malignant cell` (`173/184` are `enterocyte`).<br>• **Mixed boundary (`tumor&stroma_IC med to high`):** `98/128` (76.6%) in train and `181/184` (98.4%) in test are `malignant cell`.<br>• **Pathologist `exclude` spots:** `53` in train (`19` malignant), `99` in test (`80` malignant) — multicellular 55 µm spot heterogeneity & stromal infiltration (`121` malignant-dominant spots in `stroma_fibroblastic_IC high` in train, `77` in test) are explicitly documented. |
| **RCC** (Liu et al., *Immunity* 2022) | `cell_type == "malignant cell"` (`Cell_Type == "Tumor"`) | All 8 other classes, **including normal `epithelial cell`** (`201` in train, `294` in test) | **Yes** (`malignant cell` vs normal `epithelial cell` separated explicitly) | Derived from Liu et al. Slide-seqV2/Slide-TCR-seq curated CELLxGENE annotations (`Cell_Type` maps 1:1 to `cell_type` and `Region`). Each 10 µm bead captures near-single-cell resolution. |

---

## 3. Internal Validation Split Policy (Zero Test Leakage)

- **Internal split:** For every dataset and random seed, the **training tissue section alone** is partitioned into **80% train / 20% validation** using a **spatially block-aware split** (`4×4` spatial grid tiles assigned to validation while matching class prevalence), with **strictly disjoint spatial graphs** (`A_train_sub`, `A_val`, `A_test` have zero cross-partition edges).
- **Hyperparameter selection:** Early stopping, fusion weight $\alpha \in \{0.00, 0.05, \dots, 1.00\}$, and binary threshold $\tau \in [0.05, 0.95]$ are selected **strictly on the internal validation partition** for **every** model and baseline identically.
- **Held-out testing:** After locking $(\alpha, \tau)$ and training budgets, models are evaluated once on the untouched held-out test section.
