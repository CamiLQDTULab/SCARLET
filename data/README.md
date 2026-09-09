# SCARLET Datasets Reference

This document describes the origins, source publications, and partitioning schemes for the datasets used to benchmark the SCARLET model. The benchmark comprises independent evaluation settings derived from four cancer data sources, varying substantially in sample size, gene dimension, class composition, and spatial transcriptomics technologies.

All training and test partitions were defined at the level of complete tissue sections or technical replicates. This strict partitioning prevents cells or spatial locations from the same section from being shared across the training and testing phases.

## 1. Lung Cancer
- **Dataset Name:** `nanostring_cosmx_human_nsclc`
- **Source Publication:** *High-plex imaging of RNA and proteins at subcellular resolution in fixed tissue by spatial molecular imaging*; He et al.
- **Journal and Year:** Nature Biotechnology, 2022
- **DOI/URL:** [https://doi.org/10.1038/s41587-022-01483-z](https://doi.org/10.1038/s41587-022-01483-z)
- **Supporting Evidence:** The source paper describes Spatial Molecular Imaging technology and non-small-cell lung cancer (NSCLC) tissue data at subcellular resolution.

### Partitions
We conducted two independent cross-section evaluations using the NanoString CosMx Human NSCLC dataset:
- **Train:** The complete `lung13` section served as the training reference for model fitting and parameter selection.
- **Test:** `lung5_rep1` (*Lung A*) and `lung9_rep2` (*Lung B*) served as independent test sections. Neither test section contributed observations to model fitting, validation-based threshold selection, or the estimation of preprocessing parameters.

## 2. Breast Cancer
- **Dataset Name:** Xenium aCancer dataset
- **Source Publication:** *High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis*; Janesick et al.
- **Journal and Year:** Nature Communications, 2023
- **DOI/URL:** [https://doi.org/10.1038/s41467-023-43458-x](https://doi.org/10.1038/s41467-023-43458-x)
- **Supporting Evidence:** The source paper presents high-resolution mapping of the tumor microenvironment by integrating single-cell, spatial, and in situ analyses.

### Partitions
The evaluation followed a replicate-level design:
- **Train:** Replicate 1 (comprising 164,000 cells before final filtering) was used for model training and parameter selection.
- **Test:** Replicate 2 (*Breast*, comprising 118,363 cells before final filtering) was held out entirely for independent testing.

## 3. Colorectal Cancer (CRC)
- **Dataset Name:** Valdeolivas et al. colorectal cancer spatial transcriptomics dataset (rectum subset)
- **Source Publication:** *Profiling the heterogeneity of colorectal cancer consensus molecular subtypes using spatial transcriptomics*; Valdeolivas et al.
- **Journal and Year:** npj Precision Oncology, 2024
- **DOI/URL:** [https://doi.org/10.1038/s41698-023-00488-4](https://doi.org/10.1038/s41698-023-00488-4)
- **Supporting Evidence:** The original dataset profiles colorectal cancer using spatial transcriptomics (Visium Spatial Gene Expression v1); this study used rectum samples from that collection.

### Partitions
A section-level split was adopted:
- **Train:** The complete `S6_Rec A938797 Rep1` section was used for model training and parameter selection.
- **Test:** `S5_Rec A121573 Rep1` (*Rectal*) was held out for independent testing.

## 4. Renal Cell carcinoma
- **Dataset Name:** Liu et al. Slide-TCR-seq/Slide-seqV2 dataset
- **Source Publication:** *Spatial maps of T cell receptors and transcriptomes reveal distinct immune niches and interactions in the adaptive immune response*; Liu et al.
- **Journal and Year:** Immunity, 2022
- **DOI/URL:** [https://doi.org/10.1016/j.immuni.2022.09.002](https://doi.org/10.1016/j.immuni.2022.09.002)
- **Supporting Evidence:** The original dataset jointly maps TCRs and transcriptomes using Slide-TCR-seq/Slide-seqV2; this study used related pucks from that collection.

### Partitions
The evaluation focused on two independent sections from the thymus-cancer benchmark generated in the same experimental context:
- **Train:** The complete `Puck_200727_08` section (containing 18,851 spatial beads before final processing) was used for model training and parameter selection.
- **Test:** `Puck_200727_10` (*Thymus*, containing 15,366 beads) was held out for independent testing.
