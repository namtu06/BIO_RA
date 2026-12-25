# Glioblastoma Mitochondrial and Cell-Death Network Analysis

This repository contains a notebook-based RNA-seq analysis of glioblastoma (GBM), focused on how mitochondrial oxidative phosphorylation (OXPHOS) relates to cell-death pathways across GBM molecular subtypes.

The current analysis workflow compares GDC GBM subtypes (Classical, Mesenchymal, and Proneural) with GDC normal samples under the CPTAC GBM study. It combines differential expression, pathway and mitochondrial gene sets, enrichment analysis, and STRING protein-interaction networks. The repository also contains earlier CPTAC/GTEx exploratory analyses.

## Analysis workflow

Run the numbered notebooks in order from the `notebooks/` directory:

| Notebook | Purpose |
| --- | --- |
| `NEW_01.ipynb` | Prepare GDC GBM and normal count matrices, sample metadata, and gene annotations. |
| `NEW_02.ipynb` | Run PyDESeq2 differential-expression comparisons for each GBM subtype against GDC normal samples. |
| `NEW_02_02_QC.ipynb` | Inspect sample-level expression and quality-control patterns (optional). |
| `NEW_03_diff.ipynb` | Summarize differential-expression results and plot subtype comparisons. |
| `NEW_04_pathways.ipynb` | Identify differentially expressed genes in selected pathway gene sets. |
| `NEW_05_mitochannel.ipynb` | Classify MitoCarta and OXPHOS Complex I–V genes by subtype. |
| `NEW_06_01_mito_enrichment copy.ipynb` | Run mitochondrial gene-set enrichment and prepare gene lists for network analysis. |
| `NEW_06_02_death_enrichment.ipynb` | Analyze cell-death pathways, including apoptosis, autophagy, ferroptosis, necroptosis, and pyroptosis. |
| `NEW_07_network.ipynb` | Analyze and visualize STRING interaction networks and their pathway/OXPHOS annotations. |
| `NEW_08_further_analysis.ipynb` | Quantify network overlap with cell-death and OXPHOS pathways, summarize pathway-complex edge counts, and compare log2 fold changes for genes in each STRING network. Hopefully the final notebook of the publication at least. |

## Current further-analysis work

`NEW_08_further_analysis.ipynb` uses the subtype STRING interaction nodes and links them back to the differential-expression tables produced upstream:

- Filters cell-death and OXPHOS gene lists to the nodes present in each subtype network.
- Compares expression by pathway and respiratory-chain complex with subtype-specific log2FC plots.
- Reports separate plots for all network genes in a pathway or complex and for phosphorylation-highlighted genes.
- Summarizes edge counts between OXPHOS complexes and cell-death pathways.

The current network overlap contains:

| GBM subtype | Cell-death genes | OXPHOS genes |
| --- | ---: | ---: |
| Proneural | 244 | 151 |
| Mesenchymal | 289 | 152 |
| Classical | 272 | 152 |

The notebook writes generated SVG figures under `data/interim/network_stat/<subtype>/`, including per-subtype network cell-death/OXPHOS log2FC plots and phosphorylation-highlighted plots.

GBM and Normal samples subfolders exported from GDC are saved under `../data/raw/CPTAC_GBM/GBM/`  and `../data/raw/CPTAC_GBM/normal/`.

Most notebooks read and write files under `../data/`, relative to the `notebooks/` directory. Run them with that directory as the notebook working directory, and execute earlier notebooks first to produce the files needed downstream. 

## Inputs and outputs

Data files and intermediate/generated tables are kept under `data/`, which is ignored by Git. They are not included in this repository. Before running the workflow, provide the source files expected by the notebooks, including GDC count data and sample metadata/subtype annotations, and the MitoCarta 3.0 workbook (`Human.MitoCarta3.0.xls`). The notebooks generate processed matrices and differential-expression, pathway, enrichment, and network inputs under `data/processed/` and `data/interim/`.

The network notebook expects STRING interaction tables under `data/interim/STRING_output/`. The further-analysis notebook reads network statistics and subtype differential-expression tables under `data/interim/network_stat/`, `data/interim/pathway/`, and `data/interim/mito/` and writes summary tables and SVG plots back into `data/interim/network_stat/`. Enrichment uses Enrichr through GSEApy, which requires network access. The exact input filenames and paths are defined in each notebook.

## Figures

The following committed figures are from the earlier Classical GBM versus GTEx/control exploratory analysis. They illustrate the kinds of outputs in the repository; they are not presented as results from the current GDC subtype workflow.

### Classical GBM versus GTEx

<img src="results/figures/TRANS_PCA.png" alt="PCA of Classical GBM and GTEx samples" width="350">
<img src="results/figures/TRANS_VOLCANO.png" alt="Volcano plot for Classical GBM versus GTEx" width="350">

### Enrichment and network examples

<img src="results/figures/GO_Enrich.png" alt="Enriched cell-death-related biological processes" width="350">

<img src="results/figures/classical_network.svg" alt="Classical GBM protein-interaction network" width="500">

## Software

The notebooks use Python 3.11 and common scientific Python packages, including pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SciPy, statsmodels, PyDESeq2, GSEApy, and NetworkX. Some inputs are Excel workbooks, so an Excel reader such as `openpyxl` may also be needed. The `requirements.txt` file is a brief package note rather than a complete, pinned environment specification; install and manage the dependencies in your preferred Python/Jupyter environment.

## Repository layout

```text
notebooks/          Numbered analysis notebooks and older exploratory notebooks
src/                Reusable differential-expression, enrichment, and helper code
results/figures/    Committed example plots
data/raw/           Local source data (not tracked by Git)
data/processed/     Generated processed tables (not tracked by Git)
data/interim/       Generated intermediate tables and network files (not tracked by Git)
```
