# Joint nanopore signal segmentation and basecalling with a shared encoder

Code accompanying the article

> T. Hamouda, R. Ejbali. *Joint Nanopore Signal Segmentation and Basecalling with a Shared Encoder: A Leakage-Controlled Evaluation of Self-Supervised Pretraining.* Submitted to *Computer Methods and Programs in Biomedicine*.

The pipeline trains a 3.86-million-parameter bi-head CNN–Transformer that segments raw nanopore signal into events and basecalls it in one pass, on silver-standard Dorado labels for *Escherichia coli* R9.4.1 reads. Test data are held out by FAST5 file **and** genomic region before any training, and the contribution of self-supervised pretraining (SimCLR and dense masked contrastive) is evaluated with learning rates selected on validation and several fine-tuning seeds.

## Contents

```
nanopore-bihead-ssl/
├── README.md
├── LICENSE
├── CITATION.cff              citation metadata (read by GitHub and Zenodo)
├── .gitignore
├── requirements.txt          Python packages
├── requirements-lock.txt     versions of the runs of the article (and the Kaggle image, for reference)
├── notebooks/                the six notebooks, numbered in execution order
└── tests/test_model_smoke.py model smoke tests (CPU, a few seconds)
```

Each notebook starts with a header that lists its purpose, the article sections, tables and figures it produces, its inputs, outputs, hardware and run time.

## Run order

The notebooks are numbered in execution order:

```
notebook 1 (labels) → notebook 2 (partition + pretraining) → notebook 3 (fine-tuning)
                    → notebook 4 (label efficiency, parts A–E) → notebook 5 (external methods) → notebook 6 (CPU analyses)
```

Each notebook reads the outputs of the previous ones (on Kaggle: *Add Input → Notebook Output*). Files are located by name under the input folder, so the folder layout does not matter. During the project, the label notebook was numbered 2 and the partition / pretraining notebook 1; outputs produced then (for example the `"notebook"` field of `labels_manifest.json`) may still use the old numbering.

| Notebook | Main inputs | Main outputs | Hardware | GPU time |
|---|---|---|---|---|
| 1 | `.fast5` dataset | `silver_standard_labels.parquet`, `read_positions.parquet`, `labels_manifest.json`, reference FASTA | 2 × T4, internet | ≈ 4.5–5.2 h |
| 2 | `.fast5`, notebook 1 | `split/split.json`, `split/split_reads.parquet`, `exports/encoder_pretrained_{simclr,dense}.pt` | 1 × T4 | ≈ 1.5 h |
| 3 | `.fast5`, notebooks 1–2 | `runs/{simclr,dense,scratch}/`, `run_summary.json`, `finetuned_model_<name>.pt` | 1 × T4 | ≈ 4.9 h |
| 4 | `.fast5`, notebooks 1–3, previous part | `runs/f*/`, `resultats_tous_runs.csv`, `sondes_lineaires.csv`, `diagnostic_chamfer.csv` | 1 × T4, five sessions (`NB_PART=A…E`) | ≈ 29 h |
| 5 | `.fast5`, notebooks 1–4 | `nb5/` (comparison tables, per-read files, Remora reference, throughput) | 1–2 × T4, internet | ≈ 3 h |
| 6 | `.fast5`, notebooks 1–5 | `nb6/` (CSV and LaTeX tables, PDF figures, summary) | CPU only, internet | — |

Interrupted runs resume exactly from their last checkpoint when the output of the previous session is attached; finished runs are reloaded instead of retrained.

## Mapping to the article

| Article | Notebook / file |
|---|---|
| Silver-standard dataset table | 1: section 6, `labels_manifest.json` |
| Partition table, *Leakage-Controlled Data Partitioning* | 2: `split.json`, `split_reads.parquet` |
| Fig. 5, pretext-task table | 2: training log, `ssl_summary.json` |
| Main results table, Fig. 6, memorisation control | 3: sections 13–16 |
| Segmentation baselines table | 3: section 17 |
| Decoding and computational cost | 3: sections 20–21; 5: `debit_meme_gpu.csv` |
| Fig. 7, label-efficiency and seed-level gap tables | 4: sections 10 and 14 |
| Linear-probe table | 4: section 12 (part A) |
| External segmentation and basecalling tables | 5: `comparaison_segmentation*.csv`, `comparaison_basecalling*.csv`; 6: `R8_basecalling_ins_del.csv` |
| File-level statistics table | 6: `R6_cluster_ci.csv` |
| Fig. 8, simulated-signal table | 6: `R5_*`, `R4_*` |
| Fig. 9 | 6: `R8_homopolymers.csv` |

The numbers behind every table and figure of the article are written by the notebooks to their output folders (CSV tables, `history.json` files, execution logs); the figures were then formatted with matplotlib.

## Reproducibility

- **Partition.** Notebook 2 builds the leakage-controlled partition (`split.json`, `split_reads.parquet`) with a fixed seed and records its SHA-256 fingerprint; notebooks 3–6 refuse to run on a different partition. An existing `split.json` attached as an input of notebook 2 is reused unchanged.
- **External tools.** Versions are pinned in the notebooks: Dorado 0.9.6 (models `dna_r9.4.1_e8_{fast,hac,sup}@v3.3`), Remora 3.3.0, Campolina commit `602719f7a89f61c9799b395e9e1d14dc17e334a0`, Squigulator `v0.5.0` (commit `c5f0c61`).
- **Environment.** `requirements-lock.txt` gives the versions recorded by the runs (Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, NumPy 2.1.3, pandas 2.3.3, h5py 3.14.0, pyarrow 23.0.1, mappy 2.31) and, for reference, the other packages of the Kaggle image.
- **Settings.** All settings are given at the top of each notebook; `NB_*` environment variables can override some of them without editing the code.
- **Tests.** `python -m pytest tests/` checks on CPU that the encoder has 2,325,472 parameters and outputs 51 frames per 4,000-sample window, that the bi-head model (3.86 M parameters) outputs 816 frames with one boundary logit and 5 CTC classes, that the pretrained encoder loads into the fine-tuning model, and that notebooks 3–6 share the same model code.
- **Resumption.** Every run records its configuration, the partition fingerprint and the software versions, and interrupted runs resume exactly from their last checkpoint.

## Data

- Raw signal: methylation-free *E. coli* K-12 MG1655 R9.4.1 dataset, Zenodo [10.5281/zenodo.7995806](https://doi.org/10.5281/zenodo.7995806), archive `fast5_5.zip` (90 FAST5 files, one flow cell). The reference genome and the published Guppy, Bonito and Lokatt basecalls come from the same record.
- Campolina weights: Zenodo [10.5281/zenodo.15626806](https://doi.org/10.5281/zenodo.15626806) (`R9_model.pth`); code: <https://github.com/lbcb-sci/Campolina> (commit `602719f`).
- Not in this repository: the raw signals (public on Zenodo), the data partition, the silver-standard labels, the result tables and the trained checkpoints. They are produced by the notebooks and are available from the corresponding author on reasonable request.

## Software

The experiments were run on Kaggle with NVIDIA Tesla T4 GPUs, Python 3.13, PyTorch 2.11 (CUDA 13.0), NumPy 2.1.3, pandas 2.3.3, pysam 0.24.1, mappy 2.31 and Dorado 0.9.6 (the last Dorado release that supports R9.4.1). Notebook 5 installs Remora 3.3.0 in a separate folder and Campolina at a pinned commit; notebook 6 installs Squigulator v0.5.0 from its GitHub release, or builds that tag from source. Python packages are listed in `requirements.txt`, the versions of the runs in `requirements-lock.txt`; every run also records the main versions in its output (`versions` field of the summaries).

Paths are detected automatically on Kaggle; elsewhere they can be set with `NB_INPUT_ROOT`, `NB_WORKDIR` and `NB_SCRATCH`. The other settings are given at the top of each notebook and can be overridden with `NB_*` (notebooks 1–5) or `NB6_*` (notebook 6) environment variables. Unless stated otherwise, random operations use seed 42; the label-efficiency experiments also use seeds 43 and 44.

## Output file and column names

Output file names and table column names are kept exactly as produced for the article, so that the reported tables and figures can be regenerated unchanged. Some of them are in French:

| Name | Meaning |
|---|---|
| `resultats_tous_runs.csv` | results of all runs (notebook 4) |
| `gains_ssl_par_fraction.csv`, `effet_taux_apprentissage.csv`, `effet_decodeur_leger.csv`, `choix_taux_validation.csv` | SimCLR − random gaps per fraction; effect of the learning rate; effect of the light decoder; learning-rate selection |
| `sondes_lineaires.csv` | linear probes |
| `comparaison_segmentation.csv`, `comparaison_basecalling.csv` (`_appariee`: paired) | external comparisons |
| `tableau_principal_equitable.csv` | main table at the selected learning rates |
| `debit_meme_gpu.csv` | throughput on the same GPU |
| `zones_muettes*` | mute zones (Dorado boundaries without any model prediction nearby) |
| `graine`, `taux choisi`, `lr encodeur`, `blocs`, `perte val`, `pas (arret)` | seed, selected learning rate, encoder learning rate, refinement blocks, validation loss, stopping step |
| `encodeur`, `couche`, `frontieres par trame` | encoder, layer, boundaries per frame |
| `groupe` (`1 % pire` / `ordinaire`), `etabli ?` (`oui` / `non`) | group (worst 1 % / ordinary reads), established? (yes / no) |

## Licence

MIT (see `LICENSE`). The Dorado, Remora, Campolina and Squigulator tools are downloaded at run time and remain under their own licences.

## Citation

If you use this code, please cite (metadata also in `CITATION.cff`):

> T. Hamouda, R. Ejbali. *Joint Nanopore Signal Segmentation and Basecalling with a Shared Encoder: A Leakage-Controlled Evaluation of Self-Supervised Pretraining.* Computer Methods and Programs in Biomedicine (submitted).
