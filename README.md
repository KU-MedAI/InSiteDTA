![InSiteDTA_logo](https://github.com/user-attachments/assets/4fe00f45-e2e1-49cf-b08f-42cfd1370883)

<p align="center">
    <a href="#Architecture">Architecture</a>
     · 
    <a href="#Installation">Installation</a>
     · 
    <a href="#Quick-Start-Example">Quick Start</a>
     · 
    <a href="#Training-With-Your-Own-Data">Training with your own data</a>
     · 
    <a href="#Reproduce-Paper-Results">Reproduce paper</a>
</p>

<p align="center">
    <b><a href="https://doi.org/10.1186/s13321-026-01335-x">🔗 Journal of Cheminformatics (2026)</a></b>
</p>

**InSiteDTA** is a complex-free deep learning model for protein-ligand binding affinity prediction with internal binding site detection.

**Key Features:**

- Complex-free design: no molecular docking required
- Internal binding site detection: no explicit binding site input required
- Robust performance on imperfect structural inputs

---

## Architecture

![InSiteDTA_Github_overview](https://github.com/user-attachments/assets/ca3ab99e-8c82-43d9-b21c-a7d702cd504e)

---

## Installation

### 1. Clone repository

```bash
git clone https://github.com/KU-MedAI/InSiteDTA.git
cd InSiteDTA
```

### 2. Set up the uv environment

If you need to install uv, follow the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```bash
uv sync
```

GPU runs require an NVIDIA driver compatible with CUDA 11.8.

**Tested environment**

- Linux x86-64 with an NVIDIA A100
- uv 0.7.6
- Python 3.9.19
- PyTorch 2.5.1+cu118
- PyTorch Geometric 2.6.1

Run the examples from the repository root.

---

## Quick Start Example

```bash
uv run python 01-inference.py \
    --pdb_path ./src/data/samples/4gkm/4gkm_protein.pdb \
    --smiles "Cc1ccc(c(c1)C(=O)[O-])Nc1ccccc1C(=O)[O-]" \
    --ckpt ./src/ckpt/CleanSplit_fold0_s312_teacher.pt
```

On the tested GPU setup, this example predicted a binding affinity of **4.1745 pK**.

> Optional: `--save_bs_pdb <path>` exports the predicted binding-site residues as a PDB (`--save_voxel_pdb <path>` for the raw voxel grid; `--bs_threshold` tunes the probability cutoff).

---

## Training With Your Own Data

### Step 1: Prepare Data Structure

Organize your data in nested structure (PDBbind format):

```
raw_data/
├── {pdb_id}/
│   ├── {pdb_id}_protein.pdb
│   └── {pdb_id}_pocket.pdb
...
```

Prepare SMILES CSV file (`smiles.csv`):

```csv
PDB_ID,Canonical SMILES
1abc,CCO
1def,c1ccccc1
```

For training, prepare affinity index JSON (`affinity.json`) with pK labels:

```json
{"1abc": 5.2, "1def": 7.8}
```

> **Note:** Affinity labels are loaded from `--index_file` (default: `src/data/index/affinity_index_pdbbind2020.json`). For affinity training, include an entry for every sample.

### Step 2: Preprocess

```bash
uv run python 02-preprocess.py \
    --raw_dir ./raw_data \
    --save_dir ./preprocessed \
    --smiles_csv ./smiles.csv \
    --index_file ./affinity.json \
    --test_key_file none \
    --center_method intelligent \
    --voxel_size 2 \
    --n_voxels 32 \
    --device 0
```

`02-preprocess.py` generates ligand and protein inputs:

- `./preprocessed/input_ligand/{pdb_id}_ligand.pkl`
- `./preprocessed/input_protein/{pdb_id}_voxel.pkl`
- `./preprocessed/input_protein/{pdb_id}_center.pkl`
- `./preprocessed/data_config_YYMMDD-HHMMSS.json`

Set `--test_key_file` to a text file containing one test PDB ID per line, or use
`none` to create reproducible random validation and test splits using `--seed`.

### Step 3: Train

```bash
WANDB_MODE=disabled uv run python 03-train.py \
    --data_config ./preprocessed/data_config_YYMMDD-HHMMSS.json \
    --save_dir ./checkpoints \
    --device 0 \
    --epochs 300 \
    --batch_size 48
```

Replace the JSON filename with the exact file printed by preprocessing.
`WANDB_MODE=disabled` disables Weights & Biases logging; omit it to use configured W&B logging.

Training uses **self-distillation** (an EMA teacher) and saves two checkpoints to `--save_dir`:

- `{split}_s{seed}_{timestamp}.pt` — student
- `{split}_s{seed}_{timestamp}_teacher.pt` — EMA teacher (**use this for inference / reproduce**)

A `{split}_s{seed}_{timestamp}_results.json` with student/teacher metrics is also written.
The saved teacher is then evaluated on the test split with six-view affinity
averaging; test metrics are added to the same JSON. The best epoch is selected
by student validation PCC, falling back to validation loss when PCC is undefined.

---

## Reproduce Paper Results

Run evaluation across the benchmark scenarios (`--scenario`: `crystal`, `redocked`, `p2rank`, `alphafold`):

Crystal/redocked evaluation uses the bundled equivalent-pocket labels at
`src/data/index/pdbbind2016_equivalent_pockets.npz` (override with `--equivalent_pockets <path>`).

```bash
# Evaluate on Coreset_crystal with 6-face TTA
uv run python 04-reproduce.py --ckpt src/ckpt/CleanSplit_fold0_s*_teacher.pt --scenario crystal --use_tta --device 0 --batch_size 24

# Evaluate on Coreset_redocked with 6-face TTA
uv run python 04-reproduce.py --ckpt src/ckpt/CleanSplit_fold0_s*_teacher.pt --scenario redocked --use_tta --device 0

# Evaluate on Coreset_p2rank with 6-face TTA
uv run python 04-reproduce.py --ckpt src/ckpt/CleanSplit_fold0_s*_teacher.pt --scenario p2rank --use_tta --device 0

# Evaluate on Coreset_alphafold with 6-face TTA
uv run python 04-reproduce.py --ckpt src/ckpt/CleanSplit_fold0_s*_teacher.pt --scenario alphafold --use_tta --device 0
```

The script will:

1. Prepare ligand features from SMILES
2. Voxelize protein structures
3. Evaluate affinity predictions with 6-face TTA (`--ckpt` accepts multiple, e.g. multiple seeds)
4. Report aggregated metrics — mean ± std (PCC, RMSE, MAE, DCC, DCC_SR, DVO)

The Crystal command reproduced the aggregate metrics of the previous Conda setup at the reported precision across all 285 complexes and three bundled checkpoints.

Inputs are cached under `model_input/ligands` and `model_input/proteins_<scenario>`.
Regenerate the relevant cache when changing preprocessing settings. Pocket scoring
uses rank-1 connected components and, for crystal/redocked, equivalent ground-truth
pockets; it differs from the legacy voxel metrics reported after training.
The AlphaFold CLI evaluates all 285 paired inputs. The paper comparison excludes
`4agn`, `4agq`, and `5aba` because P2Rank failed to detect pockets on their predicted
structures, leaving 282 complexes. InSiteDTA does not require these pockets; the
exclusion ensures a common evaluation set with pocket-dependent baselines.

---

## Output

**Inference (01-inference.py):**

- Predicted binding affinity in pK scale (higher values = stronger binding)

**Training (03-train.py):**

- Student checkpoint: `{save_dir}/{split}_s{seed}_{timestamp}.pt`
- EMA teacher checkpoint: `{save_dir}/{split}_s{seed}_{timestamp}_teacher.pt` (used for inference / reproduce)
- Training results: `{save_dir}/{split}_s{seed}_{timestamp}_results.json`

**Reproduce (04-reproduce.py):**

- Aggregated metrics across the provided checkpoints (mean ± std): PCC, RMSE, MAE, DCC, DCC_SR, DVO

---

## Data

**$Coreset_{crystal}$**

- Standard benchmark dataset from PDBbind

**$Coreset_{redocked}$**

- Coreset with redocked ligand in the native pocket

**$Coreset_{p2rank}$**

- Ligand redocked into the pocket predicted by P2Rank
([Krivák & Hoksza, 2018](https://doi.org/10.1186/s13321-018-0285-8))

**$Coreset_{alphafold}$**

- Protein structures predicted by ColabFold
([Mirdita et al., 2022](https://doi.org/10.1038/s41592-022-01488-1))
using AlphaFold-Multimer
([Evans et al., 2022](https://doi.org/10.1101/2021.10.04.463034))
(imperfect-structure benchmark)

## Citation

TBD
