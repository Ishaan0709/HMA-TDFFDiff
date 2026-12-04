# research-code · HMA-TDFFDiff training & evaluation

This folder is the **research computation** behind our paper. It is separate from the website in the repository root, and nothing here is needed to view the website.
Source: team repository [Sneha-2045/Brain_Tumor_segmentation](https://github.com/Sneha-2045/Brain_Tumor_segmentation) (CPG 2026-151, TIET).

## What is in this folder

| File | What it is | Dataset | Dice printed in the notebook |
|---|---|---|---|
| `2020-5.ipynb` | **Main experiment**: full HMA-TDFFDiff model (encoder, HMA, TDFF, refinement, edge loss), training and test evaluation | BraTS2020 | 0.8878 (paper result) |
| `2021.ipynb` | **Main experiment** on BraTS2021: the same model, data preparation, training and evaluation | BraTS2021 | see the notebook's final evaluation cell (paper: 0.8604) |
| `dpm_cma (1)-2.ipynb` | Configuration study: diffusion-inspired model with cross-modal attention (`DPM_CMA`) | BraTS2020 | 0.8441 |
| `dpm_cma-Hma-2.ipynb` | Configuration study: adds Hierarchical Multimodal Attention (`DPM_HMA`) | BraTS2020 | 0.8903 |
| `dpm_cma-Hma-tdff-2.ipynb` | Configuration study: adds Temporal Dynamic Fourier Fusion (`DPM_HMA_TDFF`) | BraTS2020 | 0.8777 |
| `best_dpm_cma.pth` | Trained checkpoint saved by `dpm_cma (1)-2.ipynb` | | |
| `best_dpm_hma.pth` | Trained checkpoint saved by `dpm_cma-Hma-2.ipynb` | | |
| `best_dpm_hma_tdff.pth` | Trained checkpoint saved by `dpm_cma-Hma-tdff-2.ipynb` | | |

Each checkpoint is a dictionary with the keys `model_state_dict`, `optimizer_state_dict`, `epoch` and `val_loss`.

## How to open the notebooks

**A. Just read them (no install).** Click any `.ipynb` on GitHub. The code, outputs, plots and metrics are rendered in the browser. Very large notebooks may show "Unable to render". In that case use option B or C, or paste the file's URL into <https://nbviewer.org>.

**B. Google Colab (free GPU).**
1. Open `https://colab.research.google.com/github/Ishaan0709/HMA-TDFFDiff/blob/main/research-code/2020-5.ipynb`, replacing the file name as needed.
2. Set **Runtime → Change runtime type → GPU**.
3. Download the dataset (see below) into the Colab session, then run the cells from top to bottom.

**C. Locally with Jupyter.**
```bash
git clone https://github.com/Ishaan0709/HMA-TDFFDiff.git
cd HMA-TDFFDiff/research-code
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # CUDA build; drop the index URL for CPU
pip install nibabel numpy matplotlib seaborn scikit-learn tqdm psutil pillow jupyter
jupyter notebook
```
Training needs an NVIDIA GPU. The notebooks were run with batch size 16, AdamW (lr 1e-4) and 20 epochs.

## Getting the data (BraTS)

The datasets are not included because they are large and governed by the BraTS licence.

- **BraTS2020**: the notebooks download the Kaggle mirror `awsaf49/brats20-dataset-training-validation`. Put your own `kaggle.json` API token next to the notebook, then run the Kaggle cells. The data ends up in `BraTS2020/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/`.
- **BraTS2021**: `2021.ipynb` extracts the BraTS2021 training archive into `BraTS2021/BraTS2021_TrainingData/` (`BraTS2021_*` patient folders).

Each patient folder holds the T1, T1ce, T2, FLAIR and segmentation NIfTI volumes. The notebooks extract 2D axial slices (240 × 240), z-score normalise them and binarise the whole-tumor label.

## Re-using a trained checkpoint

1. Run the notebook's cells **up to and including the model class** (e.g. `DPM_HMA_TDFF`) and the dataset / loader cells.
2. Then:
```python
import torch
ckpt = torch.load("best_dpm_hma_tdff.pth", map_location="cpu")
model = DPM_HMA_TDFF().to(device)            # same constructor as in the notebook
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print("epoch:", ckpt["epoch"], "val loss:", ckpt["val_loss"])
```
3. Run the notebook's evaluation cells to reproduce Dice, IoU and the other metrics, plus the figures.

## Notes
- The evaluation is **ground-truth-conditioned**: at test time the network receives a noisy version of the expert mask. Results are therefore not MRI-only inference. This is discussed in the paper and shown in the website's Noise lab.
- Train / validation / test splits are made at **slice level**.
- This is a research prototype, not a medical device.
