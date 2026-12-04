# HMA-TDFFDiff · Brain Tumor Segmentation

**Hierarchical Multimodal Attention and Temporal Dynamic Fourier Feature Fusion for Brain Tumor Segmentation**

Capstone project **CPG 2026-151**, Computer Science & Engineering Department, Thapar Institute of Engineering & Technology, Patiala.
**Team:** Sneha Gupta (leader), Ishaan Sharma, Mehak, Lovenish Attri, Sunita. **Mentor:** Dr. Rahul Nijhawan.

| | Link |
|---|---|
| 🌐 **Live demo website** | **https://ishaan0709.github.io/HMA-TDFFDiff/** |
| 📄 Research paper | [`paper.pdf`](paper.pdf), or the **Our Research Paper** button on the website |
| 🖥️ Presentation | [`slides.pptx`](slides.pptx) / [`slides.pdf`](slides.pdf), or the **Presentation** button on the website |
| 🧠 Research code (training and evaluation) | [`research-code/`](research-code/) |

This repository holds **two separate things**, which work independently:

1. **The live demo website** (the files in the repository root). This is a static site served by GitHub Pages. It runs entirely in the browser: it replays the pipeline on real test slices, computes metrics live, and includes the noise lab, the Fourier lab and the architecture explorer.
2. **The research computation code** (the [`research-code/`](research-code/) folder). These are the Jupyter notebooks that trained and evaluated HMA-TDFFDiff on BraTS2020 / BraTS2021 on a GPU, plus the trained checkpoints. They come from the team repository [Sneha-2045/Brain_Tumor_segmentation](https://github.com/Sneha-2045/Brain_Tumor_segmentation).

Neither part needs the other. Changing the website does not affect the notebooks, and the reverse is also true.

---

## Repository structure

```
HMA-TDFFDiff/
│
├── index.html            ← website page (open this)
├── styles.css            ← website design
├── app.js                ← all live computations (metrics, HD95, FFT, noise, parameter counter)
│
├── paper.pdf             ← our research paper
├── page-01 … page-23.jpg ← paper pages for the built-in reader
├── slides.pptx           ← final presentation (PowerPoint)
├── slides.pdf            ← same presentation as PDF
├── slide-01 … slide-18.jpg ← slide images for the built-in slideshow
│
├── tdff1…5_*.png         ← demo test slices: full model (DPM + HMA + TDFF)
├── hma1…5_*.png          ← demo test slices: DPM + HMA
├── cma1…5_*.png          ← demo test slices: DPM + CMA
│     (*_flair = MRI input, *_gt = expert mask, *_pred = model output)
├── mod_t1/t1ce/t2/flair.png ← example of the four MRI sequences
├── arch.jpg, modules.jpg ← architecture figures from the paper
├── loss2020.jpg, loss2021.jpg, dice2021.jpg, roc2021.jpg ← training curves
├── team.jpg              ← team photo
│
└── research-code/        ← RESEARCH COMPUTATION (separate from the website)
    ├── README.md                    ← how to run the notebooks
    ├── 2020-5.ipynb                 ← main experiment, BraTS2020 (paper result: Dice 0.8878)
    ├── 2021.ipynb                   ← main experiment, BraTS2021 (paper result: Dice 0.8604)
    ├── dpm_cma (1)-2.ipynb          ← configuration study: DPM + CMA
    ├── dpm_cma-Hma-2.ipynb          ← configuration study: DPM + HMA
    ├── dpm_cma-Hma-tdff-2.ipynb     ← configuration study: DPM + HMA + TDFF
    ├── best_dpm_cma.pth             ← trained checkpoint, DPM + CMA
    ├── best_dpm_hma.pth             ← trained checkpoint, DPM + HMA
    └── best_dpm_hma_tdff.pth        ← trained checkpoint, DPM + HMA + TDFF
```

> The website files sit in the root because GitHub Pages serves the site from there. Everything about training lives in `research-code/`.

---

## 1 · Opening the website

**Easiest:** open **https://ishaan0709.github.io/HMA-TDFFDiff/**. Nothing needs to be installed.

**On your own computer:**
```bash
git clone https://github.com/Ishaan0709/HMA-TDFFDiff.git
cd HMA-TDFFDiff
python -m http.server 8000        # any static server works
# then open  http://localhost:8000  in Chrome / Edge / Firefox
```
Do not double-click `index.html` directly. Browsers block canvas pixel access on `file://`, so the live metrics would not load.

### What you can do on the website
| Section | What happens (all in your browser) |
|---|---|
| **Live demo studio** | Pick one of 15 test slices and press **Run**. The pipeline replays, then Dice, IoU, precision, recall, specificity, **HD95** and area ratio are computed live. Views include an error map (TP / FP / FN), a GT ↔ prediction wipe and a magnifier lens. There is also a **Human vs model** challenge and bring-your-own-mask scoring. |
| **Architecture explorer** | Click layers. The parameter counter, worked out from the layer equations, reaches exactly **1,561,353**. |
| **Noise lab** | Forward noising with ᾱ<sub>t</sub> = e<sup>−0.02t</sup>, plus a label-leakage meter. |
| **Fourier lab** | A real 2-D FFT shows TDFF ≡ spatial addition (max error ≈ 1e-14), and previews learned spectral weights. |
| **Results** | Metrics for both datasets, a confusion matrix with live MCC / balanced accuracy, a SOTA comparison and curves. |
| **Our Research Paper / Presentation** | Built-in reader and slideshow. **▶ Slideshow** gives a full-screen view like PowerPoint (← → or click to move, Esc to exit). |

**Keyboard:** `P` presentation mode, `← →` move between sections or slides, `R` run the demo (in presentation mode), `F` full screen inside the reader or slideshow, `Esc` close.

The prediction masks shown on the website are the real outputs of our trained checkpoints (computed on GPU with the notebooks in `research-code/`). The browser does not run the PyTorch network itself; it replays the outputs and recomputes every metric from them.

---

## 2 · Running the research code

See **[`research-code/README.md`](research-code/README.md)** for the full guide: dataset download, environment, which notebook trains which model, and how to load the checkpoints.

---

## Results (test split, ground-truth-conditioned protocol)

| Dataset | Dice | IoU | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| BraTS2020 | **0.8878** | 0.7982 | 0.8895 | 0.8861 | 0.9975 |
| BraTS2021 | **0.8604** | 0.7551 | 0.7744 | 0.9680 | 0.9937 |

Limitations, stated openly in the paper and on the website: the noisy mask comes from the ground truth at test time (so this is not MRI-only inference), and the data is split at slice level rather than patient level.

*Research prototype, not a medical device. Data: BraTS2020 / BraTS2021 public challenge datasets.*
