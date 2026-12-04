# HMA-TDFFDiff · Interactive Live Demo

Website for the capstone project **CPG 2026-151**, *HMA-TDFFDiff: Hierarchical Multimodal Attention and Temporal Dynamic Fourier Feature Fusion for Brain Tumor Segmentation*. The project is from the Computer Science & Engineering Department, Thapar Institute of Engineering & Technology, Patiala, under the mentorship of Dr. Rahul Nijhawan.

**Team:** Sneha Gupta (leader), Ishaan Sharma, Mehak, Lovenish Attri, Sunita

## What the site does
Everything runs in the browser. There is no server and no build step.

| Section | What is computed live |
|---|---|
| **Live demo studio** | Pipeline replay on 15 real test slices from three model configurations. Live Dice, IoU, precision, recall, specificity, **HD95** and area ratio. Also: an error map (TP / FP / FN), a GT ↔ prediction wipe, a magnifier lens, a **"Human vs model"** drawing challenge, and bring-your-own-mask scoring. |
| **Architecture explorer** | Clickable blocks. The parameter counter is computed from the layer equations and reaches exactly **1,561,353**. There is also a width what-if. |
| **Diffusion noise lab** | Real forward noising with ᾱ<sub>t</sub> = e<sup>−0.02t</sup>, the 60 × 60 view the model sees, and a label-leakage meter (Pearson correlation). |
| **Fourier lab** | A real 2-D FFT (radix-2, 128²) shows TDFF ≡ spatial addition (max error ≈ 1e-14), plus a preview of learned spectral weights. |
| **Results** | Metric bars, a confusion matrix with derived MCC and balanced accuracy, a SOTA comparison and the training curves. |

The prediction masks are the outputs of our trained PyTorch checkpoints (run on GPU, the same slices as the figures in the paper). The browser replays the pipeline and recomputes every metric from those masks.

Click **Our Research Paper** or **Presentation** to open the built-in readers; both have a full-screen button (or press **F**). Press **P** for presentation mode. Use ← / → to move between sections, and press **R** to run the demo while presenting.

## Run locally
```bash
python -m http.server 8000
# then open http://localhost:8000
```
A local server is needed because canvas pixel access is blocked on `file://`.

## Files
- `index.html`, `styles.css`, `app.js`: the site, in vanilla JS with no dependencies
- `paper.pdf`, `page-*.jpg`: our research paper (PDF + page images for the built-in reader)
- `slides.pdf`, `slides.pptx`: final presentation
- `*_flair.png`, `*_gt.png`, `*_pred.png`: test slices (FLAIR, expert mask, model output) for the full model (`tdff*`), DPM+HMA (`hma*`) and DPM+CMA (`cma*`)
- `arch.jpg`, `modules.jpg`, curve images: figures from the paper

Data: BraTS2020 / BraTS2021 public challenge datasets. This is a research prototype and not a medical device.
