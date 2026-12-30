# AMPF-Net: Attention-Guided Multimodal Physiological Signal Fusion Network for Driver Cognitive Workload Recognition

<div align="center">
  <img src="framework.png" alt="AMPF-Net extracts features from EEG, ECG, EDA, and gaze with GL-STFB and fuses them with RCFM to classify workload as high or low." width="600">
</div>

## Introduction

This repository contains the PyTorch implementation of [AMPF-Net](https://arxiv.org/abs/2612.40852), which classifies a driver's cognitive workload as low or high using EEG, ECG, EDA, and gaze.

The Global-Local Spatio-Temporal Feature Extraction Backbone ([GL-STFB](ampf_net/gl_stfb.py)) extracts features from each signal at multiple time scales. The Round-Robin Cross-Attention Fusion Module ([RCFM](ampf_net/rcfm.py)) lets each modality attend to the other three before the classifier combines their representations.

## Environment Setup

### System Requirements

- Python 3.12
- CUDA 12.1 (optional, for GPU acceleration)
- 16GB+ RAM (recommended)

### Installation Steps

1. **Clone the repository**

   ```bash
   git clone https://github.com/Wenzhuo-Liu/AMPF-Net
   cd AMPF-Net
   ```

2. **Create a virtual environment**

   ```bash
   conda create -n AMPF python=3.12 -y
   conda activate AMPF
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

## Dataset

This project uses the **CL-Drive** dataset for driver cognitive workload recognition.

- [CL-Drive dataset on Borealis](https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/JJ2YZZ) (Prithila Angkan, 2025)

Download the preprocessed dataset from [Baidu Netdisk](https://pan.baidu.com/s/1i5EEUziKkC21P71oQcnRDQ) (Code: `1km6`).

## Usage

### Training (10-Fold Cross-Validation)

```bash
python main.py
```

The script runs stratified 10-fold cross-validation on CL-Drive and saves `history.json` and `results.json` in `./results/`.

## Project Structure

```text
.
├── ampf_net/
│   ├── __init__.py
│   ├── dataset.py       # CL-Drive dataset loader
│   ├── gl_stfb.py       # GL-STFB with LMSM, CSIM, and DGASW
│   ├── rcfm.py          # RCFM with R2F and GTM
│   └── model.py         # AMPF-Net architecture and classifier
├── data/
│   └── four_modal_processed.npz
├── main.py              # 10-fold cross-validation
├── requirements.txt
├── framework.png
└── README.md
```

## Citation

<details>
<summary>BibTeX for the AMPF-Net paper</summary>

```bibtex
@misc{liu2026ampfnet,
  title = {Attention-Guided Multimodal Physiological Signal Fusion Network for Driver Cognitive Workload Recognition},
  author = {Liu, Wenzhuo and Duan, Yifan and Guo, Qiannan and Du, Yunsheng and Chen, Zhaokun and Zhou, Zikun and Li, Zirui and Lv, Chen and Wang, Wenshuo and Liu, Huaping},
  year = {2026},
  eprint = {2612.40852},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO}
}
```

</details>

## Dataset License

The preprocessed [CL-Drive data](https://doi.org/10.5683/SP3/JJ2YZZ) is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
