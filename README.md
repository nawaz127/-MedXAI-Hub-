 MedXAI Hub – Multi-Modal Medical Imaging XAI Platform

**MedXAI Hub** is a research prototype that unifies three of my medical imaging projects into a single web app:

- **Lung CT** 3-class classifier (Normal / Benign / Malignant)
- **Brain MRI** tumor classifier (brain_glioma / brain_menin / brain_tumor)
- **SkinBench** multilayer skin disease classifier (L1–L3 with subclasses)

The app provides:

- Class predictions with calibrated probabilities  
- **Grad-CAM explanations** overlaid on the original image  
- A simple **compliance-aware wrapper** (anonymisation, audit logging, clear "not a medical device" notice)

> ⚠️ **Important:** MedXAI Hub is a **research/demo tool only**.  
> It is **not** a medical device and must not be used for real clinical decisions.

---

## 🎯 Key Features

- **Multi-modal support**
  - Lung CT, Brain MRI and Skin Lesion pipelines in one interface.
- **Multiple deep models**
  - CNNs, ViT and hybrid **ResViT** models for CT and MRI.
  - ResNet50 + DenseNet-based multilayer architecture for SkinBench.
- **Explainable AI (XAI)**
  - Grad-CAM overlays highlight the image regions that influenced the model.
- **Multilayer skin classifier**
  - L1: Normal vs Abnormal  
  - L2: 8 abnormal disease classes  
  - L3: Subclasses for Eczema / Fungal / Pox
- **Compliance-aware design**
  - Simple anonymisation (no PHI stored in filenames or logs).
  - CSV-based audit log of each prediction (timestamp, modality, model, etc.).
  - Clear "research only" disclaimer in the UI.

---

## 🧱 Project Structure

```text
MedXAI Hub/
├── app/
│   └── app.py                  # Streamlit UI (MedXAI Hub)
├── services/
│   ├── lung_ct_service.py      # Lung CT models + Grad-CAM
│   ├── brain_mri_service.py    # Brain MRI models + Grad-CAM
│   └── skinbench_service.py    # SkinBench L1–L3 routing + Grad-CAM
├── compliance/
│   └── logging_utils.py        # CSV audit logging
├── xai/
│   └── gradcam_common.py       # Generic Grad-CAM helper (for CNNs)
├── models_checkpoints/
│   ├── lung_ct/
│   │   ├── resnet_50.pt
│   │   ├── vit.pt
│   │   └── res_vit.pt
│   ├── brain_mri/
│   │   ├── resnet_50.pt
│   │   ├── vit.pt
│   │   └── res_vit.pt
│   └── skinbench/
│       ├── L1_resnet_50.pt
│       ├── L2_densenet.pt
│       └── L3_densenet.pt
└── README.md
```

The `.pt` files are trained on public datasets in the original project repos (Lung CT, Brain MRI, SkinBench).

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/nawaz127/-MedXAI-Hub-.git
cd "MedXAI-Hub"
```

### 2. Create and activate environment (example with conda)

```bash
conda create -n medxai python=3.10
conda activate medxai
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Typical requirements (adjust to your environment):

```txt
torch
torchvision
numpy
pillow
streamlit
matplotlib
opencv-python
```

### 4. Add model checkpoints

Place your trained weights under `models_checkpoints/` exactly as:

```text
models_checkpoints/
  lung_ct/
    resnet_50.pt
    vit.pt
    res_vit.pt
  brain_mri/
    resnet_50.pt
    vit.pt
    res_vit.pt
  skinbench/
    L1_resnet_50.pt
    L2_densenet.pt
    L3_densenet.pt
```

### 5. Run the app

```bash
streamlit run app/app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## 🖥️ Using the App

### Common flow

1. **Choose modality** in the sidebar:
   - Lung CT
   - Brain MRI
   - Skin Lesion

2. **Upload an image** (JPG/PNG; DICOM should be converted to image first).

3. **Select the model** (ResNet50 / ViT-B/16 / ResViT where available).

4. Click **Analyze**.

### Lung CT & Brain MRI

- Shows selected model name, predicted class, and probability for each class.
- Grad-CAM overlay shows the most influential regions on the scan.

### SkinBench (Skin Lesion)

- **L1** – Normal vs Abnormal
  - Slider τ controls how strict "Normal" is.
  - If Abnormal:
    - **L2** – 8 abnormal diseases (e.g., Acne, Scabies, Pox, …)
    - If the prediction is Eczema / Fungal / Pox → **L3** subclass head runs  
      (Atopic vs Seborrhoeic Dermatitis, Candidiasis vs Tinea, Chickenpox vs Monkeypox).

- Each level shows:
  - Predicted label + confidence
  - Full probability distribution
  - Grad-CAM overlay

---

## 🛡️ Compliance & Limitations

### Research-only prototype

- Not validated clinically.
- Not approved by any regulatory body (FDA, EMA, etc.).

### Privacy

- App assumes that uploaded images are de-identified.
- Prediction logs store only: timestamp, modality, model, predicted class, confidence.

### Bias & generalisation

- Models are trained on specific public datasets; performance may degrade on new scanners, populations, or acquisition protocols.

### Human in the loop

- Outputs are intended for educational and research use to study XAI, not to replace medical experts.

---

## 🧩 Possible Extensions

- Add DICOM support with automatic de-identification.
- Expose evaluation dashboards for:
  - ROC / PR curves
  - Calibration plots
  - Confusion matrices per task
- Add simple user authentication and role-based access.
- Containerise with Docker for easier deployment.

---

## 📜 Citation / Acknowledgement

If you use ideas from this project in academic work, you can cite it informally as:

> **MedXAI Hub – Multi-Modal Medical Imaging XAI Platform** (2025).  
> Author: Shah Nawaz  
> Contact: shahnawazdiu0@diu.edu.bd

---

## 📝 License

This project is intended for research and educational purposes only. Please consult with appropriate regulatory bodies before any clinical or commercial use.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

---

## 📧 Contact

**Shah Nawaz**  
Email: shahnawazdiu0@diu.edu.bd  
Institution: Daffodil International University (DIU)

---

*Built with ❤️ for advancing explainable AI in medical imaging research*
