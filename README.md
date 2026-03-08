# 🧠 VISO AI — Intelligent Face Recognition System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Deep%20Learning-FaceNet%2FdLib-red?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow?style=for-the-badge" />
</p>

---

## 📌 Project Overview

**VISO AI** ek AI/ML-based **Face Recognition System** hai jo real-time mein faces detect, recognize aur classify karta hai. Ye system kisi bhi person ka face capture karke usse database mein stored faces se match karta hai aur output deta hai — **Known** ya **Unknown**.

### 🎯 Main Objectives:
- 📸 Real-time face detection using webcam/camera
- 🧬 Face feature extraction using Deep Learning (FaceNet / dlib)
- 🗄️ Face embeddings ko database mein store karna
- ✅ Known faces ko recognize karna aur Unknown faces ko flag karna
- 📊 Attendance system / Access control jaisa real-world use case

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     VISO AI - Face Recognition Pipeline            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   📷 Input Image/Video                                              │
│         │                                                           │
│         ▼                                                           │
│   ┌──────────────┐                                                  │
│   │ Pre-Processing│  ← Resize, Normalize, Face Alignment            │
│   └──────┬───────┘                                                  │
│          │                                                          │
│          ▼                                                          │
│   ┌──────────────────┐                                              │
│   │ Face Detection    │  ← Haar Cascade / MTCNN / dlib HOG          │
│   └──────┬───────────┘                                              │
│          │                                                          │
│          ▼                                                          │
│   ┌──────────────────┐                                              │
│   │ Feature Extraction│  ← FaceNet / dlib ResNet (128-d embedding)  │
│   └──────┬───────────┘                                              │
│          │                                                          │
│          ▼                                                          │
│   ┌──────────────────┐      ┌─────────────────┐                    │
│   │   Classifier      │◄────│  Face Database   │                    │
│   │ (SVM / KNN /      │     │  (Embeddings +   │                    │
│   │  Cosine Similarity)│     │   Labels)        │                    │
│   └──────┬───────────┘      └─────────────────┘                    │
│          │                                                          │
│          ▼                                                          │
│   ┌──────────────────┐                                              │
│   │  Output Image     │                                             │
│   │  ✅ Known (Name)  │                                             │
│   │  ❌ Unknown       │                                             │
│   └──────────────────┘                                              │
│                                                                     │
│   ┌─────────────────────────────────────────────────┐               │
│   │         Meta-Recognition / Monitoring            │               │
│   │  • Confidence Score Tracking                     │               │
│   │  • Low-confidence → Request More Data / Re-train │               │
│   │  • Logging & Analytics Dashboard                 │               │
│   └─────────────────────────────────────────────────┘               │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| **Language** | Python 3.10+ |
| **Face Detection** | OpenCV (Haar Cascade), dlib (HOG + CNN), MTCNN |
| **Feature Extraction** | FaceNet (InceptionResNet), dlib ResNet (128-d embeddings) |
| **Classifier** | SVM, KNN, Cosine Similarity |
| **Deep Learning Framework** | TensorFlow / PyTorch |
| **Image Processing** | OpenCV, Pillow, NumPy |
| **Database** | SQLite / JSON (face embeddings store) |
| **GUI (Optional)** | Tkinter / Streamlit / Flask Web App |
| **Deployment** | Flask API / Streamlit Dashboard |

---

## 📁 Project Folder Structure

```
VISO_AI/
│
├── README.md                    # 📄 Project documentation (ye file)
├── requirements.txt             # 📦 Python dependencies
├── setup.py                     # ⚙️ Project setup script
├── .gitignore                   # 🚫 Git ignore rules
│
├── config/
│   └── config.yaml              # 🔧 Configuration settings
│
├── data/
│   ├── raw/                     # 📸 Raw face images (organized by person name)
│   │   ├── person_1/
│   │   ├── person_2/
│   │   └── ...
│   ├── processed/               # 🔄 Pre-processed & aligned faces
│   └── embeddings/              # 🧬 Saved face embeddings (.pkl / .npy)
│
├── models/
│   ├── face_detector/           # 🔍 Pre-trained face detection models
│   ├── face_recognizer/         # 🧠 Trained face recognition models
│   └── classifier/              # 📊 Trained classifier (SVM/KNN)
│
├── src/
│   ├── __init__.py
│   ├── face_detection.py        # 🔍 Face detection module
│   ├── face_preprocessing.py    # 🔄 Image preprocessing & alignment
│   ├── feature_extraction.py    # 🧬 Face embedding extraction
│   ├── classifier.py            # 📊 Face classification (Known/Unknown)
│   ├── database.py              # 🗄️ Face database management
│   ├── recognition_pipeline.py  # 🔗 Complete recognition pipeline
│   └── utils.py                 # 🛠️ Utility functions
│
├── app/
│   ├── main.py                  # 🚀 Main application entry point
│   ├── webcam_recognizer.py     # 📷 Real-time webcam recognition
│   ├── register_face.py         # ➕ Register new face to database
│   └── streamlit_app.py         # 🌐 Streamlit web dashboard (optional)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # 📊 Data analysis & visualization
│   ├── 02_model_training.ipynb      # 🧠 Model training experiments
│   └── 03_evaluation.ipynb          # 📈 Model evaluation & results
│
├── tests/
│   ├── test_detection.py        # ✅ Unit tests for detection
│   ├── test_recognition.py      # ✅ Unit tests for recognition
│   └── test_pipeline.py         # ✅ Integration tests
│
├── docs/
│   ├── architecture.md          # 📐 Detailed architecture docs
│   └── api_reference.md         # 📚 API documentation
│
└── screenshots/                 # 🖼️ Project screenshots & demos
    └── ...
```

---

## 🗺️ Implementation Plan (Phase-wise)

### 📌 Phase 1: Project Setup & Environment (Day 1)
- [x] README.md banao ✅
- [ ] Virtual environment setup (`venv` / `conda`)
- [ ] `requirements.txt` create karo
- [ ] `.gitignore` setup karo
- [ ] Folder structure create karo
- [ ] Config file setup karo

### 📌 Phase 2: Face Detection Module (Day 2-3)
- [ ] OpenCV Haar Cascade se basic face detection
- [ ] dlib HOG-based face detector implement karo
- [ ] MTCNN (Multi-task CNN) face detector add karo
- [ ] Webcam se real-time face detection test karo
- [ ] Multiple faces detect karna support karo

### 📌 Phase 3: Pre-processing & Face Alignment (Day 3-4)
- [ ] Face crop aur resize karo (standard size: 160x160)
- [ ] Face alignment using facial landmarks (dlib 68-point)
- [ ] Image normalization (pixel values 0-1)
- [ ] Data augmentation (flip, rotate, brightness)
- [ ] Processed images save karo `data/processed/` mein

### 📌 Phase 4: Feature Extraction — Face Embeddings (Day 4-5)
- [ ] FaceNet model load karo (pre-trained)
- [ ] Ya dlib ka `face_recognition` library use karo (128-d embeddings)
- [ ] Har face ka embedding vector generate karo
- [ ] Embeddings ko `.pkl` / `.npy` file mein save karo
- [ ] Embedding quality verify karo (t-SNE visualization)

### 📌 Phase 5: Face Database & Registration (Day 5-6)
- [ ] Face database design karo (SQLite / JSON)
- [ ] New face register karne ka module banao
- [ ] Multiple images per person support karo
- [ ] Embedding average/cluster per person
- [ ] Database CRUD operations (Add, Delete, Update, Search)

### 📌 Phase 6: Classifier & Recognition (Day 6-7)
- [ ] SVM classifier train karo on embeddings
- [ ] KNN classifier as alternative
- [ ] Cosine Similarity based matching
- [ ] Confidence threshold set karo (e.g., > 0.6 = Known)
- [ ] Unknown face handling (below threshold = Unknown)

### 📌 Phase 7: Complete Recognition Pipeline (Day 7-8)
- [ ] Saare modules ko ek pipeline mein connect karo
- [ ] Input → Detection → Preprocessing → Embedding → Classification → Output
- [ ] Real-time webcam recognition with bounding box + name
- [ ] FPS optimization for smooth real-time performance
- [ ] Logging aur error handling add karo

### 📌 Phase 8: Web App / GUI (Day 8-10)
- [ ] Streamlit ya Flask se web interface banao
- [ ] Features:
  - 📷 Live webcam feed with face recognition
  - ➕ Register new person (upload photos / capture from webcam)
  - 📋 View registered persons list
  - 📊 Recognition logs & analytics
  - 🔍 Search person by name
- [ ] Responsive UI design

### 📌 Phase 9: Testing & Evaluation (Day 10-11)
- [ ] Unit tests likho (detection, recognition, pipeline)
- [ ] Accuracy, Precision, Recall, F1-Score calculate karo
- [ ] Different lighting conditions mein test karo
- [ ] Multiple angles se test karo
- [ ] Confusion matrix aur ROC curve generate karo

### 📌 Phase 10: Documentation & Deployment (Day 11-12)
- [ ] Complete documentation likho
- [ ] Screenshots aur demo video add karo
- [ ] Docker containerize karo (optional)
- [ ] GitHub pe push karo
- [ ] Project presentation prepare karo

---

## 🚀 Quick Start (Baad mein update hoga)

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/VISO_AI.git
cd VISO_AI

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Register a new face
python app/register_face.py --name "Gaurav" --source webcam

# 5. Run face recognition
python app/webcam_recognizer.py

# 6. (Optional) Run Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## 📊 Expected Results

| Metric | Target |
|--------|--------|
| **Face Detection Accuracy** | > 98% |
| **Recognition Accuracy** | > 95% |
| **False Positive Rate** | < 2% |
| **Real-time FPS** | > 15 FPS |
| **Supported Faces in DB** | 100+ persons |

---

## 🤝 Contributors

| Name | Role |
|------|------|
| **Gaurav** | Developer & AI/ML Engineer |

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## ⭐ Acknowledgements

- [OpenCV](https://opencv.org/) — Computer Vision Library
- [dlib](http://dlib.net/) — Face Detection & Recognition
- [FaceNet](https://arxiv.org/abs/1503.03832) — Face Embeddings Paper
- [face_recognition](https://github.com/ageitgey/face_recognition) — Python Face Recognition Library
- [MTCNN](https://github.com/ipazc/mtcnn) — Multi-task Cascaded CNN

---

<p align="center">
  <b>🔥 Built with ❤️ by VISO AI Team 🔥</b>
</p>
