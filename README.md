# 🧠 VISO AI — Professional Face Recognition & Attendance System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
  <img src="https://img.shields.io/badge/Streamlit-1.28+-red?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-orange?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Machine Learning" />
  <img src="https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge" alt="Status" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License" />
</p>

---

## 📌 Project Overview (Hinglish & English)

### Hinglish:
**VISO AI** ek next-generation, AI-powered **Face Recognition System** hai jo attendance track karne aur face match karne ke liye banaya gaya hai. Ye system sirf face match hi nahi karta, balki liveness detect (blink detection) bhi karta hai taaki koi photo ya video dikhakar attendance na laga sake. Isme ek futuristic **Streamlit Dashboard** bhi integrated hai jisse aap real-time attendance reports, analytics, aur log entries asani se dekh sakte hain. Ye education institutes, offices, aur security systems ke liye ek perfect solution hai.

### English:
**VISO AI** is an advanced, AI-powered **Face Recognition System** designed for automated attendance tracking and identity verification. It goes beyond simple face matching by incorporating Liveness Detection (blink detection) to prevent spoofing attacks using printed photos or videos. Coupled with a futuristic **Streamlit Dashboard**, it allows administrators to monitor real-time attendance reports, professional analytics, and secure database logs seamlessly.

---

## ✨ Key Features / Khaas Baatein

- 🕵️ **Real-Time Face Recognition:** Webcam se live face match karke turant attendance lagata hai.
- 👀 **Liveness Detection (Anti-Spoofing):** Photo ya video dikhakar dhokha nahi diya ja sakta. User ko attendance confirm karne ke liye blink (palak jhapakna) padta hai.
- 📊 **Futuristic Web Dashboard:** Streamlit par based ek sundar UI jisme aap data visualize kar sakte hain.
- 🗃️ **Secure Database:** Face embeddings aur user data ko securely handle karta hai.
- ⚙️ **Modular Architecture:** Pura code alag-alag modules (detection, extraction, classification) mein divide kiya gaya hai jisse isko aage badhana (scale karna) aasan ho.

---

## 🏗️ System Architecture

```mermaid
graph TD;
    A[Webcam Feed] --> B[Face Detection MTCNN/Haar];
    B --> C{Face Found?};
    C -- Yes --> D[Liveness Detection Eye Blink];
    D -- Live --> E[Feature Extraction FaceNet];
    D -- Spoof --> Z[Reject - Spoofing Alert!];
    E --> F[Classifier SVM/KNN/Cosine];
    F --> G{Match Found?};
    G -- Yes --> H[Mark Attendance in CSV/DB];
    G -- No --> I[Mark as Unknown];
    H --> J[Streamlit Dashboard];
    I --> J;
```

---

## 🚀 Kaise Run Karein? (Installation & Usage)

### 1. Environment Taiyaar Karein (Setup)
Sabse pehle Python (3.10+ recommended) aapke system mein hona chahiye. Iske baad neeche diye gaye commands ko apne terminal mein run karein:

```bash
# 1. Repository clone karein
git clone https://github.com/KaushikMuchhadiya/VISO_AI.git
cd VISO_AI

# 2. Virtual environment banayein (Isolation ke liye)
python -m venv venv

# 3. Virtual environment ko activate karein
# Linux/Mac ke liye:
source venv/bin/activate
# Windows ke liye:
# venv\Scripts\activate

# 4. Saari dependencies install karein
pip install -r requirements.txt
```

### 2. Setup Test Karein (Optional par Recommended)
Check karein ki saare libraries aur folders sahi se setup hain ya nahi:

```bash
python test_setup.py
```
*Agar sab kuch '✅' dikhaye, matlab system properly configure ho chuka hai!*

### 3. Aapka Pehla Face Register Karein
System ko batana hoga ki aap kaun hain. Apna face system ke database mein save karne ke liye:

```bash
python app/main.py --mode register --name "Apna_Naam_Yahan_Likhein"
```
*(Camera khulega, apna face camera ki taraf rakhein jab tak required photos capture na ho jayein. Koshish karein ki lighting achi ho.)*

### 4. Real-time Recognition Chalaein (Attendance Start)
Ek baar face register hone ke baad, recognition process chalu karne ke liye:

```bash
python app/main.py --mode webcam
```
**Important Hint:** Liveness confirm karne ke liye jab camera detect kare, toh ek baar 'Blink' (palak jhapakna) zaroor karein! Uske bina attendance mark nahi hogi.

### 5. Web Dashboard Open Karein (Analytics)
Professional charts aur attendance reports check karne ke liye web server start karein:

```bash
streamlit run app/web_app.py
```
*(Ye command aapke default browser mein ek naya tab open karegi jahan aap dashboard dekh payenge.)*

---

## 📁 Files aur Folders ki Puri Detail (Directory Structure)

VISO AI ek highly organized project hai. Yahan har file ka kaam samjhaya gaya hai:

| Path | Description |
| :--- | :--- |
| **`app/main.py`** | **Master Entry Point.** Saare features (webcam, register, test) yahan se control hote hain. Ye CLI tool ki tarah kaam karta hai. |
| **`app/web_app.py`** | **Streamlit Dashboard.** Isme attendance analytics, graphs, aur database management ka sundar UI hai. |
| **`app/webcam_recognizer.py`**| Real-time camera feed handle karta hai aur backend Recognition logic ko run karta hai. |
| **`app/register_face.py`** | Naye logon ko database mein add karne aur unki embeddings generate karne ka script. |
| **`app/report.py`** | Attendance CSVs aur logs parse karke management ke liye reports generate karta hai. |
| **`src/recognition_pipeline.py`** | **Brain of VISO.** Ye detection, alignment, aur classification ko sequence mein chalata hai. |
| **`src/liveness.py`** | Security module. Eye-blink aur facial landmarks detect karta hai taaki photo/video spoofing na ho sake. |
| **`src/database.py`** | Face embeddings aur person names ko secure tarike se Numpy arrays aur SQLite mein manage karta hai. |
| **`src/classifier.py`** | Machine Learning algorithms (SVM, KNN, Cosine similarity) jo face embeddings ko pechante hain. |
| **`src/face_detection.py`** | MTCNN aur Haar Cascade jaisi advanced techniques se image mein face dhoondta hai. |
| **`src/feature_extraction.py`** | Face ko ek 128-dimensional mathematical vector (embedding) mein badalta hai (using Deep Learning). |
| **`src/attendance.py`** | Recognized logon ka time aur date properly format karke CSV files mein save karta hai. |
| **`config/config.yaml`** | System ki settings (Thresholds, file paths, model parameters) yahan se easily change hoti hain. |
| **`test_setup.py`** | **Testing Tool.** Check karta hai ki dependencies aur folders ka setup sahi se hua hai. |
| **`data/`** | Data repository: Yahan Embeddings, user photos, aur attendance logs store hote hain. |
| **`models/`** | Pre-trained weights (e.g. shape_predictor_68_face_landmarks.dat) yahan rakhe hote hain. |

---

## 🛠️ Tech Stack Used

Ye project industry-standard tools ka use karke banaya gaya hai:

- **Computer Vision:** `OpenCV`, `dlib` (Face processing aur landmarks mapping ke liye).
- **Deep Learning:** `FaceNet` architecture (High accuracy embedding vectors ke liye).
- **Web Dashboard:** `Streamlit` (Fast aur beautiful UI rendering ke liye).
- **Machine Learning:** `Scikit-learn` (SVM aur KNN classifiers training ke liye).
- **Data Handling:** `Pandas`, `NumPy`, `SQLite/CSV`.

---

## 🔒 Security Features (Anti-Spoofing System)

Kayi purane systems ko face mask ya mobile par photo dikhakar bewakoof banaya ja sakta tha. VISO AI mein ye possible nahi hai:
1. **Dynamic Blink Detection**: System tab tak aapko "Live" nahi manega jab tak wo aapki aankhein jhapakte hue nahi dekh leta (Using EAR - Eye Aspect Ratio algorithm).
2. **Confidence Thresholding**: Agar face match ka confidence score set kiye gaye threshold se kam hai, toh system person ko 'Unknown' mark karke log kar lega.

---

## 🙋‍♂️ Frequently Asked Questions (FAQ)

**Q1: System face theek se pehchan nahi raha hai, kya karun?**
*Ans: Make sure aapke kamre mein lighting achi ho. Face register karte waqt glasses ya mask na pehne.*

**Q2: Liveness detection fail ho raha hai.**
*Ans: Camera mein clearly dekhein aur normal speed se blink karein. Agar phir bhi issue ho, toh `config.yaml` mein `EAR_THRESHOLD` ko thoda adjust karein.*

**Q3: Kya main isko apne college project ke liye use kar sakta hoon?**
*Ans: Haan bilkul! Iska codebase bahut clean aur extendable hai, toh aap isme apne features bhi add kar sakte hain.*

---

## 🤝 Contributing

Hum is project ko aur behtar banana chahte hain! Agar aapke paas koi suggestion hai ya aap koi bug fix karna chahte hain:
1. Is repository ko Fork karein.
2. Apni feature branch banayein (`git checkout -b feature/AmazingFeature`).
3. Changes commit karein (`git commit -m 'Add some AmazingFeature'`).
4. Branch ko push karein (`git push origin feature/AmazingFeature`).
5. Ek Pull Request (PR) open karein.

---

## 📜 License
Ye project **MIT License** ke under ata hai. Iska matlab aap isko freely modify aur use kar sakte hain.

---

## 💡 Credits
Developed with ❤️ by **KaushikMuchhadiya**.
Ye system next-generation education aur professional environments ke liye design kiya gaya hai.

---
<p align="center"><b>🔥 VISO AI - The Future of Intelligent Face Recognition 🔥</b></p>
