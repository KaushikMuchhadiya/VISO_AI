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

## 📌 Project Overview

**VISO AI** is an advanced, AI-powered **Face Recognition System** designed for automated attendance tracking and identity verification. It goes beyond simple face matching by incorporating Liveness Detection (blink detection) to prevent spoofing attacks using printed photos or videos. Coupled with a futuristic **Streamlit Dashboard**, it allows administrators to monitor real-time attendance reports, professional analytics, and secure database logs seamlessly. This is a perfect solution for educational institutes, corporate offices, and physical security systems.

---

## ✨ Key Features

- 🕵️ **Real-Time Face Recognition:** Instantly matches faces via live webcam feed to mark attendance.
- 👀 **Liveness Detection (Anti-Spoofing):** Prevents the system from being fooled by photos or videos. Users must perform a blink to confirm their physical presence.
- 📊 **Futuristic Web Dashboard:** A beautiful, responsive UI built on Streamlit to visualize attendance data and manage logs.
- 🗃️ **Secure Database:** Securely manages face embeddings, user profiles, and attendance records.
- ⚙️ **Modular Architecture:** The codebase is thoroughly organized into specific modules (detection, extraction, classification), making it highly scalable and easy to maintain.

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

## 🚀 Installation & Usage Guide

### 1. Environment Setup
Please ensure that you have Python (3.10+ recommended) installed on your system. Run the following commands in your terminal:

```bash
# 1. Clone the repository
git clone https://github.com/KaushikMuchhadiya/VISO_AI.git
cd VISO_AI

# 2. Create a virtual environment (for isolated dependencies)
python -m venv venv

# 3. Activate the virtual environment
# For Linux/Mac:
source venv/bin/activate
# For Windows:
# venv\Scripts\activate

# 4. Install all dependencies
pip install -r requirements.txt
```

### 2. Run System Diagnostics (Optional but Recommended)
Verify that all libraries and project directories are correctly configured:

```bash
python test_setup.py
```
*If everything outputs a '✅', your system is fully configured and ready!*

### 3. Register Your First Face
You must register your face into the system database before it can recognize you:

```bash
python app/main.py --mode register --name "Your_Name_Here"
```
*(The camera will open. Look directly at the camera until the required number of photos are captured. Ensure you are in a well-lit environment.)*

### 4. Start Real-time Recognition (Attendance Mode)
Once your face is registered, you can start the real-time recognition process:

```bash
python app/main.py --mode webcam
```
**Important Hint:** To pass the liveness check, you must **Blink** once when the camera detects your face. Attendance will not be marked without a valid blink.

### 5. Open Web Dashboard (Analytics)
To view professional charts and access attendance reports, start the web server:

```bash
streamlit run app/web_app.py
```
*(This command will open a new tab in your default browser where you can view the dashboard.)*

---

## 📁 Directory Structure

VISO AI is a highly organized project. Here is a breakdown of the file structure:

| Path | Description |
| :--- | :--- |
| **`app/main.py`** | **Master Entry Point.** Controls all features (webcam, register, test). Acts as the primary CLI tool. |
| **`app/web_app.py`** | **Streamlit Dashboard.** Beautiful UI for attendance analytics, graphs, and database management. |
| **`app/webcam_recognizer.py`**| Handles the real-time camera feed and executes the backend recognition logic. |
| **`app/register_face.py`** | Script responsible for adding new users to the database and generating their embeddings. |
| **`app/report.py`** | Parses attendance CSVs and logs to generate comprehensive management reports. |
| **`src/recognition_pipeline.py`** | **Brain of VISO.** Orchestrates detection, alignment, and classification in sequence. |
| **`src/liveness.py`** | Security module. Detects eye-blinks and facial landmarks to prevent photo/video spoofing. |
| **`src/database.py`** | Securely manages face embeddings and person names using Numpy arrays and SQLite. |
| **`src/classifier.py`** | Machine Learning algorithms (SVM, KNN, Cosine similarity) used to identify face embeddings. |
| **`src/face_detection.py`** | Locates faces within an image using advanced techniques like MTCNN and Haar Cascade. |
| **`src/feature_extraction.py`** | Converts a face into a 128-dimensional mathematical vector (embedding) using Deep Learning. |
| **`src/attendance.py`** | Formats and saves the time and date of recognized individuals into CSV files. |
| **`config/config.yaml`** | Configuration file for system settings (Thresholds, file paths, model parameters). |
| **`test_setup.py`** | **Testing Tool.** Checks if all dependencies and folders are set up correctly. |
| **`data/`** | Data repository: Stores embeddings, user photos, and attendance logs. |
| **`models/`** | Stores pre-trained weights (e.g., shape_predictor_68_face_landmarks.dat). |

---

## 🛠️ Technology Stack

This project is built using industry-standard tools and libraries:

- **Computer Vision:** `OpenCV`, `dlib` (For face processing and facial landmark mapping).
- **Deep Learning:** `FaceNet` architecture (For high-accuracy embedding vectors).
- **Web Dashboard:** `Streamlit` (For fast and beautiful UI rendering).
- **Machine Learning:** `Scikit-learn` (For training SVM and KNN classifiers).
- **Data Handling:** `Pandas`, `NumPy`, `SQLite/CSV`.

---

## 🔒 Security Features (Anti-Spoofing System)

Many older systems could be easily tricked using a face mask or by holding up a photo on a mobile screen. VISO AI prevents this via:
1. **Dynamic Blink Detection**: The system will not classify you as "Live" until it detects a complete eye blink (Using the EAR - Eye Aspect Ratio algorithm).
2. **Confidence Thresholding**: If the confidence score of a face match falls below the configured threshold, the system safely logs the person as 'Unknown'.

---

## 🙋‍♂️ Frequently Asked Questions (FAQ)

**Q1: The system is having trouble recognizing my face. What should I do?**
*Ans: Ensure your room is well-lit. Avoid wearing glasses or a mask while registering your face.*

**Q2: Liveness detection keeps failing.**
*Ans: Look clearly into the camera and blink at a normal speed. If the issue persists, you may need to slightly adjust the `EAR_THRESHOLD` in `config.yaml`.*

**Q3: Can I use this for my college project?**
*Ans: Yes, absolutely! The codebase is clean and extendable, allowing you to build your own features on top of it easily.*

---

## 🤝 Contributing

We welcome contributions to make this project even better! If you have suggestions or want to fix a bug:
1. Fork this repository.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

---

## 📜 License
This project is licensed under the **MIT License**. You are free to modify and use it as per your requirements.

---

## 💡 Credits
Developed with ❤️ by **KaushikMuchhadiya**.
Designed for next-generation educational and professional environments.

---
<p align="center"><b>🔥 VISO AI - The Future of Intelligent Face Recognition 🔥</b></p>
