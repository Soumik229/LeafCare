# 🌿 LeafCare

### Smart Plant Disease Detection, Severity Estimation and Progression Monitoring

LeafCare is a smart agriculture application that uses Digital Image Processing and Machine Learning to identify tomato leaf diseases, estimate affected areas and monitor disease progression over time.

## Features

- Leaf image upload and camera capture
- Image quality assessment
- Automatic leaf segmentation
- Plant disease classification
- Affected region highlighting
- Disease severity estimation
- Disease progression monitoring
- Plant care recommendations
- Analysis history and CSV export

## Supported Disease Classes

- Healthy
- Early Blight
- Late Blight
- Septoria Leaf Spot

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Digital image processing |
| Scikit-learn | Random Forest classification |
| Scikit-image | GLCM texture extraction |
| NumPy | Numerical operations |
| Pandas | Data analysis |
| SQLite | Database management |
| Streamlit | Web application |
| Joblib | Model storage |

## System Architecture

Image Acquisition → Preprocessing → Leaf Segmentation → Feature Extraction → Random Forest Classification → Severity Estimation → Progression Monitoring.

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Dataset

PlantVillage Dataset:

https://github.com/spMohanty/PlantVillage-Dataset

## Developer

**Soumik Kuila**

Bachelor of Computer Application (Honours)

BWU/BCA/23/222

23010346210

7th Semester | Brainware University

## Disclaimer

This application is developed for academic and educational purposes. Disease predictions and severity estimates should be verified by agricultural experts before making treatment decisions.