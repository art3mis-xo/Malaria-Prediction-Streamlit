# 🦠 Malaria Cell Image Classification

This project is a deep learning application for **classifying malaria-infected vs. uninfected cells** using a custom Convolutional Neural Network (CNN).  
It provides:
- A **training script** (`model_training.py`) to train and save the model.
- A **Streamlit web app** (`app.py`) for uploading cell images and getting predictions.
- A **dataset** (from Kaggle) of malaria cell images.

---

## 📂 Project Structure

project/
│
├── app.py # Streamlit frontend for predictions
├── model_training.py # Model definition + training script
├── requirements.txt # Python dependencies
├── cell_images/ # Extracted dataset (from Kaggle)
└── malaria_custom_cnn_model_3.pth # Trained model weights (generated after training)


---

## 📊 Dataset

- **Source:** [Cell Images for Detecting Malaria (Kaggle)](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria)  
- The dataset contains two classes:
  - `Parasitized/`
  - `Uninfected/`

Download the dataset and extract it inside the project folder

---

## ⚙️ Setup

### 1. Clone the repository
### 2. Create a virtual environment (recommended)
### 3. Install dependencies
### 4. Create a virtual environment (recommended)


## 💪🏻 Run
python model_training.py
streamlit run app.py
