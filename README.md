# 📱 PhoneWell – Phone Addiction Predictor

PhoneWell is an AI-powered web application that predicts phone addiction levels using an Artificial Neural Network (ANN).

## 🚀 Live Demo

[Open PhoneWell](https://phonewell-raviguna901.streamlit.app)

## Project Overview

The application analyzes phone usage patterns, lifestyle habits, and personal information to estimate a phone addiction score on a scale of 1–10.

## Features

- Predicts phone addiction scores using an ANN.
- Interactive Streamlit interface.
- Data preprocessing using StandardScaler.
- TensorFlow/Keras model integration.
- Real-time predictions based on user inputs.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TensorFlow / Keras
- Streamlit

## Project Structure

```text
Phone_Addiction/
├── app.py
├── phone_addiction_model.keras
├── scaler.pkl
├── requirements.txt
└── README.md
```

## Run Locally

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the application:

```bash
streamlit run app.py
```

## Model Information

- Model: Artificial Neural Network
- Hidden layers: 64, 32, 16 neurons
- Activation: ReLU
- Output activation: Linear
- Optimizer: Adam
- Loss function: Mean Squared Error

## Disclaimer

This is an academic machine learning project. Predictions are estimates based on the dataset and are not a clinical diagnosis of phone addiction.
