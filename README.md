# Customer Churn Prediction (Dockerized)

An end-to-end machine learning pipeline to predict customer churn. It trains a Random Forest model and serves predictions via an API, fully containerized with Docker for easy deployment.

## 📂 Project Structure
- `train.py`: Cleans the raw data (`data.csv`), handles categorical variables, and trains the model.
- `predict.py`: Loads the saved model and serves predictions via a web interface.
- `Dockerfile`: Configuration to containerize the application, ensuring it runs on any cloud server (AWS/GCP).
- `data.csv`: The dataset used for training and testing.

## 🛠️ Tech Stack
- **Language:** Python 3.9
- **ML Libraries:** Pandas, Scikit-Learn (Random Forest)
- **Deployment:** Docker, AWS (Lambda-ready)

## 🚀 How to Run
1. Build the Docker image:
   ```bash
    docker build -t churn-prediction

2. Run the container:
   ```bash
       docker run -p 9696:9696 churn-prediction
