# Connect 4 AI: Full-Stack Deep Learning Project

This project implements a full-stack Connect 4 "bot" that utilizes both Convolutional Neural Networks (CNN) and Transformer architectures to play against human users.

## 🚀 Project Overview
- **Data Generation**: Created a dataset of board positions using Monte Carlo Tree Search (MCTS)
- **Model Training**: Trained a CNN and a Transformer in PyTorch to predict the "best" move as a classification problem
- **Deployment**: Hosted a Python back-end on AWS Lightsail using Docker to provide an Anvil Uplink
- **Front-End**: Developed an interactive Material Design 3 web interface via Anvil

## 🛠️ Architecture
- **CNN**: 3 convolutional layers followed by dense layers for move classification.
- **Transformer**: Uses patch embeddings and a multi-head self-attention mechanism to analyze board state

## 📦 Local Setup & Deployment
To run the backend via Docker:
```bash
docker-compose up -d
