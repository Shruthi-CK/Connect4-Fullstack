# Connect 4 AI: Full-Stack Deep Learning Project

[cite_start]This project implements a full-stack Connect 4 "bot" that utilizes both Convolutional Neural Networks (CNN) and Transformer architectures to play against human users[cite: 6, 30].

## 🚀 Project Overview
- [cite_start]**Data Generation**: Created a dataset of board positions using Monte Carlo Tree Search (MCTS)[cite: 13, 27].
- [cite_start]**Model Training**: Trained a CNN and a Transformer in PyTorch to predict the "best" move as a classification problem[cite: 29, 31].
- [cite_start]**Deployment**: Hosted a Python back-end on AWS Lightsail using Docker to provide an Anvil Uplink[cite: 56, 86, 108].
- [cite_start]**Front-End**: Developed an interactive Material Design 3 web interface via Anvil[cite: 52, 61].

## 🛠️ Architecture
- [cite_start]**CNN**: 3 convolutional layers followed by dense layers for move classification[cite: 34].
- [cite_start]**Transformer**: Uses patch embeddings and a multi-head self-attention mechanism to analyze board state[cite: 35].

## 📦 Local Setup & Deployment
To run the backend via Docker:
```bash
docker-compose up -d
