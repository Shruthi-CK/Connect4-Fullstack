## Connect 4 AI: Full-Stack Deep Learning Project

This repository contains a full-stack implementation of a Connect 4 bot powered by neural networks. The project involves a dataset generated via Monte Carlo Tree Search (MCTS), two trained PyTorch models, and a professional web interface.

---

## 📂 Project Structure

```text
├── backend/                   # Cloud-hosted logic and ML models
│   ├── models/                # Directory for .pt model weights (Git-ignored)
│   ├── server.py              # Anvil Uplink server and inference logic
│   ├── Dockerfile             # Container configuration for AWS
│   ├── docker-compose.yml     # Orchestration for the backend service
│   └── requirements.txt       # Python dependencies (torch, numpy, etc.)
├── frontend/                  # Web interface assets
│   └── theme.css              # Material Design 3 custom styling
└── README.md                  # Project documentation

```

---

## ⚙️ Backend Explanation (AWS & Docker)

The backend is designed to run on an **AWS Lightsail** instance to provide consistent uptime and access to high-performance libraries.

* 
**Logic (`server.py`)**: This script manages the Anvil Uplink connection. It contains the architecture definitions for the `Connect4CNN` and `Connect4Transformer` classes and handles board encoding to convert 6x7 grids into tensors.


* 
**Containerization (`Dockerfile`, `docker-compose.yml`)**: These files allow the backend to run in an isolated environment on any machine, ensuring that complex dependencies like `torch` are managed correctly.


* **Dependencies (`requirements.txt`)**: Lists all necessary packages, including `torch`, `numpy`, and `anvil-uplink`.
* **Proof of Deployment (`Backend.jpg`)**: A required screenshot demonstrating the Docker container successfully connected to the Anvil Uplink on the AWS server.

## 🎨 Frontend Explanation (Anvil & UI)

The frontend is an interactive "blog-style" web application built using **Anvil**.

* **Styling (`theme.css`)**: Implements a custom **Material Design 3** aesthetic. It features a teal vignette background, "glassmorphism" cards with backdrop filters, and responsive layouts for mobile and desktop.
* 
**Security**: The app requires a secure login for authorized users before accessing the game or training data.


* 
**Interactivity**: Users can choose to play against either the CNN or the Transformer bot and view a detailed analysis of the training process.



---

## 🚀 Deployment Instructions

1. **Backend**: Navigate to the `backend/` directory and run:
```bash
sudo docker compose up -d

```


2. **Models**: Ensure your `connect4_cnn.pt` and `connect4_transformer.pt` files are placed in `backend/models/`. (Note: These are excluded from the repository to save space; ensure they are uploaded to your AWS instance via SFTP) .


3. **Frontend**: Link your Anvil app to the Uplink key found in `server.py`.
