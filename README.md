# MNIST Digit Predictor API

A handwritten digit recognition API built from scratch as part of a personal journey to deeply understand AI and machine learning from the ground up — not just as a user, but as a software engineer who can build, deploy, and iterate on intelligent systems.

---

## What It Is

This project is a **FastAPI backend** that accepts an image of a handwritten digit (0–9) and returns a prediction. The neural network behind it was built entirely from scratch using only NumPy and SciPy — no PyTorch, no TensorFlow, no shortcuts.

The model is trained on the [MNIST dataset](http://yann.lecun.com/exdb/mnist/), 60,000 labelled images of handwritten digits, and achieves ~97% accuracy on the 10,000-image test set.

### Architecture

The project follows **clean architecture** principles, keeping the domain logic, infrastructure, and API layers strictly separated:

```
app/
├── domain/              # Pure data classes, no framework dependencies
├── use_cases/           # Business logic: orchestrates preprocessing + prediction
├── infrastructure/      # NeuralNet, ModelLoader, ImageProcessor
└── api/                 # FastAPI routes
```

This means backend code and model weights evolve independently. Retraining the model never requires touching the server code, and extending the API never requires retraining.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/predict` | Upload a PNG/JPEG image, get a digit prediction |
| `GET` | `/api/v1/health` | Health check |

### Example response

```json
{
  "predicted_digit": 3,
  "confidence": 0.9812,
  "all_scores": [0.001, 0.002, 0.011, 0.981, 0.0, 0.001, 0.0, 0.002, 0.001, 0.001]
}
```

---

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Save trained weights from the notebook first (see training/netwok.ipynb)
# then start the server
uvicorn app.main:app --reload
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

## Retraining & Redeploying

The pipeline is designed so that improving the model is a single Git push:

1. Open `training/netwok.ipynb`
2. Tweak architecture, epochs, learning rate, or data preprocessing
3. Train, verify accuracy improves
4. Run the "Save weights" cell → writes `weights/trained_weights.npz`
5. `git add weights/trained_weights.npz && git commit -m "retrain: XX% accuracy"`
6. `git push` → GitHub Actions runs a boot test → Render redeploys automatically

The server code stays untouched.

---

## Roadmap

This project is **Phase 1** of a broader learning series. Each phase builds on the last.

### ✅ Phase 1 — Build a Neural Network from Scratch
> *Current phase*

- Build a fully connected neural network using only NumPy
- Train on MNIST (60k images, 5 epochs, ~97% accuracy)
- Wrap in a clean FastAPI backend with clean architecture
- Deploy to Render with GitHub Actions CI/CD pipeline
- Retrain → push → redeploy workflow

---

### 🔲 Phase 2 — Use a Pre-trained Model
> *Replace the from-scratch network with a production-grade model*

- Swap the custom NeuralNet for a pre-trained model (e.g. ResNet, EfficientNet via PyTorch or ONNX)
- Compare accuracy and inference speed against the from-scratch version
- Keep the same API contract — the routes layer stays identical
- Explore model quantization and optimization for fast inference

---

### 🔲 Phase 3 — Full Stack: Frontend + Backend
> *Make it usable by real people*

- Build a web frontend (React or plain HTML canvas) where users draw a digit
- Connect to the FastAPI backend in real time
- Add authentication (JWT-based login, protected endpoints)
- Add a submission history: store image + prediction + user feedback in a database
- Use feedback data to build a labelled dataset for future retraining

---

### 🔲 Phase 4 — Active Learning Pipeline
> *Close the loop between users and model improvement*

- Surface low-confidence predictions to users for correction
- Feed confirmed labels back into the training dataset
- Automate retraining when enough new samples are collected
- Track model versions and accuracy over time

---

### 🔲 Phase 5 — Build a RAG System
> *Extend into language and retrieval-augmented generation*

- Build a document Q&A system using Retrieval-Augmented Generation (RAG)
- Implement a vector store (e.g. FAISS or ChromaDB) for semantic search
- Integrate an LLM (open source or API-based) for answer generation
- Apply the same clean architecture and deployment pipeline
- Explore combining vision (digit recognition) with language (describing results)

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Neural network | NumPy, SciPy (from scratch) |
| Image processing | Pillow |
| API framework | FastAPI + Uvicorn |
| Deployment | Render |
| CI/CD | GitHub Actions |
| Training environment | Jupyter Notebook |

---

## Motivation

Most ML tutorials hand you a pre-built model and call it a day. This project starts from first principles — implementing forward passes, backpropagation, and gradient descent by hand — so that every abstraction in higher-level frameworks is something understood, not assumed.

The goal is to become an engineer who can reason about AI systems at every level of the stack, from matrix multiplication to production deployment.
