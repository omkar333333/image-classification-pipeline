# End-to-End Image Classification Pipeline

A complete image classification pipeline: preprocessing → CNN training → evaluation → FastAPI serving → deployment.

## Technology Stack

- **Python** — core language
- **TensorFlow / Keras** — CNN model building and training
- **PySpark** — distributed preprocessing (optional)
- **MLflow** — experiment tracking and model logging
- **FastAPI** — model serving API
- **Docker** — containerized deployment
- **AWS SageMaker** — cloud training/deployment target
- **scikit-learn** — evaluation metrics

## Project Structure

```
image-classification-pipeline/
├── .github/workflows/ci.yml     # GitHub Actions CI (test + lint)
├── Dockerfile                    # Container for the FastAPI API
├── LICENSE                       # MIT License
├── README.md
├── requirements.txt              # Pinned dependencies
├── CONTRIBUTING.md               # Contribution guide
├── pytest.ini                    # pytest configuration
├── api/
│   └── main.py                   # FastAPI app: /health, /predict
├── src/
│   ├── __init__.py
│   ├── preprocess.py             # Image resize/normalize/split -> data/processed/
│   ├── train.py                  # CNN trainer with MLflow -> models/
│   ├── evaluate.py               # Metrics + reports -> reports/
│   └── predict.py                # CLI single-image prediction
├── tests/
│   └── test_basic.py             # Unit tests (no tensorflow required)
├── configs/                      # YAML/JSON configs (placeholder)
├── data/                         # Raw/processed datasets (gitignored)
│   ├── raw/
│   └── processed/
├── models/                       # Trained model artifacts (gitignored)
├── notebooks/                    # Jupyter exploration (placeholder)
├── reports/                      # Evaluation reports (placeholder)
└── deployment/                   # Deployment manifests (placeholder)
```

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/omkar333333/image-classification-pipeline.git
cd image-classification-pipeline
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Preprocess images (uses CIFAR-10 if no local data)
python src/preprocess.py   # or point at your own folder: --data-dir data/raw

# 3. Train the CNN (logs to MLflow, saves to models/)
python src/train.py --epochs 10 --batch-size 32

# 4. Evaluate
python src/evaluate.py

# 5. Predict on a single image
python src/predict.py --image path/to/image.jpg

# 6. Serve via FastAPI
uvicorn api.main:app --reload
# then:  POST http://localhost:8000/predict  with an image file
```

### Train on your own images

Organize your data as class subfolders:

```
data/raw/
    cats/
        img1.jpg
        img2.jpg
    dogs/
        img1.jpg
        img2.jpg
```

Then:

```bash
python src/preprocess.py --data-dir data/raw
python src/train.py --data-dir data/raw --epochs 15
python src/predict.py --image data/raw/cats/img1.jpg
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service + model health |
| `/predict` | POST | Upload an image (`file` field), returns predicted class + confidence + top-3 |

Example with `curl`:

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/image.jpg"
```

Response:

```json
{
  "predicted_class": "cat",
  "confidence": 0.9876,
  "top3": [
    {"class": "cat", "confidence": 0.9876},
    {"class": "dog", "confidence": 0.0091},
    {"class": "bird", "confidence": 0.0012}
  ]
}
```

## Testing & Linting

```bash
pytest
ruff check src/ api/ tests/
ruff format --check src/ api/ tests/
```

Tests run without tensorflow installed so they work in any CI environment.

## Deployment

### Docker

```bash
docker build -t image-classification-api .
docker run -p 8000:8000 image-classification-api
```

### AWS SageMaker

See `deployment/` for SageMaker-compatible training and inference scripts.

## License

MIT License — see [LICENSE](LICENSE).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
