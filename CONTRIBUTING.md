# Contributing

Thanks for contributing to the Image Classification Pipeline! Here's how to get started.

## Setup

```bash
# Clone the repo
git clone https://github.com/omkar333333/image-classification-pipeline.git
cd image-classification-pipeline

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Project structure

```
src/            # Training, preprocessing, evaluation, and prediction scripts
api/            # FastAPI serving layer
tests/          # Unit and integration tests
models/         # Trained model artifacts (gitignored)
data/           # Raw and processed datasets (gitignored)
notebooks/      # Jupyter notebooks for exploration
deployment/     # Deployment manifests (Docker, Render, SageMaker)
configs/        # YAML/JSON config files
reports/        # Evaluation reports and plots
```

## Running the pipeline

```bash
# 1. Preprocess images (default: uses CIFAR-10 if no data dir given)
python src/preprocess.py

# 2. Train a CNN (logs to MLflow, saves model to models/)
python src/train.py --epochs 10 --batch-size 32

# 3. Evaluate the model
python src/evaluate.py

# 4. Predict on a single image
python src/predict.py --image path/to/image.jpg

# 5. Serve via FastAPI
uvicorn api.main:app --reload
```

## Running tests and lint

```bash
pytest
ruff check src/ api/ tests/
ruff format --check src/ api/ tests/
```

## Pull requests

1. Fork the repo and create a feature branch from `main`.
2. Add tests for any new functionality.
3. Ensure `pytest` and `ruff check` pass.
4. Open a pull request describing your changes.

By contributing, you agree to license your contributions under the [MIT License](LICENSE).
