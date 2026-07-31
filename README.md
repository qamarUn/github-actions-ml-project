# Simple ML Project with GitHub Actions

This beginner-friendly project trains a logistic regression classifier on the
Iris dataset. GitHub Actions automatically checks the code, runs the tests,
trains the model, and uploads the trained model and evaluation metrics.

## What you will learn

- Organize a small Python ML project
- Train and save a scikit-learn model
- Test ML code with pytest
- Run continuous integration (CI) with GitHub Actions
- Download model artifacts produced in the cloud

## Project structure

```text
github-actions-ml-project/
├── .github/workflows/ml-ci.yml  # GitHub Actions workflow
├── src/ml_project/              # Python package
│   ├── data.py                  # Load and split the Iris dataset
│   ├── model.py                 # Build, evaluate, and save model
│   ├── train.py                 # Training entry point
│   └── predict.py               # Prediction entry point
├── tests/                       # Automated tests
├── artifacts/                   # Generated model and metrics (not committed)
├── requirements.txt
└── pyproject.toml
```

## 1. Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and this project:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Run the checks and train the model:

```bash
ruff check .
pytest -v
python -m ml_project.train
```

Try a prediction (four Iris flower measurements in centimetres):

```bash
python -m ml_project.predict 5.1 3.5 1.4 0.2
```

## 2. Create a GitHub repository

1. Sign in to GitHub and select **New repository**.
2. Name it `github-actions-ml-project`.
3. Do not add a README, `.gitignore`, or license because they are included here.
4. Select **Create repository**.
5. In this project folder, run the commands shown by GitHub, or use:

```bash
git init
git add .
git commit -m "Add ML project with GitHub Actions"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/github-actions-ml-project.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## 3. Watch GitHub Actions

1. Open the repository on GitHub.
2. Select the **Actions** tab.
3. Open the **ML continuous integration** workflow run.
4. Open the `test-and-train` job to see each step.

The workflow starts automatically for pushes and pull requests targeting
`main`. You can also start it manually with **Run workflow**.

## 4. Download the trained model

After a successful workflow run:

1. Open the completed workflow run.
2. Scroll to **Artifacts**.
3. Download `trained-model`.

It contains:

- `iris_model.joblib`: the trained pipeline
- `metrics.json`: accuracy and test-set information

## Workflow explained

The file `.github/workflows/ml-ci.yml` defines the automation:

- `on`: decides when the workflow runs.
- `jobs`: groups the work performed by a GitHub-hosted machine.
- `steps`: checks out the repository, installs Python and dependencies, checks
  formatting, runs tests, trains the model, and uploads artifacts.

If any code-quality check, test, or training command fails, the workflow is
marked as failed. This protects the project from broken changes.

