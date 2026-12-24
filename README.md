# Resume Matcher AI

Deterministic, CPU-only candidate-to-job matching pipeline with skill normalization, hybrid ranking, and fairness guardrails.

## 3-Step Quickstart

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Generate the deterministic synthetic dataset (`seed=42`):**
   ```bash
   PYTHONPATH=src python -m matcher.data_gen --seed 42
   ```

3. **Run the test suite to verify byte-identical reproducibility:**
   ```bash
   PYTHONPATH=src pytest -v
   ```


