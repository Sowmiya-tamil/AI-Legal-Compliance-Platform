"""
main.py
========
Application entry point for the Automated Legal Compliance Platform.

Usage:
  Start FastAPI backend:
      python main.py api

  Start Streamlit frontend:
      python main.py ui

  Generate dataset only:
      python main.py dataset

  Train ML models only:
      python main.py train

  Run full system check:
      python main.py check

  Show help:
      python main.py --help

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

# ── Encoding fix for Windows terminals ───────────────────────────────────────
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Path Setup ────────────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


def _print_banner() -> None:
    """Print the application startup banner."""
    banner = """
================================================================
  Automated Legal Compliance for Data Privacy Regulations
                   GDPR & CCPA Platform
                  Day 1 -- ML Foundation
================================================================
"""
    print(banner)


def start_api(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """
    Start the FastAPI backend server using Uvicorn.

    Args:
        host:   Bind address.
        port:   Port number.
        reload: Enable auto-reload on code changes (development only).
    """
    import uvicorn
    _print_banner()
    print(f"  FastAPI Backend  ->  http://{host}:{port}")
    print(f"  API Docs         ->  http://{host}:{port}/api/docs")
    print(f"  Reload Mode      ->  {'ON' if reload else 'OFF'}")
    print("-" * 64)

    uvicorn.run(
        "backend.core.app:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info",
        access_log=True,
    )


def start_ui(port: int = 8501) -> None:
    """
    Start the Streamlit frontend using subprocess.

    Args:
        port: Streamlit server port.
    """
    import subprocess
    _print_banner()
    print(f"  Streamlit UI  ->  http://localhost:{port}")
    print(f"  Default Login ->  admin / Admin@1234")
    print("-" * 64)

    frontend_path = os.path.join(_PROJECT_ROOT, "frontend", "app.py")
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run",
            frontend_path,
            f"--server.port={port}",
            "--server.headless=true",
            "--theme.base=dark",
            "--theme.primaryColor=#6C63FF",
            "--theme.backgroundColor=#0E1117",
            "--theme.secondaryBackgroundColor=#1E2330",
            "--theme.textColor=#FFFFFF",
        ],
        check=True,
    )


def generate_dataset() -> None:
    """Generate the synthetic PII dataset."""
    _print_banner()
    print("  Generating PII Dataset...")
    print("-" * 64)

    from backend.config.settings import settings
    from datasets.sample_data import load_or_generate_dataset, get_dataset_statistics

    df = load_or_generate_dataset(settings.DATASET_PATH, force_regenerate=True)
    stats = get_dataset_statistics(df)

    print(f"\n  [OK] Dataset generated successfully!")
    print(f"  Total samples : {stats['total_samples']:,}")
    print(f"  Classes       : {stats['num_classes']}")
    print(f"  Saved to      : {settings.DATASET_PATH}")
    print("\n  Class Distribution:")
    for label, count in sorted(stats["class_distribution"].items()):
        pct = stats["class_percentages"][label]
        bar = "#" * int(pct / 2)
        print(f"  {label:<20} {count:>4} samples  {bar} {pct:.1f}%")


def train_models() -> None:
    """Run the full ML training pipeline."""
    _print_banner()
    print("  Starting ML Training Pipeline...")
    print("-" * 64)

    from machine_learning.pipelines.ml_pipeline import run_training_pipeline
    results = run_training_pipeline(force_regenerate_dataset=False, force_retrain=True)

    print(f"\n  [OK] Training complete!")
    print(f"  Best model    : {results['best_model']}")
    print(f"  Best F1 score : {results['best_f1_score']:.4f}")
    print(f"  Duration      : {results['training_duration_seconds']:.1f}s")
    print(f"  Train samples : {results['train_samples']:,}")
    print(f"  Test samples  : {results['test_samples']:,}")
    print(f"\n  Model Comparison:")
    for row in results.get("comparison_table", []):
        print(f"  {row['Model']:<30} Acc={row['Accuracy']}  F1={row['F1 (Macro)']}")


def run_system_check() -> None:
    """Perform a full system health check."""
    _print_banner()
    print("  Running System Health Check...")
    print("-" * 64)

    checks = []

    # Database
    try:
        from database.database import init_db, check_db_connection
        init_db()
        db_ok = check_db_connection()
        checks.append(("Database", "[OK] Connected" if db_ok else "[FAIL] Failed"))
    except Exception as exc:
        checks.append(("Database", f"[ERROR] {exc}"))

    # Dataset
    try:
        from backend.config.settings import settings
        dataset_exists = os.path.exists(settings.DATASET_PATH)
        checks.append(("Dataset", "[OK] Found" if dataset_exists else "[WARN] Not generated"))
    except Exception as exc:
        checks.append(("Dataset", f"[ERROR] {exc}"))

    # ML Models
    try:
        from backend.config.settings import settings
        model_exists = os.path.exists(settings.BEST_MODEL_PATH)
        checks.append(("ML Models", "[OK] Trained" if model_exists else "[WARN] Not trained"))
    except Exception as exc:
        checks.append(("ML Models", f"[ERROR] {exc}"))

    # FastAPI import
    try:
        from backend.core.app import app
        checks.append(("FastAPI App", "[OK] Importable"))
    except Exception as exc:
        checks.append(("FastAPI App", f"[ERROR] Import: {exc}"))

    # Auth
    try:
        import warnings
        from backend.authentication.jwt_handler import hash_password, verify_password
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _test_pw = "CheckPwd1"
            hashed = hash_password(_test_pw)
            ok = verify_password(_test_pw, hashed)
        assert ok, "Password verification returned False"
        checks.append(("JWT Auth", "[OK] Working"))
    except Exception as exc:
        checks.append(("JWT Auth", f"[ERROR] {exc}"))

    # Print results
    print()
    for component, status in checks:
        print(f"  {component:<25} {status}")

    all_ok = all("[OK]" in s for _, s in checks)
    print()
    if all_ok:
        print("  All systems operational!")
    else:
        print("  Some systems need attention. Run missing steps from Quick Start.")
    print("-" * 64)


def print_help() -> None:
    """Print usage help."""
    _print_banner()
    print("""
  USAGE:
    python main.py <command>

  COMMANDS:
    api      Start the FastAPI backend  (port 8000)
    ui       Start the Streamlit UI     (port 8501)
    dataset  Generate the PII dataset
    train    Train all ML models
    check    Run system health check
    help     Show this help message

  EXAMPLES:
    python main.py api             # Start API server
    python main.py ui              # Start Streamlit app
    python main.py dataset         # Generate dataset
    python main.py train           # Train ML models
    python main.py check           # Health check

  QUICK START (first time):
    1. pip install -r requirements.txt
    2. python main.py check         # Verify setup
    3. python main.py dataset       # Generate dataset
    4. python main.py train         # Train models
    5. python main.py ui            # Launch dashboard

  API DOCS:
    After starting the API: http://localhost:8000/api/docs

  DEFAULT CREDENTIALS:
    Username: admin
    Password: Admin@1234
""")


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from utils.logger import setup_logging
    setup_logging(level="INFO")

    command = sys.argv[1].lower() if len(sys.argv) > 1 else "help"

    commands = {
        "api": start_api,
        "ui": start_ui,
        "dataset": generate_dataset,
        "train": train_models,
        "check": run_system_check,
        "help": print_help,
        "--help": print_help,
        "-h": print_help,
    }

    if command not in commands:
        print(f"\n  ❌ Unknown command: '{command}'")
        print("  Run: python main.py help  for usage information.")
        sys.exit(1)

    try:
        commands[command]()
    except KeyboardInterrupt:
        print("\n\n  👋 Shutting down gracefully. Goodbye!")
    except Exception as exc:
        print(f"\n  ❌ Fatal error: {exc}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
