#!/usr/bin/env python
"""Validate project setup and configuration."""

import os
import sys
from pathlib import Path


def check_python_version():
    """Check Python version is 3.9+."""
    if sys.version_info < (3, 9):
        print("❌ Python 3.9+ required")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    return True


def check_env_file():
    """Check if .env file exists."""
    if not Path(".env").exists():
        print("⚠️  .env file not found (copy from .env.example)")
        return False
    print("✅ .env file exists")
    return True


def check_api_key():
    """Check if OpenAI API key is set."""
    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your-api-key-here":
        print("⚠️  OPENAI_API_KEY not configured in .env")
        return False
    print("✅ OPENAI_API_KEY is set")
    return True


def check_dependencies():
    """Check if key dependencies are installed."""
    missing = []
    deps = [
        "openai",
        "fastapi",
        "pydantic",
        "pandas",
        "loguru",
        "rich",
        "tenacity",
    ]

    for dep in deps:
        try:
            __import__(dep)
        except ImportError:
            missing.append(dep)

    if missing:
        print(f"❌ Missing dependencies: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False

    print(f"✅ All key dependencies installed")
    return True


def check_directories():
    """Check if required directories exist."""
    dirs = ["data", "models", "logs", "notebooks", "src", "tests"]
    missing = [d for d in dirs if not Path(d).exists()]

    if missing:
        print(f"❌ Missing directories: {', '.join(missing)}")
        return False

    print("✅ All required directories exist")
    return True


def check_example_data():
    """Check if example datasets exist."""
    examples = [
        "data/examples/customer_support.jsonl",
        "data/examples/code_assistant.jsonl",
    ]
    missing = [e for e in examples if not Path(e).exists()]

    if missing:
        print(f"⚠️  Missing example data: {', '.join(missing)}")
        return False

    print("✅ Example datasets available")
    return True


def test_imports():
    """Test that main modules can be imported."""
    try:
        from src.fine_tuning.supervised import SupervisedFineTuner
        from src.data.data_processor import DataProcessor
        from src.data.validators import DataValidator
        from src.deployment.model_loader import ModelLoader

        print("✅ All modules can be imported")
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False


def test_data_validation():
    """Test data validation on example dataset."""
    try:
        from src.data.validators import DataValidator

        validator = DataValidator()
        is_valid, errors = validator.validate_file(
            "data/examples/customer_support.jsonl"
        )

        if not is_valid:
            print(f"⚠️  Example data validation failed: {len(errors)} errors")
            return False

        print("✅ Example data validation passed")
        return True
    except Exception as e:
        print(f"❌ Validation test failed: {e}")
        return False


def main():
    """Run all validation checks."""
    print("=" * 60)
    print("OpenAI Fine-Tuning Setup Validation")
    print("=" * 60)
    print()

    checks = [
        ("Python Version", check_python_version),
        ("Environment File", check_env_file),
        ("API Key", check_api_key),
        ("Dependencies", check_dependencies),
        ("Directories", check_directories),
        ("Example Data", check_example_data),
        ("Module Imports", test_imports),
        ("Data Validation", test_data_validation),
    ]

    results = []
    for name, check in checks:
        print(f"\nChecking {name}...")
        results.append(check())

    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)

    if passed == total:
        print(f"🎉 All checks passed! ({passed}/{total})")
        print("\nYou're ready to start fine-tuning!")
        print("\nNext steps:")
        print("  1. jupyter lab notebooks/")
        print("  2. Open 01_supervised_fine_tuning.ipynb")
        sys.exit(0)
    else:
        print(f"⚠️  {passed}/{total} checks passed")
        print("\nPlease fix the issues above before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()
