#!/usr/bin/env python
"""
Installation verification script.
Run after `pip install -r requirements.txt` to verify all dependencies work.
"""
import sys
import subprocess

def check_import(module_name, package_name=None):
    """Check if a module can be imported."""
    try:
        __import__(module_name)
        print(f"  [OK] {module_name}")
        return True
    except ImportError as e:
        print(f"  [FAIL] {module_name} - {e}")
        return False

def check_version(module_name, min_version=None):
    """Check module version."""
    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"    {module_name}=={version}")
        return True
    except Exception as e:
        print(f"    {module_name} - version check failed: {e}")
        return False

def main():
    print("=" * 60)
    print("Stock Trading ML Pipeline - Installation Verification")
    print("=" * 60)
    print(f"\nPython: {sys.version}")
    
    # Core dependencies
    print("\n--- Core Dependencies ---")
    core = [
        'pandas', 'numpy', 'scipy', 'sklearn', 'xgboost', 'lightgbm',
        'ta', 'joblib', 'pyarrow', 'yfinance'
    ]
    
    all_ok = True
    for mod in core:
        if not check_import(mod):
            all_ok = False
    
    # Optional dependencies
    print("\n--- Optional Dependencies ---")
    optional = [
        ('fredapi', 'fredapi'),
        ('torch', 'torch'),
        ('tensorflow', 'tensorflow'),
        ('matplotlib', 'matplotlib'),
        ('seaborn', 'seaborn'),
        ('jupyter', 'jupyter'),
    ]
    
    for mod, pkg in optional:
        check_import(mod, pkg)
    
    # Version info
    print("\n--- Versions ---")
    for mod in core + [m for m, _ in optional]:
        check_version(mod)
    
    # Check data directories
    print("\n--- Directory Structure ---")
    from pathlib import Path
    dirs = ['data/raw', 'data/processed', 'models', 'logs', 'scripts', 'notebooks']
    for d in dirs:
        path = Path(d)
        status = "[OK]" if path.exists() else "[CREATE]"
        print(f"  {status} {d}/")
    
    # Check scripts
    print("\n--- Pipeline Scripts ---")
    scripts = [
        'scripts/config.py',
        'scripts/data_collector.py',
        'scripts/data_processor.py',
        'scripts/train_ml_models.py',
        'scripts/simulate_trading.py',
        'scripts/portfolio_optimization.py',
        'scripts/analyze_predictions.py',
    ]
    for s in scripts:
        path = Path(s)
        status = "[OK]" if path.exists() else "[FAIL]"
        print(f"  {status} {s}")
    
    # Check notebooks
    print("\n--- Notebooks ---")
    for i in range(1, 7):
        nb = Path(f'notebooks/0{i}_*.ipynb')
        files = list(nb.parent.glob(nb.name))
        status = "[OK]" if files else "[FAIL]"
        print(f"  {status} notebook {i}")
    
    print("\n" + "=" * 60)
    if all_ok:
        print("[OK] All core dependencies installed successfully!")
        print("\nNext steps:")
        print("  1. Set FRED_API_KEY for macro data (optional):")
        print("     export FRED_API_KEY=your_key")
        print("  2. Run full pipeline:")
        print("     python main.py")
        print("  3. Or run incremental update:")
        print("     python main.py --incremental --days 7")
    else:
        print("[FAIL] Some core dependencies missing. Run: pip install -r requirements.txt")
        sys.exit(1)
    print("=" * 60)

if __name__ == "__main__":
    main()