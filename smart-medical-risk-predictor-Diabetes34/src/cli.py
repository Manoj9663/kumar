import argparse
from .main import run_notebook_pipeline

def main():
    parser = argparse.ArgumentParser(description="ML Project CLI")
    parser.add_argument("--run", action="store_true", help="Run full pipeline")
    args = parser.parse_args()

    if args.run:
        run_notebook_pipeline()

if __name__ == "__main__":
    main()