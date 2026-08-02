import os
import sys

# Ensure root code dir is in sys.path
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from run import run_pipeline

if __name__ == "__main__":
    run_pipeline()
