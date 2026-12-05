"""Demo: process the sample claims batch end-to-end.

    python projects/claims_automation/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from claims_automation.pipeline import process_directory


def main():
    claims_dir = os.path.join(os.path.dirname(__file__), "data", "claims")
    report = process_directory(claims_dir)
    print(report.render())


if __name__ == "__main__":
    main()
