#!/usr/bin/env python3
"""Entry point: python run.py <command> [options]"""
import sys

from stockbot.cli import main

if __name__ == "__main__":
    sys.exit(main())