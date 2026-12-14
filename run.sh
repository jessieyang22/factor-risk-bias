#!/bin/sh
set -e
python3 src/fetch.py      # public data: Wikipedia S&P 500 list + Yahoo daily prices
python3 src/evaluate.py   # fits the model and writes results/bias_grid.csv
python3 -m pytest -q tests
