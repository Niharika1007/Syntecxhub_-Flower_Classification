#!/usr/bin/env python3
"""
iris_cli.py
Usage:
  python iris_cli.py --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
  python iris_cli.py 5.1 3.5 1.4 0.2
"""
import argparse
import joblib
import numpy as np
from sklearn.datasets import load_iris

MODEL_PATH = "logistic_iris_pipeline.joblib"

def parse_args():
    p = argparse.ArgumentParser(description="Predict Iris species from 4 features")
    p.add_argument("features", nargs="*", type=float, help="Four features: sepal_length sepal_width petal_length petal_width")
    p.add_argument("--sepal-length", type=float)
    p.add_argument("--sepal-width", type=float)
    p.add_argument("--petal-length", type=float)
    p.add_argument("--petal-width", type=float)
    return p.parse_args()

def main():
    args = parse_args()
    if args.features and len(args.features) == 4:
        feats = args.features
    else:
        if None not in (args.sepal_length, args.sepal_width, args.petal_length, args.petal_width):
            feats = [args.sepal_length, args.sepal_width, args.petal_length, args.petal_width]
        else:
            print("Please provide 4 features either positionally or with flags. See --help")
            return
    model = joblib.load(MODEL_PATH)
    X = np.array(feats).reshape(1, -1)
    pred = model.predict(X)[0]
    iris = load_iris()
    print(f"Features: {feats} -> Predicted species: {iris.target_names[pred]} (target={pred})")

if __name__ == '__main__':
    main()
