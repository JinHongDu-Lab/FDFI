"""Explain unseen observations using a separate reference sample.

Run with ``python examples/held_out.py`` after installing the checkout and pandas.
Pass --flow to include a short CPU flow fit (requires the flow extra).
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from fdfi.explainers import EOTExplainer, FlowExplainer, OTExplainer


def split_data():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["size", "age", "distance"])
    X["distance"] += 0.6 * X["age"]
    y = 2 * X["size"] - X["age"] + rng.normal(scale=0.25, size=len(X))
    train, rest = train_test_split(X, train_size=150, random_state=42)
    background, evaluation = train_test_split(rest, train_size=90, random_state=43)
    return train, background, evaluation, y


def main(include_flow=False):
    train, background, evaluation, y = split_data()
    predictor = RandomForestRegressor(n_estimators=40, random_state=0)
    predictor.fit(train, y.loc[train.index])
    # The predictor has never seen these evaluation rows. Keeping the reference
    # set fixed also lets us compare multiple evaluation cohorts on the same map.
    methods = [(OTExplainer, {}), (EOTExplainer, {"n_eta": 4})]
    if include_flow:
        methods.append(
            (FlowExplainer, {"num_steps": 100, "device": "cpu", "verbose": False})
        )
    for cls, options in methods:
        explainer = cls(
            predictor.predict, data=background, nsamples=10, random_state=0, **options
        )
        result = explainer(evaluation, y=y.loc[evaluation.index])
        print(cls.__name__, "with observed responses")
        print(result.conf_int().summary())
        print("Without responses (prediction changes)")
        print(explainer(evaluation).summary_frame(sort=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", action="store_true", help="also fit a small flow")
    main(parser.parse_args().flow)
