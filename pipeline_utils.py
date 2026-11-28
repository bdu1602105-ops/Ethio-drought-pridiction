"""Helpers referenced by the saved model pipeline.

Kept in its own module (not in train_model.py) so that the dashboard can
load the pickled model without running the training script.
"""
import pandas as pd


def smote_strategy(y_values):
    """Raise minority classes to 50% of the majority class (used by SMOTENC)."""
    counts = pd.Series(y_values).value_counts()
    target = int(counts.max() * 0.50)
    return {cls: target for cls, n in counts.items() if n < target}
