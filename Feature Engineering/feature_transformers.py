"""Shared transformers for SmartTicket-NLP feature pipelines."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DataFrameColumnSelector(BaseEstimator, TransformerMixin):
    """Select named DataFrame columns as text or numeric arrays."""

    def __init__(self, columns, one_dimensional=False):
        self.columns = columns
        self.one_dimensional = one_dimensional

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        selected = X.loc[:, self.columns]
        if self.one_dimensional:
            return selected.iloc[:, 0].fillna("").astype(str).to_numpy()
        return selected.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
