#!/usr/bin/env python3
"""
Data loading utilities for the nearest-neighbor search benchmarks.

Supports the GloVe word embedding dataset and the UK pubs geospatial dataset.
"""

import csv
import numpy as np
import pandas as pd


def load_glove(fn: str):
    """
    Loads a GloVe word embedding file.

    Returns (X, L) where X is an (n, d) float32 array of embedding vectors
    and L is the list of words corresponding to each row.
    """
    df = pd.read_table(fn, sep=' ', index_col=0, header=None,
                       quoting=csv.QUOTE_NONE, keep_default_na=False)
    X = np.ascontiguousarray(df, dtype=np.float32)
    L = df.index.tolist()
    return (X, L)


def load_pubs(fn: str):
    """
    Loads the UK pubs geospatial dataset.

    Returns (X, L) where X is an (n, 2) float32 array of (easting, northing)
    coordinates and L is the list of pub names corresponding to each row.
    """
    df = pd.read_csv(fn)
    L = df['name'].tolist()
    X = np.ascontiguousarray(df[['easting', 'northing']], dtype=np.float32)
    return (X, L)


def load_queries(fn: str):
    """Loads an (m, d) float32 array of query vectors from a space-delimited file."""
    return np.loadtxt(fn, delimiter=' ', dtype=np.float32)


def load_query_labels(fn: str):
    """Loads the list of correct query answer labels, one string per line."""
    with open(fn, 'r') as f:
        return f.read().splitlines()
