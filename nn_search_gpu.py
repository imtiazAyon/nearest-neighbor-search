#!/usr/bin/env python3
"""
Batched Linear Scan — GPU (CuPy)

GPU-accelerated nearest-neighbor search using CuPy (CUDA). Implements the
same batched linear scan algorithm as nn_search_cpu.py for direct performance
comparison. Requires an NVIDIA GPU with CUDA support.
"""

import numpy as np
import cupy as cp
import argparse
import sys
import time

from data_loaders import load_glove, load_pubs, load_queries, load_query_labels


def batched_linear_scan_gpu(X, Q, b):
    """
    Finds the nearest neighbor in X for each row of Q using batched linear
    scan on the GPU via CuPy.

    Parameters:
    - X: (n, d) CuPy float32 array on GPU
    - Q: (m, d) CuPy float32 array on GPU
    - b: batch size (number of queries processed per iteration)

    Returns an (m,) CuPy integer array I where X[I[i]] is the nearest neighbor
    to Q[i] under the Euclidean norm. Synchronizes the CUDA stream before returning.
    """
    m = Q.shape[0]
    I = cp.zeros(m, dtype=np.int64)
    Q_chunks = cp.array_split(Q, np.ceil(m / b).astype(int))

    for i, Q_chunk in enumerate(Q_chunks):
        D = Q_chunk[:, cp.newaxis, :] - X[cp.newaxis, :, :]
        distances = cp.linalg.norm(D, axis=2)
        I_chunk = cp.argmin(distances, axis=1)
        I[i * b:(i + 1) * b] = I_chunk

    cp.cuda.Stream.null.synchronize()
    return I


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Nearest neighbor search via batched linear scan (GPU/CuPy).'
    )
    parser.add_argument('-d', '--dataset', type=str, required=True,
                        help='Dataset file (pubs or glove format)')
    parser.add_argument('-q', '--queries', type=str, required=True,
                        help='Query vectors file')
    parser.add_argument('-l', '--labels', type=str, required=False,
                        help='Ground-truth labels file for accuracy verification')
    parser.add_argument('-b', '--batch-size', type=int, required=False,
                        help='Batch size for query processing')
    args = parser.parse_args()

    # Warm up the GPU — first CUDA call has higher latency
    _ = cp.asarray([0], blocking=True)

    t_load_start = time.time()
    if 'pubs' in args.dataset:
        (X, L) = load_pubs(args.dataset)
    elif 'glove' in args.dataset:
        (X, L) = load_glove(args.dataset)
    else:
        sys.stderr.write(f'{sys.argv[0]}: error: Only glove/pubs datasets are supported\n')
        exit(1)
    t_load_end = time.time()

    (n, d) = X.shape
    assert len(L) == n

    Q = load_queries(args.queries)
    m = Q.shape[0]
    assert Q.shape[1] == d

    assert X.flags['C_CONTIGUOUS']
    assert Q.flags['C_CONTIGUOUS']
    assert X.dtype == np.float32
    assert Q.dtype == np.float32

    QL = None
    if args.labels is not None:
        QL = load_query_labels(args.labels)
        assert len(QL) == m

    t_transfer_start = time.time()
    X_gpu = cp.asarray(X, blocking=True)
    Q_gpu = cp.asarray(Q, blocking=True)
    t_transfer_end = time.time()

    t_query_start = time.time()
    I_gpu = batched_linear_scan_gpu(X_gpu, Q_gpu, args.batch_size)
    t_query_end = time.time()
    assert I_gpu.shape == (m,)

    I = cp.asnumpy(I_gpu)

    num_erroneous = 0
    if QL is not None:
        for (i, j) in enumerate(I):
            if QL[i] != L[j]:
                sys.stderr.write(
                    f'{i}th query was erroneous: got "{L[j]}", expected "{QL[i]}"\n'
                )
                num_erroneous += 1

    print(f'Loading dataset ({n} vectors of length {d}) took {t_load_end - t_load_start:.4f}s')
    print(f'Host→GPU transfer took {t_transfer_end - t_transfer_start:.4f}s')
    print(f'Performing {m} NN queries took {t_query_end - t_query_start:.4f}s')
    print(f'Number of erroneous queries: {num_erroneous}')
