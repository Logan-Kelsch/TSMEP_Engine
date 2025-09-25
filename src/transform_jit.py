'''
9/21/2025 - Fate happens now, you decide.

Incredible discoveries with recent genetic programming.
Discovered Multi-Expression Programming and am writing this out for general use.
'''

import bottleneck as b
import numpy as np
from numba import njit, prange

# --- MAX (rolling max, per-column windows) ---

@njit(fastmath=True, inline='always')
def _MAX_col(col, w, mc, out):
    """
    Compute rolling max for a single column.
    col: (m,) read-only source
    out: (m,) destination
    """
    m = col.shape[0]
    if w < 1: w = 1
    if mc < 1: mc = 1

    dq = np.empty(w, np.int64)  # circular deque of indices
    head = 0
    size = 0

    for i in range(m):
        s = i - w + 1

        # expire head
        while size > 0:
            front = dq[head]
            if front < s:
                head = (head + 1) % w
                size -= 1
            else:
                break

        # pop back while current >= last
        while size > 0:
            back_pos = (head + size - 1) % w
            if col[i] >= col[dq[back_pos]]:
                size -= 1
            else:
                break

        # push i
        back_pos = (head + size) % w
        dq[back_pos] = i
        size += 1

        # valid count in the window
        if s < 0:
            valid = i + 1
        else:
            valid = w

        if valid >= mc:
            out[i] = col[dq[head]]
        else:
            out[i] = np.nan


@njit(parallel=True, fastmath=True)
def _MAX_out(x, windows, mc_scalar, mc_vec, out):
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]
        _MAX_col(x[:, j], w, mc, out[:, j])


@njit(parallel=True, fastmath=True)
def _MAX_inp(x, windows, mc_scalar, mc_vec):
    """
    In-place: makes one per-column scratch copy for the read path.
    Writes results back into x[:, j].
    """
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]

        col = np.empty(m, x.dtype)
        # manual copy (numba-friendly)
        for i in range(m):
            col[i] = x[i, j]

        _MAX_col(col, w, mc, x[:, j])

# --- MIN (rolling min, per-column windows) ---

@njit(fastmath=True, inline='always')
def _MIN_col(col, w, mc, out):
    m = col.shape[0]
    if w < 1: w = 1
    if mc < 1: mc = 1

    dq = np.empty(w, np.int64)  # circular deque of indices (monotonically increasing values)
    head = 0
    size = 0

    for i in range(m):
        s = i - w + 1

        # expire head
        while size > 0:
            front = dq[head]
            if front < s:
                head = (head + 1) % w
                size -= 1
            else:
                break

        # pop back while current <= last  (note <= to keep earliest index for ties consistent)
        while size > 0:
            back_pos = (head + size - 1) % w
            if col[i] <= col[dq[back_pos]]:
                size -= 1
            else:
                break

        # push i
        back_pos = (head + size) % w
        dq[back_pos] = i
        size += 1

        # valid count
        valid = (i + 1) if s < 0 else w
        if valid >= mc:
            out[i] = col[dq[head]]
        else:
            out[i] = np.nan


@njit(parallel=True, fastmath=True)
def _MIN_out(x, windows, mc_scalar, mc_vec, out):
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]
        _MIN_col(x[:, j], w, mc, out[:, j])


@njit(parallel=True, fastmath=True)
def _MIN_inp(x, windows, mc_scalar, mc_vec):
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]
        # scratch read-only copy of the column
        col = np.empty(m, x.dtype)
        for i in range(m):
            col[i] = x[i, j]
        _MIN_col(col, w, mc, x[:, j])


# --- AVG (rolling average over last up-to-w samples, per column) ---

@njit(fastmath=True, inline='always')
def _AVG_col(col, w, mc, out):
    m = col.shape[0]
    if w < 1: w = 1
    if mc < 1: mc = 1

    s = 0.0  # running sum
    for i in range(m):
        s += col[i]
        if i >= w:
            s -= col[i - w]
        # current window length (min(i+1, w))
        win_len = i + 1 if i < (w - 1) else w
        if win_len >= mc:
            out[i] = s / win_len
        else:
            out[i] = np.nan


@njit(parallel=True, fastmath=True)
def _AVG_out(x, windows, mc_scalar, mc_vec, out):
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]
        _AVG_col(x[:, j], w, mc, out[:, j])


@njit(parallel=True, fastmath=True)
def _AVG_inp(x, windows, mc_scalar, mc_vec):
    m, n = x.shape
    for j in prange(n):
        w = windows[j]
        mc = mc_scalar if mc_scalar >= 0 else mc_vec[j]
        col = np.empty(m, x.dtype)
        for i in range(m):
            col[i] = x[i, j]
        _AVG_col(col, w, mc, x[:, j])

# --- HKP (exponentiated hawkes process kernel version with independent kappa per column) ---

@njit(parallel=True, fastmath=True)
def _HKP_inp(x, decays):
    m, n = x.shape
    for j in prange(n):
        d = decays[j]
        # x[0, j] stays as-is (initial condition)
        for t in range(1, m):
            x[t, j] = d * x[t-1, j] + x[t, j]

@njit(parallel=True, fastmath=True)
def _HKP_out(x, decays, out):
    m, n = x.shape
    for j in prange(n):
        out[0, j] = x[0, j]
        d = decays[j]
        for t in range(1, m):
            out[t, j] = d * out[t-1, j] + x[t, j]