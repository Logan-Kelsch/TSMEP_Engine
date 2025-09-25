
import transform_jit as t_jit

import numpy as np


def t_MAX(
	x: np.ndarray,
	window,
	min_count=1,
	out: np.ndarray | None = None,
	in_place: bool = False
):
	"""
	Rolling max down axis=0 with per-column windows and min_count.

	Parameters
	----------
	x : (m, n) array. If integers are passed and min_count causes NaNs,
		we'll upcast to float (float32 by default) to hold NaNs.
	window : int or (n,) int
		Size per column (>=1). If scalar, same for all columns.
	min_count : int or (n,) int
		Required valid count before emitting a max (else NaN).
	out : optional (m, n) array
		Only used when in_place=False. Must be float dtype to carry NaNs.
	in_place : bool
		If True (hot path), write results back into x (using a per-column
		scratch copy internally to avoid read/overwrite hazards).
	prefer_float32 : bool
		When upcasting is needed (e.g., integer x but we must write NaNs),
		choose float32 if True (bandwidth-friendly), else float64.

	Returns
	-------
	ndarray
		If in_place=True, returns x (modified). Otherwise returns out.
	"""
	if x.ndim != 2:
		raise ValueError("x must be 2D (m, n)")

	m, n = x.shape

	# Normalize window -> (n,)
	if np.isscalar(window):
		windows = np.full(n, int(window), dtype=np.int64)
	else:
		windows = np.asarray(window, dtype=np.int64)
		if windows.shape != (n,):
			raise ValueError("window must be scalar or shape (n,)")

	# Normalize min_count -> use scalar fast path when possible
	if np.isscalar(min_count):
		mc_scalar = int(min_count)
		mc_vec = np.empty(1, dtype=np.int64)  # ignored
	else:
		mc_vec = np.asarray(min_count, dtype=np.int64)
		if mc_vec.shape != (n,):
			raise ValueError("min_count must be scalar or shape (n,)")
		mc_scalar = -1  # sentinel to use vector

	# Ensure C-contiguity for best parallel access
	if not x.flags.c_contiguous:
		x = np.ascontiguousarray(x)

	# If we will produce NaNs for warm-up rows, output dtype must be float
	needs_nan = True  # rolling windows with min_count generally emit NaN at the top
	#was going to make this an option but changed my mind
	float_dtype = np.float32

	if in_place:
		# In-place path: ensure dtype can carry NaN
		if not np.issubdtype(x.dtype, np.floating):
			# upcast integers -> float to carry NaNs
			x = x.astype(float_dtype, copy=True)
		# run kernel
		t_jit._MAX_inp(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64))
		return x

	# out-of-place path
	if out is None:
		if np.issubdtype(x.dtype, np.floating):
			out = np.empty_like(x)  # same float dtype
		else:
			# integers but need NaN -> allocate float
			out = np.empty((m, n), dtype=float_dtype)
	else:
		if out.shape != x.shape:
			raise ValueError("out has wrong shape")
		if needs_nan and not np.issubdtype(out.dtype, np.floating):
			raise TypeError("out must be a floating dtype to carry NaNs")

	if not out.flags.c_contiguous:
		out = np.ascontiguousarray(out)

	t_jit._MAX_out(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64), out)
	return out


def t_MIN(
	x: np.ndarray,
	window,
	min_count=1,
	out: np.ndarray | None = None,
	in_place: bool = False
):
	"""
	Rolling min down axis=0 with per-column windows and min_count.
	Mirrors t_MAX API/behavior.
	"""
	if x.ndim != 2:
		raise ValueError("x must be 2D (m, n)")
	m, n = x.shape

	# window -> (n,)
	if np.isscalar(window):
		windows = np.full(n, int(window), dtype=np.int64)
	else:
		windows = np.asarray(window, dtype=np.int64)
		if windows.shape != (n,):
			raise ValueError("window must be scalar or shape (n,)")

	# min_count -> scalar fast path or vector
	if np.isscalar(min_count):
		mc_scalar = int(min_count)
		mc_vec = np.empty(1, dtype=np.int64)
	else:
		mc_vec = np.asarray(min_count, dtype=np.int64)
		if mc_vec.shape != (n,):
			raise ValueError("min_count must be scalar or shape (n,)")
		mc_scalar = -1

	if not x.flags.c_contiguous:
		x = np.ascontiguousarray(x)

	needs_nan = True
	#was going to make this an option but changed my mind
	float_dtype = np.float32

	if in_place:
		if not np.issubdtype(x.dtype, np.floating):
			x = x.astype(float_dtype, copy=True)
		t_jit._MIN_inp(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64))
		return x

	if out is None:
		if np.issubdtype(x.dtype, np.floating):
			out = np.empty_like(x)
		else:
			out = np.empty((m, n), dtype=float_dtype)
	else:
		if out.shape != x.shape:
			raise ValueError("out has wrong shape")
		if needs_nan and not np.issubdtype(out.dtype, np.floating):
			raise TypeError("out must be floating dtype to carry NaNs")

	if not out.flags.c_contiguous:
		out = np.ascontiguousarray(out)

	t_jit._MIN_out(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64), out)
	return out


def t_AVG(
	x: np.ndarray,
	window,
	min_count=1,
	out: np.ndarray | None = None,
	in_place: bool = False
):
	"""
	Rolling mean down axis=0 with per-column windows and min_count.
	Uses a running-sum O(m) kernel; emits NaN until min_count is met.
	"""
	if x.ndim != 2:
		raise ValueError("x must be 2D (m, n)")
	m, n = x.shape

	# window -> (n,)
	if np.isscalar(window):
		windows = np.full(n, int(window), dtype=np.int64)
	else:
		windows = np.asarray(window, dtype=np.int64)
		if windows.shape != (n,):
			raise ValueError("window must be scalar or shape (n,)")

	# min_count
	if np.isscalar(min_count):
		mc_scalar = int(min_count)
		mc_vec = np.empty(1, dtype=np.int64)
	else:
		mc_vec = np.asarray(min_count, dtype=np.int64)
		if mc_vec.shape != (n,):
			raise ValueError("min_count must be scalar or shape (n,)")
		mc_scalar = -1

	if not x.flags.c_contiguous:
		x = np.ascontiguousarray(x)

	needs_nan = True
	#was going to make this an option but changed my mind
	float_dtype = np.float32

	if in_place:
		# averages must be floating for non-integer divisions and NaNs
		if not np.issubdtype(x.dtype, np.floating):
			x = x.astype(float_dtype, copy=True)
		t_jit._AVG_inp(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64))
		return x

	if out is None:
		# always prefer float output for averages
		if np.issubdtype(x.dtype, np.floating):
			out = np.empty_like(x)
		else:
			out = np.empty((m, n), dtype=float_dtype)
	else:
		if out.shape != x.shape:
			raise ValueError("out has wrong shape")
		if needs_nan and not np.issubdtype(out.dtype, np.floating):
			raise TypeError("out must be floating dtype to carry NaNs")

	if not out.flags.c_contiguous:
		out = np.ascontiguousarray(out)

	t_jit._AVG_out(x, windows, mc_scalar, mc_vec if mc_scalar < 0 else np.empty(1, np.int64), out)
	return out

def t_NEG(
	x	:	np.ndarray, 
	out	=	None
):
	np.negative(x, out=(x if out is None else out))
	return x if out is None else out

def t_DIF(
	x	:	np.ndarray,
	a	:	np.ndarray,
	out	=	None
):
	a = np.asanyarray(a)
	a = a.reshape(1, -1) if a.ndim == 1 else a
	np.subtract(x, a, out=(x if out is None else out))
	return x if out is None else out

def t_ADD(
	x	:	np.ndarray,
	a	:	np.ndarray,
	out	=	None
):
	a = np.asanyarray(a)
	a = a.reshape(1, -1) if a.ndim == 1 else a
	np.add(x, a, out=(x if out is None else out))
	return x if out is None else out

def t_SQR(
	x	:	np.ndarray,
	out	=	None
):
	np.square(x, out=(x if out is None else out))
	return x if out is None else out

def t_SIN(x, out=None):
	dst = x if out is None else out
	if not np.issubdtype(dst.dtype, np.floating):
		if out is None: 
			x = x.astype(np.float32, copy=True)
			dst = x
		else: 
			raise TypeError("out must be a floating dtype")
	np.clip(x, -1.0, 1.0, out=dst)
	np.multiply(x, np.pi, out=dst)     # dst = π * x
	np.sin(dst, out=dst)               # dst = sin(dst)
	return dst

def t_COS(x, out=None):
	dst = x if out is None else out
	if not np.issubdtype(dst.dtype, np.floating):
		if out is None: 
			x = x.astype(np.float32, copy=True)
			dst = x
		else: 
			raise TypeError("out must be a floating dtype")
	np.clip(x, -1.0, 1.0, out=dst)
	np.multiply(x, np.pi, out=dst)     # dst = π * x
	np.cos(dst, out=dst)               # dst = cos(dst)
	return dst

def t_ASN(x, out=None):
	dst = x if out is None else out
	if not np.issubdtype(dst.dtype, np.floating):
		if out is None: 
			x = x.astype(np.float32, copy=True)
			dst = x
		else: 
			raise TypeError("out must be a floating dtype")
	np.clip(x, -1.0, 1.0, out=dst)     # clamp to [-1, 1]
	np.arcsin(dst, out=dst)            # dst = asin(dst)
	return dst

def t_ACS(x, out=None):
	dst = x if out is None else out
	if not np.issubdtype(dst.dtype, np.floating):
		if out is None: 
			x = x.astype(np.float32, copy=True)
			dst = x
		else: 
			raise TypeError("out must be a floating dtype")
	np.clip(x, -1.0, 1.0, out=dst)     # clamp to [-1, 1]
	np.arccos(dst, out=dst)            # dst = acos(dst)
	return dst

def t_ATN(x, out=None):
	dst = x if out is None else out
	if not np.issubdtype(dst.dtype, np.floating):
		if out is None: 
			x = x.astype(np.float32, copy=True)
			dst = x
		else: 
			raise TypeError("out must be a floating dtype")
	np.arctan(x if dst is not x else dst, out=dst)  # in-place safe
	return dst


def t_RNG(
	x	:	np.ndarray,
	delta_max,
	delta_min,
	min_count	:	int	=	1,
	out	=	None,
	in_place	:	bool	=	True
):	
	#taking this option away
	fdt = np.float32

	mx = np.empty(x.shape, dtype=np.float32)
	mn = np.empty(x.shape, dtype=np.float32)

	t_MAX(x, delta_max, min_count=min_count, out=mx, in_place=False)
	t_MIN(x, delta_min, min_count=min_count, out=mn, in_place=False)

	# choose destination
	if in_place:
		if not np.issubdtype(x.dtype, np.floating):
			x = x.astype(fdt, copy=True)      # upcast ints so we can store NaN/real ratios
		dst = x
	else:
		if out is None:
			out = np.empty(x.shape, dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else fdt))
		dst = out

	# dst = 2 * (x - mn) / (mx - mn) - 1   (no extra temporaries; safe where range<=0)
	np.subtract(x, mn, out=dst)
	np.subtract(mx, mn, out=mx)                  # reuse mx as the range
	np.divide(dst, mx, out=dst, where=(mx > 0))  # leaves NaNs where mn was NaN; leaves prev where range<=0
	np.multiply(dst, 2.0, out=dst)
	np.subtract(dst, 1.0, out=dst)

	return dst

def t_HKP(
	x:	np.ndarray,
	kappa,
	out	:	np.ndarray	|	None	=	None,
	in_place	:	bool	=	True
):
	"""
	Hawkes-like process (per column):
		y[0] = x[0]
		y[t] = exp(-kappa_j) * y[t-1] + x[t],  t=1..m-1

	kappa: scalar or (n,). Larger kappa -> faster decay.
	If in_place=True (98% case), writes results back into x safely in one pass.
	"""

	if x.ndim != 2:
		raise ValueError("x must be 2D (m, n)")
	m, n = x.shape

	# Normalize kappa -> vector (n,)
	if np.isscalar(kappa):
		if kappa <= 0:
			raise ValueError("kappa must be > 0")
		kvec = np.full(n, float(kappa), dtype=np.float64)
	else:
		kvec = np.asarray(kappa, dtype=np.float64)
		if kvec.shape != (n,):
			raise ValueError("kappa must be scalar or shape (n,)")
		if np.any(kvec <= 0):
			raise ValueError("all kappa must be > 0")

	# Precompute per-column decays = exp(-kappa_j) once (host-side, vectorized)
	decays = np.exp(-kvec).astype(np.float32, copy=False)

	# Ensure contiguity for the kernels
	if not x.flags.c_contiguous:
		x = np.ascontiguousarray(x)

	fdt = np.float32

	if in_place:
		# In-place is safe (uses y[t-1] already written, and x[t] not yet overwritten).
		if not np.issubdtype(x.dtype, np.floating):
			x = x.astype(fdt, copy=True)   # upcast ints to float
		t_jit._HKP_inp(x, decays)
		return x

	# Out-of-place
	if out is None:
		out = np.empty_like(x, dtype=(x.dtype if np.issubdtype(x.dtype, np.floating) else fdt))
	else:
		if out.shape != x.shape:
			raise ValueError("out has wrong shape")
		if not out.flags.c_contiguous:
			out = np.ascontiguousarray(out)

	t_jit._HKP_out(x if x.flags.c_contiguous else np.ascontiguousarray(x), decays, out)
	return out

