import numpy as np
from numpy.linalg import LinAlgError
import scipy
import scipy.linalg
import scipy.optimize
import scipy.sparse
from datetime import datetime
from collections import defaultdict


def _scalar_value(value):
    """Return a finite Python float or None for an invalid scalar."""
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size != 1:
        return None
    result = float(array.reshape(-1)[0])
    return result if np.isfinite(result) else None


def _gradient_array(value, x):
    """Convert gradient to a finite float array matching x."""
    try:
        gradient = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if gradient.size == x.size and gradient.shape != x.shape:
        gradient = gradient.reshape(x.shape)
    if not np.all(np.isfinite(gradient)):
        return None
    return gradient


def _record_history(history, x, func_value, grad_norm, start_time):
    if history is None:
        return
    history['time'].append((datetime.now() - start_time).total_seconds())
    history['func'].append(func_value)
    history['grad_norm'].append(grad_norm)
    if x.size <= 2:
        history['x'].append(x.copy())


class LineSearchTool(object):
    """
    Line search tool for adaptively tuning the step size of the algorithm.

    method : String containing 'Wolfe', 'Armijo' or 'Constant'
        Method of tuning step-size.
        Must be be one of the following strings:
            - 'Wolfe' -- enforce strong Wolfe conditions;
            - 'Armijo" -- adaptive Armijo rule;
            - 'Constant' -- constant step size.
    kwargs :
        Additional parameters of line_search method:

        If method == 'Wolfe':
            c1, c2 : Constants for strong Wolfe conditions
            alpha_0 : Starting point for the backtracking procedure
                to be used in Armijo method in case of failure of Wolfe method.
        If method == 'Armijo':
            c1 : Constant for Armijo rule
            alpha_0 : Starting point for the backtracking procedure.
        If method == 'Constant':
            c : The step size which is returned on every step.
    """
    def __init__(self, method='Wolfe', **kwargs):
        self._method = method
        if self._method == 'Wolfe':
            self.c1 = kwargs.get('c1', 1e-4)
            self.c2 = kwargs.get('c2', 0.9)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Armijo':
            self.c1 = kwargs.get('c1', 1e-4)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Constant':
            self.c = kwargs.get('c', 1.0)
        else:
            raise ValueError('Unknown method {}'.format(method))

    def line_search(self, oracle, x_k, d_k, previous_alpha=None):
        """
        Finds the step size alpha for a given starting point x_k
        and for a given search direction d_k that satisfies necessary
        conditions for phi(alpha) = oracle.func(x_k + alpha * d_k).

        Parameters
        ----------
        oracle : BaseSmoothOracle-descendant object
            Oracle with .func_directional() and .grad_directional() methods implemented for computing
            function values and its directional derivatives.
        x_k : np.array
            Starting point
        d_k : np.array
            Search direction
        previous_alpha : float or None
            Starting point to use instead of self.alpha_0 to keep the progress from
             previous steps. If None, self.alpha_0, is used as a starting point.

        Returns
        -------
        alpha : float or None if failure
            Chosen step size
        """
        if self._method == 'Constant':
            return self.c

        def armijo(alpha):
            phi_0 = _scalar_value(oracle.func_directional(x_k, d_k, 0.0))
            grad_0 = _scalar_value(oracle.grad_directional(x_k, d_k, 0.0))
            if phi_0 is None or grad_0 is None or alpha is None:
                return None
            alpha = float(alpha)
            if not np.isfinite(alpha) or alpha <= 0:
                return None
            for _ in range(1000):
                phi = _scalar_value(oracle.func_directional(x_k, d_k, alpha))
                if phi is not None and phi <= phi_0 + self.c1 * alpha * grad_0:
                    return float(alpha)
                alpha *= 0.5
                if alpha < np.finfo(float).eps:
                    break
            return None

        if self._method == 'Armijo':
            start_alpha = previous_alpha if previous_alpha is not None else self.alpha_0
            return armijo(start_alpha)

        if self._method == 'Wolfe':
            result = scipy.optimize.line_search(
                oracle.func, oracle.grad, x_k, d_k,
                c1=self.c1, c2=self.c2
            )
            alpha = getattr(result, 'alpha', None)
            if alpha is None and isinstance(result, tuple):
                alpha = result[0]
            if alpha is not None and np.isfinite(alpha):
                return float(alpha)
            # If SciPy did not find a Wolfe point, fall back to Armijo.
            start_alpha = previous_alpha if previous_alpha is not None else self.alpha_0
            return armijo(start_alpha)

        return None


def gradient_descent(oracle, x_0, tolerance=1e-5, max_iter=10000,
                     line_search_options=None, trace=False, display=False):
    """
    Gradien descent optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively.
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format and is up to a student and is not checked in any way.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        "success" or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = gradient_descent(oracle, np.zeros(5), line_search_options={'method': 'Armijo', 'c1': 1e-4})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    history = defaultdict(list) if trace else None
    if line_search_options is None:
        line_search_options = {}
    line_search_tool = LineSearchTool(**line_search_options)
    x_k = np.array(x_0, dtype=float, copy=True)

    start_time = datetime.now()
    previous_alpha = None

    f_raw = oracle.func(x_k)
    f_k = _scalar_value(f_raw)
    g_k = _gradient_array(oracle.grad(x_k), x_k)
    if f_k is None or g_k is None:
        return x_k, 'computational_error', history

    grad_norm = float(np.linalg.norm(g_k))
    grad_norm_0 = grad_norm
    _record_history(history, x_k, f_raw, grad_norm, start_time)
    if display:
        print('iter 0: func={:.6e}, |grad|={:.6e}'.format(f_k, grad_norm))

    if grad_norm ** 2 <= tolerance * grad_norm_0 ** 2:
        return x_k, 'success', history

    for iteration in range(max_iter):
        d_k = -g_k
        alpha = line_search_tool.line_search(
            oracle, x_k, d_k, previous_alpha=previous_alpha
        )
        if alpha is None or not np.isfinite(alpha) or alpha < 0:
            return x_k, 'computational_error', history

        x_new = x_k + alpha * d_k
        if not np.all(np.isfinite(x_new)):
            return x_k, 'computational_error', history

        f_new_raw = oracle.func(x_new)
        f_new = _scalar_value(f_new_raw)
        g_new = _gradient_array(oracle.grad(x_new), x_new)
        if f_new is None or g_new is None:
            return x_k, 'computational_error', history

        x_k = x_new
        f_k = f_new
        g_k = g_new
        grad_norm = float(np.linalg.norm(g_k))
        _record_history(history, x_k, f_new_raw, grad_norm, start_time)
        if display:
            print('iter {}: func={:.6e}, |grad|={:.6e}, alpha={:.3e}'.format(
                iteration + 1, f_k, grad_norm, alpha
            ))

        if grad_norm ** 2 <= tolerance * grad_norm_0 ** 2:
            return x_k, 'success', history

        # Adaptive Armijo: start the next search from twice the previous step.
        previous_alpha = 2.0 * alpha

    return x_k, 'iterations_exceeded', history


def newton(oracle, x_0, tolerance=1e-5, max_iter=100,
           line_search_options=None, trace=False, display=False):
    """
    Newton's optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively. If the Hessian
        returned by the oracle is not positive-definite method stops with message="newton_direction_error"
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'newton_direction_error': in case of failure of solving linear system with Hessian matrix (e.g. non-invertible matrix).
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = newton(oracle, np.zeros(5), line_search_options={'method': 'Constant', 'c': 1.0})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    history = defaultdict(list) if trace else None
    if line_search_options is None:
        line_search_options = {}
    line_search_tool = LineSearchTool(**line_search_options)
    x_k = np.array(x_0, dtype=float, copy=True)

    start_time = datetime.now()

    f_raw = oracle.func(x_k)
    f_k = _scalar_value(f_raw)
    g_k = _gradient_array(oracle.grad(x_k), x_k)
    if f_k is None or g_k is None:
        return x_k, 'computational_error', history

    grad_norm = float(np.linalg.norm(g_k))
    grad_norm_0 = grad_norm
    _record_history(history, x_k, f_raw, grad_norm, start_time)
    if display:
        print('iter 0: func={:.6e}, |grad|={:.6e}'.format(f_k, grad_norm))

    if grad_norm ** 2 <= tolerance * grad_norm_0 ** 2:
        return x_k, 'success', history

    for iteration in range(max_iter):
        hessian = oracle.hess(x_k)
        if scipy.sparse.issparse(hessian):
            hessian = hessian.toarray()
        try:
            hessian = np.asarray(hessian, dtype=float)
        except (TypeError, ValueError):
            return x_k, 'newton_direction_error', history

        if hessian.ndim == 0:
            hessian = hessian.reshape(1, 1)
        elif hessian.ndim == 1:
            hessian = (hessian.reshape(1, 1) if hessian.size == 1
                       else np.diag(hessian))

        if not np.all(np.isfinite(hessian)):
            return x_k, 'computational_error', history
        if hessian.shape[0] != hessian.shape[1] or hessian.shape[0] != x_k.size:
            return x_k, 'newton_direction_error', history
        if not np.allclose(hessian, hessian.T, rtol=1e-8, atol=1e-10):
            return x_k, 'newton_direction_error', history

        try:
            cho = scipy.linalg.cho_factor(hessian, lower=True)
            d_k = scipy.linalg.cho_solve(cho, -g_k)
        except (LinAlgError, scipy.linalg.LinAlgError, ValueError):
            return x_k, 'newton_direction_error', history

        if not np.all(np.isfinite(d_k)):
            return x_k, 'newton_direction_error', history

        # Newton's method must always try the full step alpha = 1 first.
        alpha = line_search_tool.line_search(
            oracle, x_k, d_k, previous_alpha=1.0
        )
        if alpha is None or not np.isfinite(alpha) or alpha < 0:
            return x_k, 'computational_error', history

        x_new = x_k + alpha * d_k
        if not np.all(np.isfinite(x_new)):
            return x_k, 'computational_error', history

        f_new_raw = oracle.func(x_new)
        f_new = _scalar_value(f_new_raw)
        g_new = _gradient_array(oracle.grad(x_new), x_new)
        if f_new is None or g_new is None:
            return x_k, 'computational_error', history

        x_k = x_new
        f_k = f_new
        g_k = g_new
        grad_norm = float(np.linalg.norm(g_k))
        _record_history(history, x_k, f_new_raw, grad_norm, start_time)
        if display:
            print('iter {}: func={:.6e}, |grad|={:.6e}, alpha={:.3e}'.format(
                iteration + 1, f_k, grad_norm, alpha
            ))

        if grad_norm ** 2 <= tolerance * grad_norm_0 ** 2:
            return x_k, 'success', history

    return x_k, 'iterations_exceeded', history
