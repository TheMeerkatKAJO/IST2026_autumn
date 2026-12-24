import numpy as np
import scipy
import scipy.sparse
from scipy.special import expit


class BaseSmoothOracle(object):
    """
    Base class for implementation of oracles.
    """
    def func(self, x):
        """
        Computes the value of function at point x.
        """
        raise NotImplementedError('Func oracle is not implemented.')

    def grad(self, x):
        """
        Computes the gradient at point x.
        """
        raise NotImplementedError('Grad oracle is not implemented.')
    
    def hess(self, x):
        """
        Computes the Hessian matrix at point x.
        """
        raise NotImplementedError('Hessian oracle is not implemented.')
    
    def func_directional(self, x, d, alpha):
        """
        Computes phi(alpha) = f(x + alpha*d).
        """
        return np.squeeze(self.func(x + alpha * d))

    def grad_directional(self, x, d, alpha):
        """
        Computes phi'(alpha) = (f(x + alpha*d))'_{alpha}
        """
        return np.squeeze(self.grad(x + alpha * d).dot(d))


class QuadraticOracle(BaseSmoothOracle):
    """
    Oracle for quadratic function:
       func(x) = 1/2 x^TAx - b^Tx.
    """

    def __init__(self, A, b):
        if not scipy.sparse.isspmatrix_dia(A) and not np.allclose(A, A.T):
            raise ValueError('A should be a symmetric matrix.')
        self.A = A
        self.b = b

    def func(self, x):
        return 0.5 * np.dot(self.A.dot(x), x) - self.b.dot(x)

    def grad(self, x):
        return self.A.dot(x) - self.b

    def hess(self, x):
        return self.A 


class LogRegL2Oracle(BaseSmoothOracle):
    """
    Oracle for logistic regression with l2 regularization:
         func(x) = 1/m sum_i log(1 + exp(-b_i * a_i^T x)) + regcoef / 2 ||x||_2^2.

    Parameters
    ----------
        A : np.array or scipy.sparse.csr_matrix of shape (m, n)
            Feature matrix (training sample).
        b : np.array of shape (m,)
            Labels vector with values in {-1, 1}.
        regcoef : float
            Regularization coefficient.
    """
    def __init__(self, A, b, regcoef):
        self.A = A
        self.b = b
        self.regcoef = regcoef
        self._m = A.shape[0]

    def func(self, x):
        x = np.asarray(x, dtype=float)
        z = self.b * self.A.dot(x)
        loss = np.mean(np.logaddexp(0.0, -z))
        return float(loss + 0.5 * self.regcoef * np.dot(x, x))

    def grad(self, x):
        x = np.asarray(x, dtype=float)
        z = self.b * self.A.dot(x)
        weights = self.b * expit(-z)
        gradient = -self.A.T.dot(weights) / self._m + self.regcoef * x
        return np.asarray(gradient, dtype=float)

    def hess(self, x):
        x = np.asarray(x, dtype=float)
        z = self.b * self.A.dot(x)
        sigmoid = expit(-z)
        weights = sigmoid * (1.0 - sigmoid)

        if scipy.sparse.issparse(self.A):
            weighted_A = self.A.multiply(weights[:, None])
            hessian = (self.A.T.dot(weighted_A)).toarray()
        else:
            hessian = self.A.T.dot(self.A * weights[:, None])

        n_features = self.A.shape[1]
        hessian = np.asarray(hessian, dtype=float) / self._m
        return hessian + self.regcoef * np.eye(n_features)


def grad_finite_diff(func, x, eps=1e-8):
    """
    Returns approximation of the gradient using finite differences:
        result_i := (f(x + eps * e_i) - f(x)) / eps,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=float)
    f_0 = float(np.asarray(func(x)).item())
    gradient = np.zeros_like(x, dtype=float)

    for i in range(x.size):
        x_step = x.copy()
        x_step.flat[i] += eps
        f_step = float(np.asarray(func(x_step)).item())
        gradient.flat[i] = (f_step - f_0) / eps

    return gradient


def hess_finite_diff(func, x, eps=1e-5):
    """
    Returns approximation of the Hessian using finite differences:
        result_{ij} := (f(x + eps * e_i + eps * e_j)
                               - f(x + eps * e_i) 
                               - f(x + eps * e_j)
                               + f(x)) / eps^2,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    f_0 = float(np.asarray(func(x)).item())
    f_i = np.empty(n, dtype=float)

    for i in range(n):
        x_step = x.copy()
        x_step.flat[i] += eps
        f_i[i] = float(np.asarray(func(x_step)).item())

    hessian = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            x_step = x.copy()
            x_step.flat[i] += eps
            x_step.flat[j] += eps
            f_ij = float(np.asarray(func(x_step)).item())
            hessian[i, j] = (f_ij - f_i[i] - f_i[j] + f_0) / (eps ** 2)

    return hessian
