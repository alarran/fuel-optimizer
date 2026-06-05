# -*- coding: utf-8 -*-
"""
Simplified Polyfix from James code
@author: Ana
"""

import numpy as np

def polyfix_ana(x, y, n, xfix=None, yfix=None, xder=None, dydx=None):
    """
    Fit a polynomial of degree `n` to data (x, y) with constraints on 
    specified values and derivatives.

    Parameters:
    - x: array-like, x data
    - y: array-like, y data
    - n: int, degree of the polynomial
    - xfix, yfix: arrays, points where polynomial must pass through (optional)
    - xder, dydx: arrays, points and slopes for derivative constraints (optional)

    Returns:
    - p: array, polynomial coefficients (highest degree first)
    """
    x, y = np.asarray(x), np.asarray(y)
    
    # Prepare constraints
    if xfix is not None and yfix is not None:
        xfix, yfix = np.asarray(xfix), np.asarray(yfix)
    else:
        xfix, yfix = np.array([]), np.array([])
    
    if xder is not None and dydx is not None:
        xder, dydx = np.asarray(xder), np.asarray(dydx)
    else:
        xder, dydx = np.array([]), np.array([])
    
    # Total constraints
    nspec = len(xfix) + len(xder)
    
    if nspec > n + 1:
        raise ValueError("Polynomial degree too low to satisfy all constraints")
    
    # Create constraint matrix A and vector b
    A = np.zeros((nspec, n + 1))
    b = np.zeros(nspec)
    
    # Constraints for specific values
    for i, (xf, yf) in enumerate(zip(xfix, yfix)):
        A[i, :] = xf ** np.arange(n, -1, -1)
        b[i] = yf
    
    # Constraints for derivatives
    for i, (xd, d) in enumerate(zip(xder, dydx), start=len(xfix)):
        A[i, :-1] = (n - np.arange(n)) * xd ** np.arange(n - 1, -1, -1)
        b[i] = d
    
    # Solve for constrained polynomial
    constrained_solution = np.linalg.lstsq(A, b, rcond=None)[0]
    
    # Subtract constraints and fit remaining degrees of freedom
    Vandermonde = np.vander(x, n + 1)
    residual = y - Vandermonde @ constrained_solution
    null_space = np.linalg.qr(A.T, mode='complete')[0][:, nspec:]
    least_squares_fit = null_space @ np.linalg.lstsq(Vandermonde @ null_space, residual, rcond=None)[0]
    
    # Combine solutions
    p = constrained_solution + least_squares_fit
    
    return p

