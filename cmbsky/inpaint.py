"""
Fill masked pixels ("holes") in a map.

fill_holes(m, keep, method, neighbours=...) is pixelization-agnostic: the only
geometry-specific input is a neighbours function, e.g. healpix_neighbours(nside).

method="mean":    holes take the mean of the kept pixels (the old cmbsky behaviour).
method="laplace": holes solve the discrete Laplace equation (each hole pixel equals
                  the average of its neighbours) with the kept pixels as fixed boundary
                  values. This is what repeated smoothing ("diffusion") converges to.
Both are linear in m and leave kept pixels unchanged. The Laplace fill is linear to
the conjugate-gradient tolerance tol.

Healpix-only alternative (about 8x faster than laplace on the websky 2e14 halo mask,
rms error in the holes 0.33 vs 0.29 of the map rms for a CMB-like map):
fill_holes_smooth_healpix: each hole pixel takes smooth(m*keep)/smooth(keep) with a
    Gaussian of fwhm_arcmin (doubling fwhm where smooth(keep) < min_weight).
"""
import numpy as np
import healpy as hp
import scipy.sparse as sp
from scipy.sparse.linalg import cg


def healpix_neighbours(nside, nest=False):
    """Return f(pix) -> (8, len(pix)) int array of neighbouring healpix pixels; -1 if none."""
    return lambda pix: hp.get_all_neighbours(nside, pix, nest=nest)


def fill_holes(m, keep, method="laplace", neighbours=None, tol=1.e-10, maxiter=10000,
               return_info=False):
    """
    m : 1d array (a healpix map, or a flattened 2d map)
    keep : bool array like m; True = kept pixel, False = hole to fill
    neighbours : function pix -> (k, len(pix)) neighbour indices (-1 = none). Laplace only.
    tol : relative residual tolerance of the conjugate-gradient solve. Laplace only.
    """
    m = np.asarray(m); keep = np.asarray(keep, dtype=bool)
    out = m.copy()
    hole = np.flatnonzero(~keep)
    info = {"n_hole": len(hole), "method": method}
    if len(hole) == 0:
        return (out, info) if return_info else out
    if method == "mean":
        out[hole] = m[keep].mean()
    elif method == "laplace":
        out[hole] = _laplace_solve(m, keep, hole, neighbours, tol, maxiter, info)
    else:
        raise ValueError("method must be 'mean' or 'laplace', got %r" % method)
    return (out, info) if return_info else out


def _laplace_solve(m, keep, hole, neighbours, tol, maxiter, info):
    n = len(hole)
    idx = np.full(m.size, -1, dtype=np.int64); idx[hole] = np.arange(n)
    nb = np.asarray(neighbours(hole))                       # (k, n)
    row = np.broadcast_to(np.arange(n), nb.shape)
    valid = nb >= 0
    nb_hole = valid & ~keep[np.where(valid, nb, 0)]         # neighbour is also a hole
    nb_kept = valid & ~nb_hole
    # Hole-hole links, symmetrised so the system matrix is symmetric positive definite.
    W = sp.coo_matrix((np.ones(nb_hole.sum()), (row[nb_hole], idx[nb[nb_hole]])), shape=(n, n)).tocsr()
    W = ((W + W.T) > 0).astype(np.float64)
    deg = np.asarray(W.sum(axis=1)).ravel() + nb_kept.sum(axis=0)
    # A x = b with A = diag(deg) - W, b = sum of kept-neighbour values.
    A = (sp.diags(deg) - W).tocsr()
    b = np.where(nb_kept, m[np.where(nb_kept, nb, 0)], 0.).sum(axis=0)
    if np.any(nb_kept.sum(axis=0) + np.asarray(W.sum(axis=1)).ravel() == 0):
        raise ValueError("a hole pixel has no neighbours")
    x0 = np.full(n, m[keep].mean())
    niter = [0]
    def cb(_): niter[0] += 1
    x, flag = cg(A, b, x0=x0, rtol=tol, maxiter=maxiter, M=sp.diags(1. / deg), callback=cb)
    if flag != 0:
        raise RuntimeError("cg did not converge (flag %d, %d iterations)" % (flag, niter[0]))
    info.update(cg_iterations=niter[0], tol=tol,
                rel_residual=float(np.linalg.norm(A @ x - b) / np.linalg.norm(b)))
    return x


def fill_holes_smooth_healpix(m, keep, fwhm_arcmin, lmax=None, min_weight=0.05):
    """Hole pixels take smooth(m*keep)/smooth(keep); fwhm doubled where smooth(keep) < min_weight."""
    m = np.asarray(m, dtype=np.float64); keep = np.asarray(keep, dtype=bool)
    nside = hp.npix2nside(m.size); lmax = 3*nside - 1 if lmax is None else lmax
    out = m.copy(); todo = np.flatnonzero(~keep); fwhm = fwhm_arcmin
    alm_num = hp.map2alm(np.where(keep, m, 0.), lmax=lmax, iter=0)
    alm_den = hp.map2alm(keep.astype(np.float64), lmax=lmax, iter=0)
    while len(todo):
        bl = hp.gauss_beam(np.radians(fwhm/60.), lmax=lmax)
        num = hp.alm2map(hp.almxfl(alm_num, bl), nside)[todo]
        den = hp.alm2map(hp.almxfl(alm_den, bl), nside)[todo]
        ok = den >= min_weight
        out[todo[ok]] = num[ok] / den[ok]
        todo = todo[~ok]; fwhm *= 2
    return out
