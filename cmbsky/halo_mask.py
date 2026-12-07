"""
Halo masks with a per-halo radius.

theta_200m(M, z, Omega_m, h): angular radius of R_200m (radians) for M = M_200m [M_sun].
disc_mask_healpix(nside, dec, ra, radius): boolean healpix mask (True = kept) with a disc of
    per-object radius [radians] around each (dec, ra) [radians], via healpy.query_disc.
"""
import numpy as np
from astropy.cosmology import FlatLambdaCDM


def theta_200m(M, z, Omega_m, h):
    cosmo = FlatLambdaCDM(H0=100*h, Om0=Omega_m)
    rho_m0 = 2.775e11 * h**2 * Omega_m                       # M_sun / Mpc^3, comoving
    rho_m = rho_m0 * (1 + np.asarray(z))**3                  # physical
    R_200m = (3 * np.asarray(M) / (4*np.pi * 200 * rho_m))**(1./3)   # physical Mpc
    D_A = cosmo.angular_diameter_distance(z).value           # Mpc
    return R_200m / D_A


def halo_mask_radius(M, z, Omega_m, h, theta200m_factor=1., radius_floor=0., radius_cap=None):
    """min(max(theta200m_factor * theta_200m, radius_floor), radius_cap), all in radians."""
    r = np.maximum(theta200m_factor * theta_200m(M, z, Omega_m, h), radius_floor)
    return r if radius_cap is None else np.minimum(r, radius_cap)


def disc_mask_healpix(nside, dec, ra, radius):
    """Pixels whose centres lie within radius of any (dec, ra) are masked (False)."""
    import healpy as hp
    radius = np.broadcast_to(np.asarray(radius, dtype=float), np.shape(dec))
    vec = hp.ang2vec(np.pi/2 - np.asarray(dec), np.asarray(ra))
    keep = np.ones(12*nside**2, dtype=bool)
    for v, r in zip(vec, radius):
        keep[hp.query_disc(nside, v, r)] = False
    return keep
