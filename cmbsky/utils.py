import os
import errno
import yaml
import falafel.utils as futils
import pkg_resources
import healpy as hp
import numpy as np
#defaults_file = pkg_resources.resource_stream(
#    "cmbsky", "defaults.yaml")
defaults_file = os.path.join(os.path.dirname(__file__), "defaults.yaml")
with open(defaults_file,'rb') as f:
    DEFAULTS=yaml.safe_load(f)

class ClBinner(object):
    def __init__(self, lmin=10, lmax=300, nbin=20):
        self.lmin=lmin
        self.lmax=lmax
        self.nbin=nbin
        self.bin_lims = np.ceil(np.linspace(
            self.lmin, self.lmax+1, self.nbin+1
        )).astype(int)
        self.deltal = np.diff(self.bin_lims)
        self.bin_mids = 0.5*(self.bin_lims[:-1]
                             +self.bin_lims[1:])
        
    def __call__(self, cl):
        L = np.arange(len(cl)).astype(int)
        w = 2*L+1
        cl_binned = np.zeros(self.nbin)
        for i in range(self.nbin):
            use = (L>=self.bin_lims[i])*(L<self.bin_lims[i+1])
            cl_binned[i] = np.average(cl[use], weights=w[use])
        return cl_binned

    def bin_errorbars(self, sigmas):
        #Var(binned_cl) = \sum_{L1 < L < L2} w_L^2 sigma_L^2 / (\sum_{L1 < L < L2} w_L^2)
        L = np.arange(len(sigmas)).astype(int)
        var_binned_cl = np.zeros(self.nbin)
        w = 2*L+1
        for i in range(self.nbin):
            use = (L>=self.bin_lims[i])*(L<self.bin_lims[i+1])
            var_binned_cl[i] = (w[use]**2 * sigmas[use]**2).sum() / ((w[use]).sum())**2
        return np.sqrt(var_binned_cl)
            
            
def get_disable_mpi():
    try:
        disable_mpi_env = os.environ['DISABLE_MPI']
        disable_mpi = True if disable_mpi_env.lower().strip() == "true" else False
    except:
        disable_mpi = False
    return disable_mpi

def safe_mkdir(d):
    try:
        os.makedirs(d)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise(e)

config = futils.config
def get_cmb_alm_unlensed(i,iset,path=config['signal_path']):
    sstr = str(iset).zfill(2)
    istr = str(i).zfill(5)
    fname = path + "fullskyUnlensedCMB_alm_set%s_%s.fits" % (sstr,istr)
    return hp.read_alm(fname,hdu=(1,2,3))

def get_cmb_seeds(args):
    #sort out cmb seeds
    if args.cmb_seed_start is not None:
        assert args.cmb_seed_end is not None
        args.cmb_seeds = list(range(
            args.cmb_seed_start, args.cmb_seed_end+1
            ))
    return args.cmb_seeds
