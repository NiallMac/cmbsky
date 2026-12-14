from __future__ import print_function
import os,sys
from os.path import join as opj
import numpy as np
import healpy as hp
from pixell import curvedsky
from orphics import maps,io,cosmology,stats,pixcov
from pixell import enmap, curvedsky, utils, enplot, lensing, reproject
from falafel import utils as futils
from falafel.utils import change_alm_lmax
import astropy.io.fits as afits
import h5py
from astropy.cosmology import FlatLambdaCDM, z_at_value
from .halo_mask import halo_mask_radius as get_halo_mask_radii, disc_mask_healpix
from .inpaint import fill_holes, fill_holes_smooth_healpix, healpix_neighbours
from astropy import units as u
from astropy.coordinates import SkyCoord
import astropy.units as units

CONVERSION_FACTORS = {"CIB" : 
                      {"0093" : 4.6831e3, "0100" : 4.1877e3, "0145" : 2.6320e3, "0217": 2.06767e3, "0225" : 2.0716e3, "0353" : 3.3710e3, "0545" : 1.7508e4},
                      "Y" : 
                      {"0093" : -4.2840e6, "0100": -4.1103e6, "0145" : -2.8355e6, "0217" : -2.1188e4, "0353" : 6.1071e6, "0545" : 1.5257e7},
}

h=6.62607004e-34
c=2.99792458e8
kb = 1.38064852e-23
T_cmb=2.7255


CHANNEL_DICT = {"websky" : {"f090" : "0093",
                         "f150" : "0145"}
            }

def y_to_deltaToverT(freq_Ghz):
    x = float(freq_Ghz)/56.8
    return T_cmb * (x * (np.exp(x)+1)/(np.exp(x)-1) - 4) * 1e6
    
def response_fnc_tsz(qid,lmax=None):
    return y_to_deltaToverT(float(qid))/y_to_deltaToverT(145.)


def cib_sed(freq, lmax=None, beta=1.2, T_cib=24.):
    freq = float(freq)*1.e9
    x = h*freq / kb / T_cmb
    #print(x)
    dBdT = 2*h * freq**3 * x * np.exp(x) / c**2 / T_cmb / (np.exp(x)-1)**2
    #print(dBdT)
    x_cib = h*freq / kb / T_cib
    #print(x_cib)
    return freq**(3+beta) / (np.exp(x_cib) - 1) / dBdT

def response_fnc_cib(qid, lmax=None):
    return cib_sed(qid)/cib_sed(145.)



def get_cib_conversion_factor(freq, T_cmb=2.7255):
    #get factor for converting delta flux density in MJy
    #to delta T in CMB units
    freq = float(freq)
    x = freq / 56.8
    return (1.05e3 * (np.exp(x)-1)**2 *
            np.exp(-x) * (freq / 100)**-4)

def flux_density_to_temp(freq):
    #get factor for converting delta flux density in MJy/sr
    #to delta T in CMB units
    freq = float(freq)
    x = freq / 56.8
    return (1.05e3 * (np.exp(x)-1)**2 *
            np.exp(-x) * (freq / 100)**-4)

#from orphics.maps
def get_psizemap(shape,wcs):
    """
    Return map of pixel areas in radians for a cylindrical map.
    Contrast with enmap.pixsizemap which is not specific to cylindrical
    maps but is not accurate near the poles at the time of this writing.
    """
    dra, ddec = wcs.wcs.cdelt*utils.degree
    dec = enmap.posmap([shape[-2],1],wcs)[0,:,0]
    area = np.abs(dra*(np.sin(np.minimum(np.pi/2.,dec+ddec/2))-np.sin(np.maximum(-np.pi/2.,dec-ddec/2))))
    Nx = shape[-1]
    return enmap.ndmap(area[...,None].repeat(Nx,axis=-1),wcs)

#from orphics.maps
def get_ivar(shape,wcs,noise_muK_arcmin):
    ipsizemap = get_psizemap(shape,wcs)
    pmap = ipsizemap*((180.*60./np.pi)**2.)
    return pmap/noise_muK_arcmin**2.

def sim_noise_map(shape, wcs, noise_sigma_arcmin2=None, ivar_map=None, lknee=None, alpha=-3, lmin=100, lmax=20000,
                  seed = None, mask=None):
    
    rng = np.random.default_rng(seed)

    if ivar_map is None:
        ivar_map = get_ivar(shape, wcs, noise_sigma_arcmin2)
        valid_ivar = None
    else:
        ivar_nonzero = ivar_map>0.
        ivar_median = np.median(ivar_map[ivar_nonzero])
        valid_ivar = ivar_nonzero * (ivar_map>ivar_median/1.e9)

    if lknee is None:
        #just draw noise from ivar_map 
        if valid_ivar is not None:
            noise_map = rng.standard_normal(shape)[valid_ivar] / np.sqrt(ivar_map[valid_ivar])
        else:
            noise_map = rng.standard_normal(shape) / np.sqrt(ivar_map)

    else:
        def _mod_noise_map(ivar, Nl):
            map1 = enmap.rand_gauss(ivar.shape, ivar.wcs)
            lmax = len(Nl)-1
            ainfo = curvedsky.alm_info(lmax)
            alm = curvedsky.map2alm(map1, ainfo=ainfo)
            map2 = curvedsky.alm2map(alm, np.zeros_like(map1))
            map1 -= map2
            ainfo.lmul(alm, Nl**0.5, alm)
            map2 = curvedsky.alm2map(alm, np.zeros_like(map1))
            map1 += map2
            map1 *= ivar**-0.5
            #ivar_nonzero = ivar>0.
            #ivar_median = np.median(ivar[ivar_nonzero])
            #valid_ivar = ivar_nonzero*(ivar>ivar_median/1.e9)
            #map1[~(valid_ivar)] = 0.
            return map1
        
        assert np.all(np.isfinite(ivar_map))
        ells = np.arange(lmax+1)
        Nl_atm = (lknee/ells)**-alpha + 1
        Nl_atm[~np.isfinite(Nl_atm)] = 0.
        if lmin is not None: 
            Nl_atm[ells<lmin] = 0.
        assert np.all(np.isfinite(Nl_atm))
        noise_map = _mod_noise_map(ivar_map, Nl_atm)
        if valid_ivar is not None:
            noise_map[~(valid_ivar)] = 0.
        assert np.all(np.isfinite(noise_map))
        
    if mask is not None:
        noise_map *= mask
    assert np.all(np.isfinite(noise_map))
    return noise_map, ivar_map

class CMBSky(object):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.halodata = None
        self.channel_dict = {}

    def get_cmb1_alms(self, cmb_seed, sim_name, lmax):
        f = opj(self.data_dir,
                "T0alm_cmb%d_%s_lmax%d.fits"%(cmb_seed, sim_name, lmax)
                )
        return hp.fitsfunc.read_alm(f)
        
    def get_nemo_source_mask(
            self, nemo_file, mask_radius,
            snr_min=None, rot=None,
            lowz_template_labels=[
                "Arnaud_M1e14_z0p2","Arnaud_M2e14_z0p2","Arnaud_M4e14_z0p2","Arnaud_M8e14_z0p2"],
            lowz_mask_radius=None, true_zmax=None,
            hack_dr6_large_mask_numbers=False):
        """
        rot: list of 3 floats
            If we're producing a rotated sky,
            the nemo catalog provided here is 
            presumnably in that rotated coordinated
            system. Here though, we're still working 
            in the original coordinate system, so we'll
            apply the inverse rotation to the nemo catalog
            to mask the map.
        """
        nemo_data = afits.open(nemo_file)[1].data

        #cut on snr
        if snr_min is not None:
            use = nemo_data['SNR']>=snr_min
            nemo_data = nemo_data[use]
            print("masking %d snr>%.2f nemo sources from catalog %s"%(len(nemo_data), snr_min, nemo_file))
        else:
            print("masking %d nemo sources from catalog %s"%(len(nemo_data), nemo_file))
        
        ra_deg, dec_deg = nemo_data['RADeg'], nemo_data['decDeg']
        dec,ra = np.radians(dec_deg),np.radians(ra_deg)

        #If we are generating a rotated sky, we assume
        #that the nemo catalog provided is in that rotated frame.
        #Here though, we are working in the original frame, so
        #we need apply the inverse rotation to the nemo catalog
        if rot is not None:
            print("applying inverse rotation to nemo catalog coordinates")
            r = hp.rotator.Rotator(rot=rot, deg=False)
            theta,phi = np.pi/2 - dec, ra
            theta_rot, phi_rot = r(theta, phi, inv=True)
            dec, ra = np.pi/2 - theta_rot, phi_rot

        r = mask_radius*utils.arcmin

        srcs = np.array([dec, ra])
        mask = (enmap.distance_from_healpix(
            self.nside, srcs, rmax=r) >= r)
        print("nemo masking %d/%d pixels (f_sky = %.2f) in fgs"%(
            (~mask).sum(),len(mask),
            float((~mask).sum())/len(mask)))

        if lowz_mask_radius is not None:
            #get low z sources
            is_lowz = np.zeros(len(nemo_data), dtype=bool)
            if hack_dr6_large_mask_numbers:
                print("hacking dr6 large mask numbers")
                #mask 40 brightest z<0.1 clusters
                #mask 435-40 random z=0.2 template candidates
                #match to halo catalog
                #self.load_halo_catalog(zmax=true_zmax)
                halodata = self.halodata
                halodata_use = self.halodata[self.halodata['redshift'] < true_zmax]
                cat_halo = SkyCoord(ra=halodata_use["ra"]*u.degree, 
                                        dec=halodata_use["dec"]*u.degree)
                cat_nemo = SkyCoord(ra=nemo_data['RADeg']*u.degree, 
                                     dec=nemo_data['decDeg']*u.degree)
                halo_ind, d2d, _ = cat_nemo.match_to_catalog_sky(cat_halo)
                sepmax=2.5/60 * u.degree # 2.5 arcmin
                has_match = d2d <= sepmax
                print("%d/%d nemo clusters have match to z<0.1 halos"%(
                    has_match.sum(), len(has_match)))
                is_lowz = has_match
                nemo_snr = nemo_data['SNR']
                
                #just keep 40 brightest of these
                snr_thresh = -np.sort(-nemo_snr[is_lowz])[40]
                is_lowz *= nemo_snr>snr_thresh
                print("selected %d brightest lowz clusters"%is_lowz.sum())
                print("snrs",nemo_snr[is_lowz])

                #also keep 395 z=0.2 template candidates
                is_lowz_template = np.zeros(len(nemo_data), dtype=bool)
                for template in lowz_template_labels:
                    is_lowz_template[np.where(nemo_data["template"] == template)[0]] = True
                #remove confirmed 40
                is_lowz_template[is_lowz] = False
                #randomly choose 395 remaining ones
                is_lowz_template_inds, = np.where(is_lowz_template)
                is_lowz_template_inds_choose = np.random.choice(is_lowz_template_inds, 395,
                                                                replace=False)
                is_lowz[is_lowz_template_inds_choose] = True
                print("%d lowz after random templates step"%is_lowz.sum())
                
            elif true_zmax is not None:
                #match to halo catalog
                halodata = self.halodata
                halodata_use = self.halodata[self.halodata['redshift'] < true_zmax]
                cat_halo = SkyCoord(ra=halodata_use["ra"]*u.degree, 
                                        dec=halodata_use["dec"]*u.degree)
                cat_nemo = SkyCoord(ra=nemo_data['RADeg']*u.degree, 
                                     dec=nemo_data['decDeg']*u.degree)
                halo_ind, d2d, _ = cat_nemo.match_to_catalog_sky(cat_halo)
                sepmax=2.5/60 * u.degree # 2.5 arcmin
                has_match = d2d <= sepmax
                print("%d/%d nemo clusters have match to z<0.1 halos"%(
                    has_match.sum(), len(has_match)))
                is_lowz = has_match

            else:
                for template in lowz_template_labels:
                    is_lowz[np.where(nemo_data["template"] == template)[0]] = True
            print("masking %d low z clusters with radius %.2f arcmin"%(is_lowz.sum(), lowz_mask_radius))
            lowz_srcs = np.array([dec[is_lowz], ra[is_lowz]])
            r_lowz = lowz_mask_radius * utils.arcmin
            lowz_mask = (enmap.distance_from_healpix(
                self.nside, lowz_srcs, rmax=r_lowz) >= r_lowz)
            print("low-z nemo masking %d/%d pixels (f_sky = %.2f) in fgs"%(
                (~lowz_mask).sum(),len(lowz_mask),
                float((~lowz_mask).sum())/len(lowz_mask)))
            mask *= lowz_mask
        
        return mask

    def get_flux_mask(self, flux_density_map, flux_cut):
        """
        Provide flux_density_map in MJy/sr, and 
        make a mask based on a maximimum flux of flux_cut
        in mJy
        """
        flux_map_mJy = flux_density_map * 1.e9 * hp.nside2pixarea(self.nside)
        mask = flux_map_mJy < flux_cut
        n = len(mask)
        print("flux cut masks %d/%d pixels (=f_sky %.2e)"%(
            n-mask.sum(), n, float(n-mask.sum())/n
        ))
        return mask

    def get_radio_ps_flux_mask(self, freq_label, flux_cut):
        """
        Get flux mask for radio point-sources
        """
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        print("getting radio ps mask")
        ps_temp = self.get_radio_ps_temp(freq)
        ps_flux_density = ps_temp / flux_density_to_temp(float(freq))
        ps_flux_mask = self.get_flux_mask(
            ps_flux_density, flux_cut)
        return ps_flux_mask
    
    def get_source_mask(self, flux_cuts, flux_cut_freqs, cib=True, radiops=True):
        """
        Boolean healpix mask (True = kept) removing pixels where the CIB (if cib) or
        radio point-source (if radiops) flux exceeds flux_cuts[i] [mJy] at flux_cut_freqs[i],
        for every i (a pixel is masked if it is above the cut at any listed frequency).
        A cut of None is skipped.
        """
        keep = np.ones(hp.nside2npix(self.nside), dtype=bool)
        for cut, cut_freq in zip(flux_cuts, flux_cut_freqs):
            if cut is None:
                continue
            if cib:
                keep &= self.get_cib_flux_mask(cut_freq, cut)
            if radiops:
                keep &= self.get_radio_ps_flux_mask(cut_freq, cut)
        print("source mask: %d pixels masked" % (~keep).sum())
        return keep

    def get_fg_mask(self, halo_mask_fgs=False, mmin=None, zmax=4.,
                    halo_mask_radius=10., halo_radius_mode="fixed",
                    halo_theta200m_factor=1., halo_radius_floor=0.,
                    halo_radius_cap=None,
                    cib_flux_cut=None, flux_cut_freq=None,
                    radiops_flux_cut=None, nemo_mask_fgs=False,
                    nemo_catalog=None, nemo_snr_min=None,
                    nemo_mask_radius=None, nemo_lowz_mask_radius=None,
                    rot=None, true_zmax=None,
                    hack_dr6_large_mask_numbers=False
                 ):
        """
        Somewhat confusing uberfunction for getting 
        a mask with various different constraints
        """
        print("halo_mask_fgs:",halo_mask_fgs)
        print("cib_flux_cut:",cib_flux_cut)
        print("radiops_flux_cut:",radiops_flux_cut)
        fg_mask = np.ones(hp.nside2npix(self.nside),
                          dtype=bool)

        if halo_mask_fgs:
            if halo_radius_mode == "fixed":
                halo_mask = self.get_halo_mask(
                    mmin, halo_mask_radius,
                    zmax=zmax
                    )
            else:
                halo_mask = self.get_halo_mask(
                    mmin, halo_mask_radius, zmax=zmax,
                    radius_mode=halo_radius_mode,
                    theta200m_factor=halo_theta200m_factor,
                    radius_floor=halo_radius_floor,
                    radius_cap=halo_radius_cap)
            fg_mask *= halo_mask

        if cib_flux_cut is not None:
            if isinstance(cib_flux_cut, list):
                assert isinstance(flux_cut_freq, list)
                total_cib_flux_mask = np.ones_like(fg_mask)
                for cut, cut_freq in zip(cib_flux_cut, flux_cut_freq):
                    if cut is None:
                        print("no cib flux cut applied at %s GHz"%cut_freq)
                        continue
                    print("masking cib flux>%f at %s GHz"%(
                        cut, cut_freq))
                    cib_flux_mask = self.get_cib_flux_mask(
                        cut_freq, cut)
                    total_cib_flux_mask *= cib_flux_mask
                n = len(total_cib_flux_mask)
                print("total cib mask masks %d/%d pixels (=f_sky %.2e)"%(
                    n-total_cib_flux_mask.sum(),
                    n, float(n-total_cib_flux_mask.sum())/n
                ))
                fg_mask *= total_cib_flux_mask
            else:
                print("masking cib flux>%f at %s GHz"%(
                        cib_flux_cut, flux_cut_freq))
                cib_flux_mask = self.get_cib_flux_mask(
                    flux_cut_freq, cib_flux_cut)
                fg_mask *= cib_flux_mask
            
        if radiops_flux_cut is not None:
            if isinstance(radiops_flux_cut, list):
                assert isinstance(flux_cut_freq, list)
                total_radiops_flux_mask = np.ones_like(fg_mask)
                for cut, cut_freq in zip(radiops_flux_cut,
                                flux_cut_freq):
                    if cut is None:
                        print("no radio point-source flux cut applied at %s GHz"%cut_freq)
                        continue
                    print("masking radio ps flux>%f at %s GHz"%(
                        cut, cut_freq))
                    ps_flux_mask = self.get_radio_ps_flux_mask(
                        cut_freq, cut)
                    total_radiops_flux_mask *= ps_flux_mask
                n = len(total_radiops_flux_mask)
                print("total radio ps mask masks %d/%d pixels (=f_sky %.2e)"%(
                    n-total_radiops_flux_mask.sum(),
                    n, float(n-total_radiops_flux_mask.sum())/n
                ))
                fg_mask *= total_radiops_flux_mask
            else:
                print("masking radio ps flux>%f at %s GHz"%(
                        radiops_flux_cut, flux_cut_freq))
                ps_flux_mask = self.get_radio_ps_flux_mask(
                    flux_cut_freq, radiops_flux_cut)
                fg_mask *= ps_flux_mask
                                         
        if nemo_mask_fgs:
            if not isinstance(nemo_catalog, list):
                nemo_catalog = [nemo_catalog]
                assert not isinstance(nemo_snr_min, list)
                assert not isinstance(nemo_mask_radius, list)
                nemo_snr_min = [nemo_snr_min]
                nemo_mask_radius = [nemo_mask_radius]
            else:
                assert isinstance(nemo_snr_min, list)
                assert isinstance(nemo_mask_radius, list)
            for cat, snr, rad in zip(nemo_catalog, nemo_snr_min, nemo_mask_radius):
                nemo_mask = self.get_nemo_source_mask(
                    cat, rad,
                    snr_min=snr,
                    rot=rot, lowz_mask_radius=nemo_lowz_mask_radius,
                    true_zmax=true_zmax,
                    hack_dr6_large_mask_numbers=hack_dr6_large_mask_numbers)
                fg_mask *= nemo_mask
                    
            
        n = len(fg_mask)
        print("in total masks %d/%d pixels (=f_sky %.2e)"%(
            n-fg_mask.sum(), n, float(n-fg_mask.sum())/n
        ))
        return fg_mask                 

    def get_rksz_temp(self):
        return hp.read_map(
            opj(self.data_dir,
                "4e3_2048_50_50_ksz.fits"
                ))

    def get_sky_car(self, freq_label, cmb=True, cib=False, tsz=False,
                ksz=False, rksz=False, radiops=False, allfg=False,
                cmb_unlensed_alms=None,
                cmb_alms=None, lmax=10000,
                fg_mask_hpix=None, mean_fill_fgs=True, dg_fill_fgs=False,
                fg_model_map=None, bl=None,
                survey_mask=None, mask_beamed_map=True,
                source_flux_cut=None, flux_cut_freq=None, shape=None,
                    wcs=None
                ):
        """
        The simulations tend to be stored in healpix
        Of course...we could convert them to car, maybe that's 
        easiest? But for now...
        """
        outputs = {}
        if survey_mask is not None:
            assert shape is None
            assert wcs is None
            shape, wcs = survey_mask.shape, survey_mask.wcs

            #also calculate w factors
            outputs["w1"] = maps.wfactor(1,survey_mask)
            outputs["w2"] = maps.wfactor(2,survey_mask)
            outputs["w4"] = maps.wfactor(4,survey_mask)
            
        else:
            outputs["w1"] = 1.
            outputs["w2"] = 1.
            outputs["w4"] = 1.
            
        pixsizemap = enmap.pixsizemap(shape, wcs)

        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
            
        if flux_cut_freq is None:
            flux_cut_freq=freq
            
        fg_map_hpix = np.zeros(hp.nside2npix(self.nside))
        has_fgs = False

        source_flux_cut_mask = np.ones_like(fg_map_hpix, dtype=bool)

        if source_flux_cut is not None:
            if not isinstance(source_flux_cut, list):
                source_flux_cut = [source_flux_cut]
        if flux_cut_freq is not None:
            if not isinstance(flux_cut_freq, list):
                flux_cut_freq = [flux_cut_freq]
        
        if allfg:
            print("doing allfg")
            allfg_temp = self.get_allfg_temp(freq)
            if source_flux_cut is not None:
                for flux_cut,cut_freq in zip(source_flux_cut, flux_cut_freq):
                    if flux_cut is not None:
                        print("cutting allfg flux > %.2f mJY at %s GHz"%(flux_cut, cut_freq))
                        flux_density_MJy = self.get_allfg_temp(cut_freq) / get_cib_conversion_factor(cut_freq)
                        source_flux_cut_mask *= self.get_flux_mask(
                        flux_density_MJy, flux_cut)
                    else:
                        print("no source flux cut for freq %s"%cut_freq)
                #allfg_temp[~flux_mask] = (allfg_temp[flux_mask]).mean()
            fg_map_hpix += allfg_temp
            has_fgs = True
            
        if cib:
            cib_temp = self.get_cib_temp(freq)
            if source_flux_cut is not None:
                for flux_cut, cut_freq in zip(source_flux_cut, flux_cut_freq):
                    if flux_cut is not None:
                        print(flux_cut, cut_freq)
                        print("cutting cib flux > %.2f mJY at %s GHz"%(flux_cut, cut_freq))
                        source_flux_cut_mask *= self.get_cib_flux_mask(cut_freq, flux_cut)
                    else:
                        print("no source flux cut for freq %s"%cut_freq)
                #cib_temp[~cib_flux_mask] = (cib_temp[cib_flux_mask]).mean()
            fg_map_hpix += cib_temp
            has_fgs = True

        if radiops:
            ps_temp = self.get_radio_ps_temp(freq)
            if source_flux_cut is not None:
                for flux_cut,cut_freq in zip(source_flux_cut, flux_cut_freq):
                    if flux_cut is not None:
                        print("cutting radio source flux > %.2f mJY at %s GHz"%(flux_cut, cut_freq))
                        source_flux_cut_mask *= self.get_radio_ps_flux_mask(cut_freq, flux_cut)
                    else:
                        print("no source flux cut for freq %s"%cut_freq)
                #ps_temp *= ps_flux_mask
            fg_map_hpix += ps_temp
            has_fgs = True

        if dg_fill_fgs:
            fg_map_hpix_masked = fg_map_hpix * source_flux_cut_mask
            fg_map_hpix[~source_flux_cut_mask] = hp.ud_grade(
                (hp.ud_grade(fg_map_hpix_masked, 512)), self.nside)[~source_flux_cut_mask]
        else:
            fg_map_hpix[~source_flux_cut_mask] = fg_map_hpix[source_flux_cut_mask].mean()
            
        if tsz:
            tsz_temp = self.get_tsz_temp(freq)
            fg_map_hpix += tsz_temp
            has_fgs = True

        if ksz:
            ksz_temp = self.get_ksz_temp()
            fg_map_hpix += ksz_temp
            has_fgs = True

        if rksz:
            rksz_temp = self.get_rksz_temp()
            fg_map_hpix += rksz_temp
            has_fgs = True

        if has_fgs:
            print("applying beam to fg map")
            lmax_hp=3*self.nside
            fg_alm = hp.map2alm(fg_map_hpix, lmax=3*self.nside)
            fg_alm_beamed = hp.almxfl(fg_alm, bl[:lmax_hp+1])
            #fg_map_car = reproject.healpix2map(fg_map_hpix, shape, wcs, method="harm")
            #fg_alm = curvedsky.map2alm(fg_map_car, lmax=lmax)
            #fg_alm_beamed = curvedsky.almxfl(fg_alm, bl[:lmax+1])
            fg_map_car_beamed = enmap.zeros(shape, wcs)
            curvedsky.alm2map(fg_alm_beamed, fg_map_car_beamed)

        if fg_mask_hpix is not None:
            #this should be bool type really
            fg_mask_car = reproject.healpix2map(fg_mask_hpix.astype(bool), shape, wcs, method="spline", order=0)
        else:
            fg_mask_car = None

        #Ok we have the foreground map.
        #We may want to apply either a foreground mask, a survey mask
        #or subtract a foreground model map. 
        #These should technically all be performed on the beamed map         
        if mask_beamed_map or (fg_model_map is not None):
            print("masking beamed map")
            if fg_model_map is not None:
                print("subtracting fg_model_map")
                fg_map_car_beamed -= fg_model_map

            if fg_mask_car is not None:
                if survey_mask is not None:
                    total_mask=fg_mask_car*(survey_mask>0.5)
                else:
                    total_mask=fg_mask_car
                print("filling fg_mask with map mean")
                mean_val = (fg_map_car_beamed[total_mask]).mean()
                print("applied fg_mask with fsky:", 
                      float((fg_mask_car*pixsizemap).sum())/pixsizemap.sum())
                fg_map_car_beamed[~fg_mask_car] = mean_val

            if survey_mask is not None:
                fg_map_car_beamed *= survey_mask
                print("applying survey mask with fsky:",outputs["w1"])

            outputs["fg_map_beamed"] = fg_map_car_beamed
            fg_alms = curvedsky.almxfl(
                curvedsky.map2alm(fg_map_beamed, lmax=lmax),
                1./bl[:lmax+1]
                )
        else:
            raise ValueError("not implemented mask_beamed_map=False")

        if has_fgs:
            outputs["fg_alms"] = fg_alms
            outputs["fg_map_beamed"] = fg_map_car
        else:
            outputs["fg_alms"] = None
            outputs["fg_map_beamed"] = None
        
        if cmb:
            if cmb_alms is None:
                cmb_alms = self.get_cmb_lensed_orig_alms(
                        lmax=lmax)
            assert len(cmb_alms)==3
            
            cmb_alms_beamed = curvedsky.almxfl(cmb_alms[0], bl)
            cmb_map_beamed = enmap.zeros(shape, wcs)
            cmb_map_beamed = curvedsky.alm2map(cmb_alms_beamed, cmb_map)
            if survey_mask is not None:
                cmb_map *= survey_mask
            outputs["cmb_map_beamed"] = cmb_map
            cmb_alms = curvedsky.almxfl(
                curvedsky.map2alm(cmb_map_beamed, lmax=lmax),
                1./bl[:lmax+1]
                )
            outputs["cmb_alms"] = cmb_alms
        else:
            outputs["cmb_map_beamed"] = None
            outputs["cmb_alms"] = None

        sky_alms = np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
        sky_map_beamed = enmap.zeros(shape, wcs)
        if cmb:
            sky_alms += cmb_alms.astype(np.complex128)
            sky_map_beamed += cmb_map_beamed
        if has_fgs:
            sky_alms += fg_alms.astype(np.complex128)
            sky_map_beamed += fg_map_car_beamed

        outputs["sky_map_beamed"] = sky_map        
        outputs["sky_alms"] = sky_alms
        return outputs
    
    def get_sky(self, freq_label, cmb=True, tsz=False, ksz=False, rksz=False,
                cib=False, radiops=False, cmb_alms=None, lmax=None, bl=None,
                source_mask=None, source_fill="smooth",
                source_fill_components=("cib", "radiops"),
                halo_mask=None, halo_fill="smooth", halo_fill_components=None,
                fill_tol=1.e-10, fill_smooth_fwhm=3., per_component=True,
                survey_mask_hpix=None, return_fg_map=False):
        """
        Foreground (and optionally CMB) alms at one frequency, from the healpix sim maps.

        Each foreground component is processed separately, with the same masks and fills:
          1. read its healpix map;
          2. if the component is in source_fill_components, fill pixels where source_mask
             is False in the UNBEAMED map (approximates subtracting the sources, so other
             components are left alone), method source_fill;
          3. convolve with the beam bl (skipped if bl is None);
          4. if the component is in halo_fill_components (None = all components), fill
             pixels where halo_mask is False in the BEAMED map, method halo_fill;
          5. multiply by survey_mask_hpix (if given), map2alm, divide by bl.
        Every step is linear, so the component alms sum to the total fg_alms.
        per_component=False: components that get the same fills are summed first and
        processed together (fewer transforms and fills); fg_alms_components is then keyed
        by the group, e.g. "tsz+ksz".
        source_mask, halo_mask: bool healpix maps, True = kept.
        Fill methods (cmbsky.inpaint): "smooth" (default; smooth(m*keep)/smooth(keep) with a
        Gaussian of fill_smooth_fwhm arcmin), "laplace" (more accurate, ~8x slower on the
        websky 2e14 halo mask; cg tolerance fill_tol) or "mean".
        lmax: lmax of the returned alms (default 3*nside-1; transforms use 3*nside-1).
        With survey_mask_hpix and a mean fill, the mean is over kept pixels with survey > 0.5.
        Returns dict with fg_alms, fg_alms_components {name: alms}, cmb_alms, total_alms,
        w1, w2, w4 (survey-mask factors; 1 if no survey mask), and fg_map_hpix
        (alm2map of fg_alms) if return_fg_map.
        """
        freq = self.channel_dict.get(freq_label, freq_label)
        mlmax = 3*self.nside - 1
        lmax = mlmax if lmax is None else lmax
        if bl is not None:
            bl = np.asarray(bl)[:mlmax+1]
            assert len(bl) == mlmax+1, "bl must extend to 3*nside-1 = %d" % mlmax
        nbrs = healpix_neighbours(self.nside)
        survey = survey_mask_hpix
        outputs = {}
        for p in [1, 2, 4]:
            outputs["w%d" % p] = 1. if survey is None else float((survey**p).mean())

        def fill(m, keep, method):
            if method == "smooth":
                return fill_holes_smooth_healpix(m, keep, fill_smooth_fwhm)
            if method == "mean" and survey is not None:
                m = m.copy(); m[~keep] = m[keep & (survey > 0.5)].mean()
                return m
            return fill_holes(m, keep, method, neighbours=nbrs, tol=fill_tol)

        readers = {"tsz": lambda: self.get_tsz_temp(freq), "ksz": self.get_ksz_temp,
                   "rksz": self.get_rksz_temp, "cib": lambda: self.get_cib_temp(freq),
                   "radiops": lambda: self.get_radio_ps_temp(freq)}
        use = {"tsz": tsz, "ksz": ksz, "rksz": rksz, "cib": cib, "radiops": radiops}
        # (source fill?, halo fill?) for each component; group components to process together
        groups = {}
        for name in ["tsz", "ksz", "rksz", "cib", "radiops"]:
            if not use[name]:
                continue
            fills = (source_mask is not None and name in source_fill_components,
                     halo_mask is not None and (halo_fill_components is None or name in halo_fill_components))
            groups.setdefault((name,) if per_component else fills, (fills, []))[1].append(name)
        comp_alms = {}
        for fills, names in groups.values():
            do_source, do_halo = fills
            print("get_sky: processing %s (source fill %s, halo fill %s)" % ("+".join(names), do_source, do_halo))
            m = np.zeros(hp.nside2npix(self.nside))
            for name in names:
                m += np.asarray(readers[name](), dtype=np.float64)
            name = "+".join(names)
            if do_source:
                m = fill(m, source_mask, source_fill)
            if bl is not None:
                m = hp.alm2map(curvedsky.almxfl(hp.map2alm(m, lmax=mlmax), bl), self.nside)
            if do_halo:
                m = fill(m, halo_mask, halo_fill)
            if survey is not None:
                m = m * survey
            alm = hp.map2alm(m, lmax=mlmax)
            if bl is not None:
                alm = curvedsky.almxfl(alm, 1./bl)
            comp_alms[name] = change_alm_lmax(alm, lmax) if lmax != mlmax else alm
        outputs["fg_alms_components"] = comp_alms
        fg_alms = np.zeros(hp.Alm.getsize(lmax), dtype=np.complex128)
        for alm in comp_alms.values():
            fg_alms += alm
        outputs["fg_alms"] = fg_alms
        if return_fg_map:
            outputs["fg_map_hpix"] = hp.alm2map(fg_alms, self.nside)

        cmb_out = None
        if cmb:
            if cmb_alms is None:
                cmb_out = self.get_cmb_lensed_orig_alms(lmax=lmax, survey_mask_hpix=survey)
            else:
                assert len(cmb_alms) == 3
                cmb_map = hp.alm2map(cmb_alms[0], nside=self.nside)
                if survey is not None:
                    cmb_map *= survey
                cmb_out = change_alm_lmax(hp.map2alm(cmb_map, lmax=mlmax), lmax)
        outputs["cmb_alms"] = cmb_out
        outputs["total_alms"] = fg_alms + (0. if cmb_out is None else cmb_out)
        return outputs


class SehgalSky(CMBSky):
    """
    Class for generating sims for the 
    rescaled Sehgal sims i.e. those used
    in https://arxiv.org/abs/1808.07445
    """
    
    def __init__(self, data_dir,
                 rescale_cib=None,
                 rescale_tsz=None):
        super(SehgalSky, self).__init__(data_dir)
        self.nside=4096
        #rescale options are None by default
        #since this class reads the already
        #rescaled maps
        self.rescale_cib = rescale_cib
        self.rescale_tsz = rescale_tsz
        self.data_dir = data_dir

    def get_cmb1_alms(self, cmb_seed, lmax):
        return super(SehgalSky, self).get_cmb1_alms(cmb_seed, "sehgal", lmax)
        
    def get_cib_temp(self, freq_label):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        filename = opj(self.data_dir,
        "%03d_ir_pts_healpix_nopell_Nside4096_DeltaT_uK_lininterp_CIBrescale0p75.fits"%int(freq)
        )
        m = hp.read_map(filename)
        if self.rescale_cib is not None:
            m *= self.rescale_cib
        return m
    
    def get_cib_flux_mask(self, freq_label, flux_cut):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        """
        Get a mask which excludes regions with
        flux greater than flux_cut, in mJY.
        """
        cib_temp = self.get_cib_temp(freq)
        cib_flux_density_MJy = cib_temp / get_cib_conversion_factor(freq)
        return self.get_flux_mask(
            cib_flux_density_MJy, flux_cut)

    def get_radio_ps_temp(self, freq,
                          ):
        #This is in cmb units
        filename = opj(
                self.data_dir,
                "%03d_rad_pts_healpix_nopell_Nside4096_DeltaT_uK_fluxcut148_7mJy_lininterp.fits"%int(freq)
            )
        m = hp.read_map(filename)
        return m
    
    def get_tsz_temp(self, freq_label):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        """frequency in GHz"""
        y = hp.read_map(
            opj(self.data_dir,
                "tSZ_skymap_healpix_nopell_Nside4096_y_tSZrescale0p75.fits"
        ))
        #convert y to deltaT
        x = float(freq)/56.8
        T_cmb = 2.726e6
        dT = y * T_cmb * (x * (np.exp(x) + 1)/(np.exp(x) - 1) - 4)
        if self.rescale_tsz is not None:
            dT *= self.rescale_tsz
        return dT

    def get_ksz_temp(self):
        return hp.read_map(
            opj(self.data_dir,
                "148_ksz_healpix_nopell_Nside4096_DeltaT_uK.fits"
                ))

    def get_rksz_temp(self):
        return hp.read_map(
            opj(self.data_dir,
                "4e3_2048_50_50_ksz.fits"
                ))

    def get_kappa_alms(self, lmax):
        kappa_alms = hp.fitsfunc.read_alm(
            opj(self.data_dir, "healpix_4096_KappaeffLSStoCMBfullsky_almlmax6000.fits")
            )
        kappa_alms = futils.change_alm_lmax(kappa_alms, lmax)
        return kappa_alms

    def load_halo_catalog(self, mmin=0., cols=None, zmax=None):
        """
        load the halo catalog
        """
        halodata = np.loadtxt(
            opj(self.data_dir, "halo_nbody.ascii")
        ).T
        print("read %d halos"%halodata.shape[1])
        m_200 = halodata[12]
        use = m_200>mmin
        redshift = halodata[0]
        if zmax is not None:
            use *= (redshift <= zmax)
        halodata = halodata[:,use]
        num_halo = len(halodata[0])

        dtype = [("redshift",float),
                 ("ra",float),
                 ("dec",float),
                 ("M_vir",float),
                 ("M_200",float)]
        redshift = halodata[0]
        ra_deg = halodata[1]
        dec_deg = halodata[2]
        M_vir = halodata[10]
        M_200 = halodata[12]

        #Get halo ra/dec
        dec,ra = np.radians(dec_deg),np.radians(ra_deg)
        #For the sehgal sims, the halo catalog only covers
        #one octant. So we need to add the rotated ra/dec
        #also
        theta,phi = np.pi/2 - dec, ra
        all_theta,all_phi = [],[]
        for n in range(4):
            theta_N = theta
            phi_N = phi + n*np.pi/2
            theta_S = np.pi-theta
            phi_S = np.pi/2 - phi + n*np.pi/2
            all_theta += list(theta_N)
            all_theta += list(theta_S)
            all_phi += list(phi_N)
            all_phi += list(phi_S)
        all_theta,all_phi = np.array(all_theta),np.array(all_phi)
        all_dec,all_ra = np.pi/2 - all_theta, all_phi

        halodata_fullsky = np.zeros(num_halo*8, dtype=dtype)
        halodata_fullsky['ra'] = np.degrees(all_ra)
        halodata_fullsky['dec'] = np.degrees(all_dec)
        for i in range(8):
            halodata_fullsky['redshift'][i*num_halo:(i+1)*num_halo] = redshift
            halodata_fullsky['M_vir'][i*num_halo:(i+1)*num_halo] = M_vir
            halodata_fullsky['M_200'][i*num_halo:(i+1)*num_halo] = M_200
        self.halodata = halodata_fullsky

    def get_halo_mask(self, mmin, mask_radius,
                      zmax=None, num_halo=None,
                      mass_col='M_200'):

        self.load_halo_catalog()
        use = self.halodata[mass_col] > mmin
        if zmax is not None:
            use *= self.halodata['redshift']<zmax
            
        halodata = self.halodata[use]
        num_halo = len(halodata)

        print("masking %d halos"%num_halo)
        #Get halo ra/dec
        ra_deg,dec_deg = halodata['ra'], halodata['dec']
        dec,ra = np.radians(dec_deg),np.radians(ra_deg)

        r = mask_radius*utils.arcmin

        srcs = np.array([dec, ra])
        halo_mask = (enmap.distance_from_healpix(
            self.nside, srcs, rmax=r) >= r)
        print("halo masking %d/%d pixels (f_sky = %.2f) in fgs"%(
            (~halo_mask).sum(),len(halo_mask),
            float((~halo_mask).sum())/len(halo_mask)))
        return halo_mask

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        """
        Get the original (i.e. packaged with the sim)
        lensed cmb alms. Optionally apply a mask

        """
        lensed_cmb = hp.read_map(
                opj("/global/cfs/projectdirs/act/data/maccrann/sehgal",
                    "Sehgalsimparams_healpix_4096_KappaeffLSStoCMBfullsky_phi_SimLens_Tsynfastnopell_fast_lmax8000_nside4096_interp2.5_method1_1_lensed_map.fits")
            )
        if survey_mask_hpix is not None:
            lensed_cmb *= hp.ud_grade(survey_mask_hpix, 4096)
        if lmax is not None:
            cmb_alms = hp.map2alm(lensed_cmb, lmax=lmax)
        return cmb_alms
    
class Sehgal10Sky(SehgalSky):
    def __init__(self, data_dir,
                 rescale_cib=True,
                 rescale_tsz=True):
        super(Sehgal10Sky, self).__init__(data_dir)
        self.nside=4096
        self.rescale_cib = rescale_cib
        self.rescale_tsz = rescale_tsz
        self.data_dir = data_dir

    def get_cmb1_alms(self, cmb_seed, lmax):
        return super(Sehgal10Sky, self).get_cmb1_alms(cmb_seed, "sehgal", lmax)
        
    def get_cib_temp(self, freq,
                     rescale_cib=None):

        if int(freq)==545:
            print("hacking by 545GHz cib for Sehgal by rescaling 350GHz")
            t_350 = self.get_cib_temp(350., rescale_cib=rescale_cib)
            t_545 = t_350 * cib_sed(545.) / cib_sed(350.)
            return t_545

        if rescale_cib is None:
            rescale_cib = self.rescale_cib
        filename = opj(self.data_dir,
                       "%03d_ir_pts_healpix.fits"%int(freq)
                       )
        print("reading cib from %s"%filename)
        m_Jysr = hp.read_map(filename) #this is in Jy/sr
        #convert to MJy/sr
        m_MJysr = m_Jysr / 1.e6
        #convert to deltaT
        m = m_MJysr * get_cib_conversion_factor(freq)
        if rescale_cib:
            m *= 0.75
        return hp.ud_grade(m, self.nside)
    
    def get_cib_flux_mask(self, freq, flux_cut,
                          rescale_cib=None):
        """
        Get a mask which excludes regions with
        flux greater than flux_cut, in mJY.
        """
        if rescale_cib is None:
            rescale_cib = self.rescale_cib
        cib_temp = self.get_cib_temp(freq)
        cib_flux_density_MJy = cib_temp / get_cib_conversion_factor(freq)
        return self.get_flux_mask(
            cib_flux_density_MJy, flux_cut)

    def get_radio_ps_temp(self, freq,
                          ):
        if int(freq)==545:
            print("hacking radio-ps at 545 by returning zero map!")
            return np.zeros(hp.nside2npix(self.nside))
        filename = opj(
            self.data_dir,
            "%03d_rad_pts_healpix.fits"%int(freq)
            )
        print("reading radio ps from %s"%filename)
        m_Jysr = hp.read_map(filename)
        m_MJysr = m_Jysr / 1.e6
        m = m_MJysr * get_cib_conversion_factor(freq)
        return hp.ud_grade(m, self.nside)


    
    def get_tsz_temp(self, freq, use_orig_maps=None,
                    rescale_tsz=None):
        """frequency in GHz"""

        if int(freq)==545:
            print("rescaling 350 map for 545 tsz")
            tsz_350 = self.get_tsz_temp(
                350., use_orig_maps=use_orig_maps,
                rescale_tsz=rescale_tsz)
            tsz_545 = tsz_350 * response_fnc_tsz(545.)/response_fnc_tsz(350.)
            return tsz_545
        
        if rescale_tsz is None:
            rescale_tsz = self.rescale_tsz

        filename = opj(self.data_dir,
                       "%03d_tsz_healpix.fits"%int(freq)
                       )
        print("reading tsz from %s"%filename)
        tsz_map = hp.read_map(filename)
        #This is in Jy/sr
        if rescale_tsz:
            tsz_map *= 0.75
        dT = (tsz_map / 1.e6) * flux_density_to_temp(freq)
        return hp.ud_grade(dT, self.nside)
        """
        print("using rescaled tSZ")
        y = hp.ud_grade(hp.read_map(
            opj("/global/project/projectdirs/act/data/maccrann/sehgal",
                "tSZ_skymap_healpix_nopell_Nside4096_y_tSZrescale0p75.fits"
            )), 8192)
        
        #convert y to deltaT
        x = float(freq)/56.8
        T_cmb = 2.726e6
        dT = y * T_cmb * (x * (np.exp(x) + 1)/(np.exp(x) - 1) - 4)
        return dT
        """

    def get_ksz_temp(self):
        ksz_flux_density_Jy = hp.read_map(
            opj(self.data_dir,
                "148_ksz_healpix.fits"
                ))
        return hp.ud_grade(ksz_flux_density_Jy * flux_density_to_temp(148.) / 1.e6, self.nside)

    def get_kappa_alms(self, lmax):
        kappa_alms = hp.fitsfunc.read_alm(
            opj(self.data_dir, "healpix_4096_KappaeffLSStoCMBfullsky_almlmax6000.fits")
            )
        kappa_alms = futils.change_alm_lmax(kappa_alms, lmax)
        return kappa_alms

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        """
        Get the original (i.e. packaged with the sim)
        lensed cmb alms
        """
        lensed_cmb = hp.read_map(
                opj("/global/cfs/projectdirs/act/data/maccrann/sehgal",
                    "Sehgalsimparams_healpix_4096_KappaeffLSStoCMBfullsky_phi_SimLens_Tsynfastnopell_fast_lmax8000_nside4096_interp2.5_method1_1_lensed_map.fits")
            )
        if survey_mask_hpix is not None:
            print("lensed_cmb nside:", hp.pixelfunc.npix2nside(len(lensed_cmb)))
            print("survey_mask_hpix nside:", hp.pixelfunc.npix2nside(len(survey_mask_hpix)))
            print("survey_mask_hpix dgraded nside:", hp.pixelfunc.npix2nside(len(hp.ud_grade(survey_mask_hpix, 4096))))
            lensed_cmb *= hp.ud_grade(survey_mask_hpix, 4096)
        if lmax is not None:
            cmb_alms = hp.map2alm(lensed_cmb, lmax=lmax)
        return cmb_alms


class Seghal10Rot1Sky(Sehgal10Sky):
    def __init__(self, data_dir,
                 rescale_cib=True,
                 rescale_tsz=True):
        super().__init__(data_dir,
                         rescale_cib=rescale_cib,
                         rescale_tsz=rescale_tsz)

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        """
        Get the original (i.e. packaged with the sim)
        lensed cmb alms
        """
        lensed_cmb = hp.read_map(
                opj("/global/project/projectdirs/act/data/maccrann/sehgal10_rot1",
                    "Sehgalsimparams_healpix_4096_KappaeffLSStoCMBfullsky_phi_SimLens_Tsynfastnopell_fast_lmax8000_nside4096_interp2.5_method1_1_lensed_map.fits")
            )
        if survey_mask_hpix is not None:
            print("lensed_cmb nside:", hp.pixelfunc.npix2nside(len(lensed_cmb)))
            print("survey_mask_hpix nside:", hp.pixelfunc.npix2nside(len(survey_mask_hpix)))
            print("survey_mask_hpix dgraded nside:", hp.pixelfunc.npix2nside(len(hp.ud_grade(survey_mask_hpix, 4096))))
            lensed_cmb *= hp.ud_grade(survey_mask_hpix, 4096)
        if lmax is not None:
            cmb_alms = hp.map2alm(lensed_cmb, lmax=lmax)
        return cmb_alms

        
class WebSky(CMBSky):
    """class for websky maps and dark matter halo catalogs

    Parameters
    ----------

    directory_path : str
        directory of websky halo catalogs and maps. Default to nersc
    halo_catalog : str
        directory of websky halo catalog. Default to nersc convention
    websky_cosmo : dictionary
        cosmological parameters of the websky run
    """
    nside = 4096
    def __init__(self,
                 data_dir,
                 halo_catalog_name = 'halos.pksc',
                 kappa_map_name = 'kap.fits',
                 comptony_map_name = 'tsz_8192.fits',
                 ksz_map_name = 'ksz.fits',
                 websky_cosmo = {'Omega_M': 0.31, 'Omega_B': 0.049, 'Omega_L': 0.69, 
                                 'h': 0.68, 'sigma_8': 0.81, 'n_s':0.965},
                 channel_dict = CHANNEL_DICT["websky"],
    ):
        super().__init__(data_dir)

        self.websky_cosmo   = websky_cosmo
        self.kappa_map_name = kappa_map_name
        self.comptony_map_name = comptony_map_name
        self.ksz_map_name = ksz_map_name
        self.halo_catalog_name = halo_catalog_name
        self.halodata = None #this will be set
        #on calling self.load_halo_catalog
        channel_dict = self.channel_dict

    def get_cmb1_alms(self, cmb_seed, lmax):
        return super(WebSky, self).get_cmb1_alms(cmb_seed, "websky", lmax)
        
    def load_halo_catalog(self, mmin=0., mmax=np.inf, zmin=0., zmax=np.inf,
                          cols=None):
        """load in peak patch dark matter halo catalog

        Returns
        -------

        halodata : np.array((Nhalo, 8))
            numpy array of halo information, 10 floats per halo
            x [Mpc], y [Mpc], z [Mpc], vx [km/s], vy [km/s], vz [km/s], 
            M [M_sun (M_200,m)], redshift (v_pec not included)
        """

        astropy_cosmo = FlatLambdaCDM(H0=self.websky_cosmo['h']*100,
                                      Om0=self.websky_cosmo['Omega_M'])
        
        halo_catalog_file = open(opj(self.data_dir, self.halo_catalog_name),"rb")
        
        # load catalog header
        Nhalo            = np.fromfile(halo_catalog_file, dtype=np.int32, count=1)[0]
        RTHMAXin         = np.fromfile(halo_catalog_file, dtype=np.float32, count=1)
        redshiftbox      = np.fromfile(halo_catalog_file, dtype=np.float32, count=1)
        #print("\nNumber of Halos in full catalog %d \n " % Nhalo)

        nfloats_perhalo = 10
        npkdata         = nfloats_perhalo*Nhalo

        # load catalog data
        print('reading halo catalog from file')
        halodata        = np.fromfile(halo_catalog_file, dtype=np.float32, count=npkdata)
        print('done reading from file')
        halodata        = np.reshape(halodata,(Nhalo,nfloats_perhalo))

        # change from R_th to halo mass (M_200,M)
        rho_mean = 2.775e11 * self.websky_cosmo['Omega_M'] * self.websky_cosmo['h']**2
        halodata[:,6] = 4.0/3*np.pi * halodata[:,6]**3 * rho_mean        
        
        # cut mass range
        print(mmin, type(mmin))
        if mmin > 0 or mmax < np.inf:
            dm = (halodata[:,6] > mmin) & (halodata[:,6] < mmax) 
            halodata = halodata[dm]

        # cut redshift range
        """
        if zmin > 0 or zmax < np.inf:
            rofzmin = astropy_cosmo.comoving_distance(zmin).value
            rofzmax = astropy_cosmo.comoving_distance(zmax).value

            rpp =  np.sqrt( np.sum(halodata[:,:3]**2, axis=1))

            dm = (rpp > rofzmin) & (rpp < rofzmax) 
            halodata = halodata[dm]
        """
        # set up comoving distance to redshift interpolation table
        rpp =  np.sqrt( np.sum(halodata[:,:3]**2, axis=1))

        zminh = z_at_value(astropy_cosmo.comoving_distance,
                           rpp.min() * units.Mpc)
        zmaxh = z_at_value(astropy_cosmo.comoving_distance,
                           rpp.max() * units.Mpc)
        zgrid = np.linspace(zminh, zmaxh, 10000)
        dgrid = astropy_cosmo.comoving_distance(zgrid).value
        redshift = np.interp(rpp, dgrid, zgrid)
        redshift_use = (redshift>=zmin)*(redshift<=zmax)
        halodata = halodata[redshift_use]
        redshift = redshift[redshift_use]

        Nhalo = len(halodata)
        # get halo redshifts and put everything into a more friendly 
        # recarray
        dtype = [('x', np.float64), ('y', np.float64), ('z', np.float64),
                 ('vx', np.float64), ('vy', np.float64), ('vz', np.float64),
                 ('M', np.float64), ('redshift', np.float64),
                 ('ra', np.float64), ('dec', np.float64)]
        
        #Get halo ra/dec
        vec = np.zeros((Nhalo, 3))
        vec[:,0] = halodata[:,0]
        vec[:,1] = halodata[:,1]
        vec[:,2] = halodata[:,2]
        ra_deg,dec_deg = hp.vec2ang(vec, lonlat=True)

        if cols is not None:
            orig_cols = [d[0] for d in dtype]
            orig_types = [d[1] for d in dtype]
            dtype = [(c, orig_types[orig_cols.index(c)]) for c in cols]
            col_inds = [orig_cols.index(c) for c in cols]
            print("cutting to cols:",cols)
            print("rows in halodata:",col_inds)
        else:
            col_inds = range(len(dtype))
        
        halodata_out = np.zeros(halodata.shape[0],
                                    dtype = dtype)
        
        # Add all columns to output array
        for col_ind, name in zip(col_inds, halodata_out.dtype.names):
            if name == 'redshift':
                halodata_out[name] = redshift
            elif name == 'ra':
                halodata_out[name] = ra_deg
            elif name == 'dec':
                halodata_out[name] = dec_deg
            else:
                halodata_out[name] = halodata[:,col_ind]
                
        Nhalo = len(halodata)
        Nfloat_perhalo = len(halodata.dtype)

        # write out halo catalog information
        print("read halo catalog with %d halos"%Nhalo)
        print("contains the following columns:")
        print(halodata_out.dtype.names)
        self.halodata = halodata_out
        return halodata_out

    def get_halo_mask(
            self, mmin, mask_radius,
            zmax=None, radius_mode="fixed",
            theta200m_factor=1., radius_floor=0., radius_cap=None):
        """
        Load halo data and generate
        a mask to remove pixels
        containing halos with mass>mmin
        and z<z_max.
        radius_mode="fixed": disc of mask_radius [arcmin] around every halo.
        radius_mode="theta200m": disc of min(max(theta200m_factor*theta_200m, radius_floor), radius_cap) [arcmin]
            per halo, with theta_200m from the catalogue M (~M_200m) and redshift.
        """
        self.load_halo_catalog(
            zmin=0., zmax=zmax,
            mmin=mmin, cols=["ra","dec","M","redshift"])
        halodata = self.halodata
        num_halo=len(halodata)

        print("masking %d halos"%num_halo)
        dec,ra = np.radians(halodata['dec']),np.radians(halodata['ra'])

        if radius_mode == "fixed":
            r = mask_radius*utils.arcmin
            srcs = np.array([dec,ra])
            halo_mask = (enmap.distance_from_healpix(
                self.nside, srcs, rmax=r) >= r)
        elif radius_mode == "theta200m":
            radius = get_halo_mask_radii(
                halodata["M"], halodata["redshift"],
                self.websky_cosmo["Omega_M"], self.websky_cosmo["h"],
                theta200m_factor=theta200m_factor,
                radius_floor=radius_floor*utils.arcmin,
                radius_cap=(None if radius_cap is None else radius_cap*utils.arcmin))
            print("halo mask radii [arcmin]: min %.2f, median %.2f, max %.2f"%(
                radius.min()/utils.arcmin, np.median(radius)/utils.arcmin,
                radius.max()/utils.arcmin))
            halo_mask = disc_mask_healpix(self.nside, dec, ra, radius)
        else:
            raise ValueError("radius_mode must be 'fixed' or 'theta200m'")
        print("halo masking %d/%d pixels (f_sky = %.2f) in fgs"%(
            (~halo_mask).sum(),len(halo_mask),
            float((~halo_mask).sum())/len(halo_mask)))
        return halo_mask

    def flux_mask(self, flux_density_map,
                  flux_cut):
        """flux density in MJy/sr^-1, 
        flux_cut in mJY"""
        flux_map = flux_density_map * hp.nside2pixarea(4096) * 1.e9
        source_mask = (flux_map < flux_cut)
        n=len(source_mask)
        print("source mask masks %d/%d pixels (=f_sky %.2e)"%(
                    n-source_mask.sum(),
                    n, float(n-source_mask.sum())/n
                    ))
        return source_mask
    
    def fmt_freq(self, freq):
        """
        Return frequency in same 
        string format as filenames
        """
        return str(freq).zfill(4)

    def cib_map_file_name(self, freq='545'):
        """get file name of cib map, given a frequency

        Parameters
        ----------

        freq : str or int
            frequency of desired map in GHz

        Returns
        -------

        cib_file_name : str
            name of cib file at given frequency
        """

        cib_file_name = "cib_nu%s.fits"%self.fmt_freq(freq)
        return opj(self.data_dir, cib_file_name)

    def kappa_map_file_name(self):
        """get file name of kappa map

        Returns
        -------

        kappa_file_name : str
            name of kappa map file 
        """

        return opj(self.data_dir, self.kappa_map_name)

    def comptony_map_file_name(self):
        """get file name of compton-y map

        Returns
        -------

        comptony_file_name : str
            name of compton-y map file 
        """

        return opj(self.data_dir, self.comptony_map_name)

    def ksz_map_file_name(self):
        """get file name of ksz map

        Returns
        -------

        ksz_file_name : str
            name of ksz map file 
        """
        
        return opj(self.data_dir, self.ksz_map_name)

    def get_tsz_temp(self, freq_label):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        fn = self.comptony_map_file_name()
        y_map = hp.ud_grade(hp.read_map(fn), self.nside)
        return y_map * y_to_deltaToverT(float(freq))
        #return y_map*CONVERSION_FACTORS['Y'][self.fmt_freq(freq)]

    def get_radio_ps_map(self, freq_label):
        """
        Returns flux density in MJy/sr
        """
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        
        if freq == "0278":
            freq_use = "0275"
        elif freq == "0225":
            freq_use = "0217"
        elif freq=="0039":
            freq_use = "35.9"
        else:
            freq_use = freq
        filename = opj(self.data_dir, "radiops",
                       "catalog_%.1f.h5"%float(freq_use))
        f = h5py.File(filename, 'r')
        flux, theta, phi = f['flux'][:], f['theta'][:], f['phi'][:]
        #Flux is in Jansky according to Zack.
        #Let's convert to MJy/sr since that's what the
        #CIB maps are stored as 
        flux_map = np.zeros(hp.nside2npix(4096)) #pixel flux in Jansky
        pix_inds = hp.ang2pix(4096, theta, phi)
        np.add.at(flux_map, pix_inds, flux)
        #Convert to flux density in MJy/sr
        flux_density_map = flux_map / 1.e6 / hp.nside2pixarea(4096)
        return flux_density_map
        
    def get_ksz_temp(self):
        fn = self.ksz_map_file_name()
        return hp.read_map(fn)
    
    def get_kappa_alms(self, lmax=4000):
        f = self.kappa_map_file_name()
        kappa_map = hp.read_map(f)
        kappa_alms = hp.map2alm(kappa_map, lmax=lmax)
        return kappa_alms

    
    def get_cib_flux_mask(self, freq_label, flux_cut):
        """
        Get a mask which excludes regions with
        flux greater than flux_cut, in mJY.
        """
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        cib_map = hp.read_map(
            self.cib_map_file_name(freq=freq)
            )
        return self.get_flux_mask(cib_map, flux_cut)

    def get_cib_temp(self, freq_label):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        cib_map = hp.read_map(
            self.cib_map_file_name(freq=freq))
        return cib_map * get_cib_conversion_factor(freq)

    def get_radio_ps_temp(self, freq_label):
        if freq_label in self.channel_dict:
            freq = self.channel_dict[freq_label]
        else:
            freq = freq_label
        ps_map = self.get_radio_ps_map(freq)
        return ps_map*flux_density_to_temp(float(freq))

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        """
        Get the original (i.e. packaged with the sim)
        lensed cmb alms
        """
        cmb_alms = hp.fitsfunc.read_alm(
            opj(self.data_dir, "lensed_alm.fits")
        )
        if survey_mask_hpix is not None:
            cmb_map = hp.alm2map(cmb_alms, self.nside)
            cmb_alms = hp.map2alm(cmb_map*survey_mask_hpix)
        if lmax is not None:
            cmb_alms = change_alm_lmax(
                cmb_alms, lmax)
        return cmb_alms


class AgoraSky(CMBSky):
    """
    Apparently these sims are in galactic coordinates. I'm not
    sure if this matters....
    """
    nside=4096
    def __init__(self,
                 data_dir):
        print("initalising AgoraSky with data_dir %s"%data_dir)
        super().__init__(data_dir)

    def get_cib_flux_mask(self, freq, flux_cut):
        """
        Get a mask which excludes regions with
        flux greater than flux_cut, in mJY.
        """
        cib_temp = self.get_cib_temp(freq)
        cib_flux_density_MJy = cib_temp / get_cib_conversion_factor(freq)
        return self.get_flux_mask(
            cib_flux_density_MJy, flux_cut)
        
    def get_cib_temp_old(self, freq):
        if freq in ["353","545"]:
            filename = opj(self.data_dir, "cib", "planck",
                           "len/uk", "mdpl2_len_mag_cibmap_planck_%d_uk.fits"%int(freq)
                           )
        elif freq in ["150"]:
            filename = opj(self.data_dir, "cib", "act",
                           "len/uk", "mdpl2_len_mag_cibmap_act_%d_uk.fits"%int(freq)
                           )
        elif freq=="90":
            filename = opj(self.data_dir, "cib", "act",
                           "len/uk", "mdpl2_len_mag_cibmap_act_%d_uk.fit"%int(freq)
                           )

        return hp.ud_grade(
            hp.read_map(filename), self.nside)


    def get_allfg_temp(self, freq):
        if freq in ["217", "353", "545"]:
            allfg_filename = opj(self.data_dir, "planck",
                           "agora_planck_%dghz_lcmbNG_lcibNG_ltszNGbahamas80scaled1.000_lkszNGbahamas80_lradNG_uk.fits"%int(freq)
                           )
            cmb_filename = opj(self.data_dir, "act",
                               "agora_act_220ghz_lcmbNG_uk.fits"
                               )
        else:
            allfg_filename = opj(self.data_dir, "act",
                           "agora_act_%dghz_lcmbNG_lcibNG_ltszNGbahamas80_lkszNGbahamas80_lradNG_uk.fits"%int(freq)
                           )
            cmb_filename = opj(self.data_dir, "act",
                               "agora_act_220ghz_lcmbNG_uk.fits"
                               )
        return hp.ud_grade(
            hp.read_map(allfg_filename)-hp.read_map(cmb_filename), self.nside)
    
    def get_cib_temp(self, freq):
        if freq in ["353","545"]:
            filename = opj(self.data_dir, "planck",
                           "agora_planck_%sghz_lcibNG_uk.fits"%freq
                           )
        else:
            filename = opj(self.data_dir, "act",
                           "agora_act_%sghz_lcibNG_uk.fits"%int(freq)
                           )

        return hp.ud_grade(
            hp.read_map(filename), self.nside)


    def get_tsz_temp(self, freq):
        if freq in ["353","545"]:
            filename = opj(self.data_dir, "planck",
                           "agora_planck_%sghz__ltszNGbahamas80scaled1.000_uk.fits"%freq)
                           
        else:
            filename = opj(self.data_dir, "act",
                           "agora_act_%sghz_ltszNGbahamas80_uk.fits"%freq)
                           
        return hp.ud_grade(hp.read_map(filename), self.nside)

    def get_radio_ps_temp(self, freq):
        if freq in ["353","545"]:
            filename = opj(self.data_dir, "planck",
                           "agora_planck_%sghz_lradNG_uk.fits"%freq
                           )
        else:
            filename = opj(self.data_dir, "act",
                           "agora_act_%sghz_lradNG_uk.fits"%int(freq)
                           )
        return hp.ud_grade(
            hp.read_map(filename), self.nside)

    def get_ksz_temp(self):
        filename = opj(self.data_dir, "act",
                           "agora_act_90ghz_lkszNGbahamas80_uk.fits"
                           )
        return hp.ud_grade(
            hp.read_map(filename), self.nside)

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        filename = opj(self.data_dir, "act", "agora_act_150ghz_lcmbNG_uk.fits")
        m = hp.ud_grade(hp.read_map(filename), self.nside)
        if survey_mask_hpix is not None:
            m *= hp.ud_grade(survey_mask_hpix, 4096)
            
        cmb_alms = hp.map2alm(m, lmax=lmax)
        return cmb_alms
    
class AgoraComponentSky(WebSky):
    """
    Agora (Omori 2022) foregrounds at arbitrary frequencies, built from the official component files, with the
    same conventions as WebSky: delta-function channels at the frequency in the label ("0145" = 145 GHz),
    nside 4096 maps in uK_CMB, and halo masks from M_200m [M_sun] and redshift (get_halo_mask is inherited).
    All components are the lensed versions, and halo positions are the lensed ones.
      tSZ: Compton y (BAHAMAS T_AGN = 10^8 K) x y_to_deltaToverT(freq)
      kSZ: frequency independent
      CIB: log-log interpolation in frequency, pixel by pixel, between two band maps (see CIB_BANDS)
      radio: catalogue fluxes (these include magnification) scaled with each source's own power law, the
        95-150 GHz slope below 150 GHz and the 150-220 GHz slope above (an extrapolation above 220 GHz)
    The cut halo catalogue is made by lensing_fg_bias_templates/bias_terms/make_agora_halo_catalog.py.
    """
    # CIB band maps: (file, effective frequency [GHz], divide the map by this to get MJy/sr at that frequency).
    # ACT maps are in uK_CMB; their effective frequencies are those that reproduce the ACT-band tSZ maps from y
    # (the 150 GHz uK and Jy/sr maps agree with a delta function at 148.6 GHz). The Planck 353 GHz map is in
    # Jy/sr averaged over the band: 1.097 is the Planck CIB colour correction at 353 GHz.
    CIB_BANDS = [("agora_len_mag_cibmap_act_90ghz_uk.fits", 95.2, flux_density_to_temp(95.2)),
                 ("agora_len_mag_cibmap_act_150ghz_uk.fits", 148.8, flux_density_to_temp(148.8)),
                 ("agora_len_mag_cibmap_act_220ghz_uk.fits", 222.5, flux_density_to_temp(222.5)),
                 ("agora_len_mag_cibmap_planck_353ghz.fits", 353., 1.e6 * 1.097)]
    RADIO_CATALOG = ("agora_radiocat_len_universemachine_trinity_95_150_220ghz_randflux_"
                     "datta2018_truncgauss.0.fits")

    def __init__(self, data_dir):
        print("initialising AgoraComponentSky with data_dir %s"%data_dir)
        # websky_cosmo is the attribute get_halo_mask uses for theta_200m: here the MDPL2 cosmology
        super().__init__(data_dir, halo_catalog_name="agora_halos_M200m_gt1e14Msun.npz",
                         websky_cosmo={'Omega_M': 0.3071, 'Omega_B': 0.0482, 'Omega_L': 0.6929,
                                       'h': 0.6777, 'sigma_8': 0.8228, 'n_s': 0.96})

    def _read_component(self, filename):
        m = hp.read_map(opj(self.data_dir, filename), field=0, dtype=np.float32)
        return hp.ud_grade(m.astype(np.float64), self.nside)

    def load_halo_catalog(self, mmin=0., mmax=np.inf, zmin=0., zmax=np.inf, cols=None):
        """Halos (and subhalos) as a recarray with M [M_sun, M_200m], redshift, ra, dec (lensed) [deg]"""
        assert mmin >= 1.e14, "the cut Agora catalogue only has halos above 1e14 M_sun"
        cat = np.load(opj(self.data_dir, self.halo_catalog_name))
        zmax = np.inf if zmax is None else zmax
        use = ((cat["M"] > mmin) & (cat["M"] < mmax) & (cat["redshift"] >= zmin) & (cat["redshift"] <= zmax))
        cols = ["ra", "dec", "M", "redshift"] if cols is None else cols
        self.halodata = np.zeros(use.sum(), dtype=[(c, np.float64) for c in cols])
        for c in cols:
            self.halodata[c] = cat[c][use]
        print("read halo catalog with %d halos"%len(self.halodata))
        return self.halodata

    def get_tsz_temp(self, freq_label):
        y = self._read_component("agora_ltszNG_bahamas80_bnd_unb_1.0e+12_1.0e+18_lensed.fits")
        return y * y_to_deltaToverT(float(freq_label))

    def get_ksz_temp(self):
        return self._read_component("agora_lkszNG_bahamas80_bnd_unb_1.0e+12_1.0e+18_lensed.fits")

    def get_cib_intensity(self, freq_label):
        """CIB in MJy/sr at the given frequency"""
        freq = float(freq_label)
        band_freqs = [band[1] for band in self.CIB_BANDS]
        assert freq <= band_freqs[-1], "no CIB band above %.0f GHz"%band_freqs[-1]
        # the two bands to interpolate between (the lowest two also serve just below 95 GHz)
        i_low = max(np.searchsorted(band_freqs, freq) - 1, 0)
        (file_low, freq_low, unit_low), (file_high, freq_high, unit_high) = self.CIB_BANDS[i_low:i_low+2]
        intensity_low = self._read_component(file_low) / unit_low
        intensity_high = self._read_component(file_high) / unit_high
        weight_high = np.log(freq / freq_low) / np.log(freq_high / freq_low)
        return intensity_low**(1. - weight_high) * intensity_high**weight_high

    def get_cib_temp(self, freq_label):
        return self.get_cib_intensity(freq_label) * get_cib_conversion_factor(freq_label)

    def get_cib_flux_mask(self, freq_label, flux_cut):
        return self.get_flux_mask(self.get_cib_intensity(freq_label), flux_cut)

    def get_radio_ps_map(self, freq_label):
        """Radio sources in MJy/sr at the given frequency"""
        freq = float(freq_label)
        with afits.open(opj(self.data_dir, self.RADIO_CATALOG), memmap=True) as f:
            cat = f[1].data
            flux_150 = np.array(cat["I150"], dtype=np.float64)      # Jy
            other_freq, other_column = (95., "I95") if freq < 150. else (220., "I220")
            flux_other = np.array(cat[other_column], dtype=np.float64)
            ra, dec = np.array(cat["RAL"], dtype=np.float64), np.array(cat["DECL"], dtype=np.float64)
        slope = np.log(flux_other / flux_150) / np.log(other_freq / 150.)
        flux = flux_150 * (freq / 150.)**slope
        pixels = hp.ang2pix(self.nside, ra, dec, lonlat=True)
        flux_map = np.bincount(pixels, weights=flux, minlength=hp.nside2npix(self.nside))
        return flux_map / 1.e6 / hp.nside2pixarea(self.nside)

    def get_kappa_alms(self, lmax=4000):
        return change_alm_lmax(hp.read_alm(opj(self.data_dir, "kappa_alm_lmax6000.fits")), lmax)

    def get_cmb_lensed_orig_alms(self, lmax=None, survey_mask_hpix=None):
        raise NotImplementedError("use the lensed CMBs in data_dir/lensed_cmb_lmax5000_res0.5")


class WebSkyOld(WebSky):
    def __init__(self,
                 data_dir,
                 halo_catalog_name = 'halos.pksc',
                 kappa_map_name = 'kap.fits',
                 comptony_map_name = 'tsz_old.fits',
                 ksz_map_name = 'ksz.fits',
                 websky_cosmo = {'Omega_M': 0.31, 'Omega_B': 0.049, 'Omega_L': 0.69, 
                                 'h': 0.68, 'sigma_8': 0.81, 'n_s':0.965},
    ):
        super().__init__(data_dir, halo_catalog_name=halo_catalog_name,
                         kappa_map_name=kappa_map_name, comptony_map_name=comptony_map_name,
                         ksz_map_name=ksz_map_name, websky_cosmo=websky_cosmo)
    """
    def cib_map_file_name(self, freq='545'):
        cib_file_name = "cib_ns4096_nu%s.fits"%self.fmt_freq(freq)
        return opj(self.data_dir, cib_file_name)
    """

    def get_tsz_temp(self, freq):
        fn = self.comptony_map_file_name()
        y_map = hp.read_map(fn)
        return y_map*CONVERSION_FACTORS['Y'][self.fmt_freq(freq)]
