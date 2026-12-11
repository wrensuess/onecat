"""One detection run end to end: the detection image, its threshold from the negated data, SEP once, and a simple
catalog (detection columns and one circular aperture per band), written next to G.

    1. G at a low scan threshold (DetectConfig, scan_sigma).
    2. The negated bands through the same detection: the catalog threshold is the lowest det_snr at which the negated
       detections are at most max_false of the data detections in the faintest factor of two (onecat.purity).
    3. G with that threshold (same noise factors, sigma_k and K_eff; the flag map follows the new single-template
       threshold), SEP once with the release settings (SegmentConfig), detection columns (onecat.catalog).
    0. The noise is measured on source-free sky (CatalogConfig.sky_passes, default 2; 0 turns it off). Steps 1-2 run once to get a
       catalog, its segments grown by sky_grow px (plus the caller's exclude mask, e.g. stars) are masked, and the
       noise factors, sigma_k and K_eff are measured again on what is left; repeated sky_passes times (source_free_sky).
    4. One circular aperture per band on the bands as given (PSF-matched for colors), errors from the rescaled rms
       (pixel correlations ignored). Totals and the full photometry stay with aperpy.

Products, for G at <name>.fits: <name>.fits, _template.fits, _flags.fits, _meta.json (onecat.io), <name>_segmap.fits
(labels 1..n = catalog rows), <name>_objects.fits (SEP's object table, unchanged: what aperpy reads instead of running
SEP), <name>_cat.fits (the catalog), <name>_purity.ecsv (data and negated counts per det_snr bin) and, with sky_passes > 0,
<name>_sky.fits (1 on the pixels the noise was measured on).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, hstack
from scipy import ndimage

from onecat.bands import Bands
from onecat.catalog import detection_columns
from onecat.config import DetectConfig, SegmentConfig
from onecat.detimage import DetectionImage
from onecat.io import sibling, write_detection
from onecat.noise import NoiseFactors, rescaled_rms
from onecat.purity import negated_snr, purity_table, threshold_for_purity
from onecat.segment import segment
from onecat.significance import gaussianize
from onecat.templates import Template

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CatalogConfig:
    """Threshold and photometry of the simple catalog.

    Attributes:
        max_false: largest false fraction (negated / data detections) allowed in the faintest factor of two in det_snr.
        scan_sigma: threshold on G of the scan from which the purity threshold is chosen (below the expected result).
        aper_diam_pix: diameter (px) of the one circular aperture (8 px: 0.32" at 0.04"/px).
        sky_passes: how many times the noise is re-measured on source-masked sky (source_free_sky). 0: on all pixels
            with data. 2 (the default) is what was validated on the UDS section: with 0 the sources count as noise, sigma_k of the
            broad templates is overstated by up to 1.35 and continuum sources lose about 0.3 mag at equal purity; a
            second pass changes sigma_k by under 2% and K_eff by about 3%.
        sky_grow: every catalog segment is grown by this many pixels before it is masked (5, 8 and 10 px gave the same
            threshold on the UDS section).
    """

    max_false: float = 0.1
    scan_sigma: float = 3.0
    aper_diam_pix: float = 8.0
    sky_passes: int = 2
    sky_grow: float = 8.0


@dataclass
class CatalogRun:
    """The products of make_catalog."""

    det: DetectionImage
    segmap: np.ndarray
    catalog: Table
    purity: Table
    sky: np.ndarray | None = None


def purity_threshold(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                     seg_cfg: SegmentConfig = SegmentConfig(),
                     cat_cfg: CatalogConfig = CatalogConfig(),
                     sky: np.ndarray | None = None) -> tuple[DetectionImage, float, Table]:
    """(scan image, threshold on G, purity table): the lowest threshold with at most max_false negated detections in the
    faintest factor of two (det_snr), from detections at scan_sigma in the data and the negated data. With sky (bool,
    True on source-free pixels) the scan image's noise is measured there (DetectionImage.build(sky=))."""
    scan = DetectionImage.build(bands, bank, replace(cfg, thresh_sigma=cat_cfg.scan_sigma), sky=sky)
    snr_data, snr_neg = negated_snr(bands, scan, seg_cfg)
    t_snr = threshold_for_purity(snr_data, snr_neg, scan.thresh_flag, cat_cfg.max_false)
    t_g = float(gaussianize(np.array([t_snr]), scan.k_eff)[0])
    tab = purity_table(snr_data, snr_neg, t_snr)
    tab.meta.update(threshold_det_snr=t_snr, threshold_sigma=t_g, scan_sigma=cat_cfg.scan_sigma, max_false=cat_cfg.max_false)
    log.info("purity threshold: det_snr %.3f (G %.3f sigma) for at most %.0f%% false in the faintest x2",
             t_snr, t_g, 100 * cat_cfg.max_false)
    return scan, t_g, tab


def sky_from_segmap(segmap: np.ndarray, grow: float = 8.0, exclude: np.ndarray | None = None) -> np.ndarray:
    """True on pixels more than `grow` px from every segment of `segmap` and outside `exclude` (bool, e.g. star masks)."""
    sky = ndimage.distance_transform_edt(np.asarray(segmap) == 0) > grow
    if exclude is not None:
        if np.shape(exclude) != sky.shape:
            raise ValueError("exclude must have the shape of the segmentation map")
        sky &= ~np.asarray(exclude, bool)
    return sky


def source_free_sky(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                    seg_cfg: SegmentConfig = SegmentConfig(), cat_cfg: CatalogConfig = CatalogConfig(),
                    exclude: np.ndarray | None = None) -> np.ndarray | None:
    """The sky mask for the noise measurement (True on source-free pixels), or None with cat_cfg.sky_passes = 0.

    Each pass builds the detection image with the noise of the previous mask (the first: all pixels with data), takes
    its own purity threshold from the negated data, segments at that threshold and masks every segment grown by
    cat_cfg.sky_grow px, plus `exclude`. The mask after the last pass is returned; pass it to
    DetectionImage.build(sky=) or purity_threshold(sky=). Each pass costs one data and one negated build.
    """
    sky = None
    for p in range(cat_cfg.sky_passes):
        scan, t_g, _ = purity_threshold(bands, bank, cfg, seg_cfg, cat_cfg, sky=sky)
        sky = sky_from_segmap(segment(scan.g, t_g, seg_cfg).segmap, cat_cfg.sky_grow, exclude)
        log.info("sky pass %d: K_eff %.3f, threshold %.3f sigma on G, %.1f%% of the pixels left as sky",
                 p + 1, scan.k_eff, t_g, 100 * sky.mean())
    return sky


def aperture_photometry(bands: Bands, noise: list[NoiseFactors], x: np.ndarray, y: np.ndarray, diam_pix: float) -> Table:
    """f_<band>, e_<band>: flux in one circular aperture (image units) and its error from the rescaled rms; NaN where the
    aperture center has no data. x, y zero-based."""
    import sep

    out = Table()
    x, y = np.asarray(x, float), np.asarray(y, float)
    for i, b in enumerate(bands.names):
        sci, wht = bands.read_band(i)
        rms = rescaled_rms(wht, noise[i])
        bad = ~np.isfinite(rms)
        f, e, _ = sep.sum_circle(np.ascontiguousarray(sci, np.float64), x, y, diam_pix / 2,
                                 err=np.ascontiguousarray(np.where(bad, 0.0, rms), np.float64), mask=bad, subpix=5)
        iy = np.clip(np.round(y).astype(int), 0, bad.shape[0] - 1)
        ix = np.clip(np.round(x).astype(int), 0, bad.shape[1] - 1)
        out[f"f_{b}"] = np.where(bad[iy, ix], np.nan, f)
        out[f"e_{b}"] = np.where(bad[iy, ix], np.nan, e)
    return out


def make_catalog(bands: Bands, bank: list[Template], cfg: DetectConfig = DetectConfig(),
                 seg_cfg: SegmentConfig = SegmentConfig(), cat_cfg: CatalogConfig = CatalogConfig(),
                 path: str | Path | None = None, header: fits.Header | None = None,
                 exclude: np.ndarray | None = None) -> CatalogRun:
    """Detection image, purity threshold, SEP once, detection columns and aperture fluxes; written next to `path` (G)
    if given (header: e.g. the WCS). The noise is measured on source-free sky (source_free_sky, cat_cfg.sky_passes);
    exclude (bool image, e.g. star masks) is left out of the sky as well."""
    sky = source_free_sky(bands, bank, cfg, seg_cfg, cat_cfg, exclude)
    scan, t_g, pur = purity_threshold(bands, bank, cfg, seg_cfg, cat_cfg, sky=sky)
    det = DetectionImage.build(bands, bank, like=replace(scan, thresh_sigma=t_g))
    seg = segment(det.g, det.thresh_sigma, seg_cfg)
    o = seg.objects
    cat = Table({"id": np.arange(1, len(o) + 1, dtype=np.int32), "x": o["x"], "y": o["y"], "a": o["a"], "b": o["b"],
                 "theta": o["theta"], "npix": o["npix"]})
    if bands.wcs is not None and bands.wcs.has_celestial:
        cat["ra"], cat["dec"] = bands.wcs.celestial.all_pix2world(np.asarray(o["x"]), np.asarray(o["y"]), 0)
    cat = hstack([cat, detection_columns(seg.segmap, det, seg_cfg.minarea, cfg.use_snr),
                  aperture_photometry(bands, det.noise, o["x"], o["y"], cat_cfg.aper_diam_pix)], join_type="exact")
    cat.meta.update(THRESH=round(det.thresh_sigma, 4), SNRTHR=round(float(det.thresh_flag), 4), KEFF=round(det.k_eff, 4),
                    MAXFALSE=cat_cfg.max_false, APERDIAM=cat_cfg.aper_diam_pix,
                    NTEMPL=len(det.bank), TEMPLS=",".join(det.names), SKYPASS=cat_cfg.sky_passes,
                    SKYGROW=cat_cfg.sky_grow)
    log.info("catalog: %d sources at %.3f sigma on G (det_snr %.3f); faint false fraction at the scan %.3f",
             len(cat), det.thresh_sigma, det.thresh_flag, pur.meta["faint_false_fraction"])
    if path is not None:
        write_detection(det, path, header=header)
        fits.PrimaryHDU(seg.segmap, header).writeto(sibling(path, "_segmap.fits"), overwrite=True)
        seg.objects.write(sibling(path, "_objects.fits"), overwrite=True)
        cat.write(sibling(path, "_cat.fits"), overwrite=True)
        pur.write(sibling(path, "_purity.ecsv"), overwrite=True)
        if sky is not None:
            fits.PrimaryHDU(sky.astype(np.uint8), header).writeto(sibling(path, "_sky.fits"), overwrite=True)
        log.info("wrote %s and its segmap, catalog and purity table", path)
    return CatalogRun(det=det, segmap=seg.segmap, catalog=cat, purity=pur, sky=sky)
