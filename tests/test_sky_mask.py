"""The optional sky mask: noise factors, sigma_k and K_eff measured on source-free pixels only."""
import numpy as np

import onecat as oc
from onecat.noise import noise_factors


def _field(rng, n=400, nsrc=300, amp=3.0):
    sci = rng.normal(0, 1, (n, n)).astype(np.float32)
    src = np.zeros((n, n), np.float32)
    yy, xx = np.mgrid[:n, :n]
    for _ in range(nsrc):
        x0, y0 = rng.uniform(0, n, 2)
        src += amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 2.5 ** 2))
    return sci, src


def test_noise_factor_on_sky_ignores_sources():
    rng = np.random.default_rng(1)
    sci, src = _field(rng)
    wht = np.ones_like(sci)
    sky = src < 0.01
    f_all = noise_factors(sci + src, wht, 1).factors[0]
    f_sky = noise_factors(sci + src, wht, 1, sky=sky).factors[0]
    assert abs(f_sky - 1.0) < 0.02 and abs(f_all - 1.0) > abs(f_sky - 1.0)


def test_sigma_k_on_sky_ignores_sources_and_no_mask_is_unchanged():
    rng = np.random.default_rng(2)
    scis, whts, srcs = {}, {}, None
    for b in ("f277w", "f356w", "f444w"):
        s, src = _field(rng) if srcs is None else (rng.normal(0, 1, srcs.shape).astype(np.float32), srcs)
        srcs = src
        scis[b], whts[b] = s + src, np.ones_like(s)
    bands = oc.Bands.from_arrays(scis, whts)
    bank = [oc.Template("flat", np.ones(3))]
    sky = srcs < 0.01
    clean = oc.Bands.from_arrays({b: v - srcs for b, v in scis.items()}, whts)
    ref = oc.DetectionImage.build(clean, bank)
    with_src = oc.DetectionImage.build(bands, bank)
    masked = oc.DetectionImage.build(bands, bank, sky=sky)
    assert with_src.sigmas[0] > 1.03 * ref.sigmas[0]
    assert abs(masked.sigmas[0] / ref.sigmas[0] - 1) < 0.03
    again = oc.DetectionImage.build(bands, bank, sky=None)
    assert np.array_equal(again.sigmas, with_src.sigmas)


def _bands_with_sources(seed=3):
    rng = np.random.default_rng(seed)
    _, srcs = _field(rng, nsrc=250, amp=4.0)
    scis = {b: rng.normal(0, 1, srcs.shape).astype(np.float32) + srcs for b in ("f277w", "f356w", "f444w")}
    whts = {b: np.ones_like(srcs) for b in scis}
    clean = oc.Bands.from_arrays({b: v - srcs for b, v in scis.items()}, whts)
    return oc.Bands.from_arrays(scis, whts), clean, srcs


def test_sky_from_segmap_grows_segments_and_excludes():
    seg = np.zeros((40, 40), np.int32)
    seg[20, 20] = 1
    exclude = np.zeros(seg.shape, bool)
    exclude[:5] = True
    sky = oc.sky_from_segmap(seg, grow=3, exclude=exclude)
    assert not sky[20, 23] and sky[20, 24] and not sky[2, 2] and sky[10, 10]


def test_source_free_sky_recovers_the_source_free_noise():
    bands, clean, srcs = _bands_with_sources()
    bank = [oc.Template("flat", np.ones(3))]
    ref = oc.DetectionImage.build(clean, bank)
    plain = oc.DetectionImage.build(bands, bank)
    assert oc.source_free_sky(bands, bank, cat_cfg=oc.CatalogConfig(sky_passes=0)) is None   # off: nothing changes
    sky = oc.source_free_sky(bands, bank, cat_cfg=oc.CatalogConfig(sky_passes=2, sky_grow=4))
    masked = oc.DetectionImage.build(bands, bank, sky=sky)
    assert 0.2 < sky.mean() < 1 and sky[srcs > 1].mean() < 0.02                    # the sources are masked
    assert plain.sigmas[0] > 1.03 * ref.sigmas[0]
    assert abs(masked.sigmas[0] / ref.sigmas[0] - 1) < 0.03


def test_make_catalog_with_sky_passes(tmp_path):
    bands, clean, _ = _bands_with_sources(4)
    bank = [oc.Template("flat", np.ones(3))]
    ref = oc.DetectionImage.build(clean, bank)
    run0 = oc.make_catalog(bands, bank, cat_cfg=oc.CatalogConfig(sky_passes=0))
    run2 = oc.make_catalog(bands, bank, cat_cfg=oc.CatalogConfig(sky_passes=2, sky_grow=4), path=tmp_path / "g.fits")
    assert run0.sky is None and run2.sky is not None and (tmp_path / "g_sky.fits").exists()
    assert abs(run2.det.sigmas[0] / ref.sigmas[0] - 1) < abs(run0.det.sigmas[0] / ref.sigmas[0] - 1)
    assert run2.catalog.meta["SKYPASS"] == 2
