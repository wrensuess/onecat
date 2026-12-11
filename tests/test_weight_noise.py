"""K_eff from the weight maps alone (significance.effective_templates_weights), kept for the weight-map noise studies.

DetectionImage no longer uses it: on the UDS mosaics the weight maps underpredict the smoothed noise by 1.05-1.64 per
band and the bands' noise is correlated, so the noise is measured on source-free sky instead (tests/test_sky_mask.py)."""
import numpy as np
import pytest

from onecat.significance import effective_templates_weights


def test_k_eff_from_weights_matches_independent_and_identical_templates():
    """K identical templates: K_eff = 1; K orthogonal ones (identity bank, equal depths): K_eff = K."""
    ivar = np.ones((500, 6))
    assert effective_templates_weights(np.ones((4, 6)), ivar) == pytest.approx(1.0, abs=0.05)
    assert effective_templates_weights(np.eye(6), ivar) == pytest.approx(6.0, rel=0.1)
