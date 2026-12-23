"""NICS math: tensor handling, ring perception and probe-layout reconstruction."""

import pytest

np = pytest.importorskip("numpy")

from orca_nics_analyzer import nics_math as nm


def rotation(axis, angle):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    k = np.array(
        [
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ]
    )
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


class TestTensors:
    def test_symmetrize_drops_the_antisymmetric_part(self):
        t = [[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]]
        s = nm.symmetrize(t)
        assert np.allclose(s, s.T)
        assert s[0][1] == pytest.approx(1.0)

    def test_nics_is_minus_sigma(self):
        entry = {"iso": 12.5, "tensor": None}
        assert nm.nics_iso(entry) == pytest.approx(-12.5)

    def test_iso_falls_back_to_the_trace(self):
        entry = {"iso": None, "tensor": np.diag([3.0, 6.0, 9.0]).tolist()}
        assert nm.nics_iso(entry) == pytest.approx(-6.0)

    def test_nics_zz_projects_onto_the_given_axis(self):
        entry = {"tensor": np.diag([1.0, 2.0, 3.0]).tolist()}
        assert nm.nics_zz(entry, [0, 0, 1]) == pytest.approx(-3.0)
        assert nm.nics_zz(entry, [1, 0, 0]) == pytest.approx(-1.0)

    def test_nics_zz_is_axis_sign_independent(self):
        entry = {"tensor": [[1.0, 0.5, 0.2], [0.4, 2.0, 0.1], [0.3, 0.7, 3.0]]}
        assert nm.nics_zz(entry, [0, 0, 1]) == pytest.approx(
            nm.nics_zz(entry, [0, 0, -1])
        )

    def test_nics_zz_normalizes_the_axis(self):
        entry = {"tensor": np.diag([1.0, 2.0, 3.0]).tolist()}
        assert nm.nics_zz(entry, [0, 0, 7]) == pytest.approx(-3.0)

    def test_nics_zz_without_a_tensor(self):
        assert nm.nics_zz({"iso": 1.0, "tensor": None}, [0, 0, 1]) is None

    def test_nics_zz_with_a_degenerate_axis(self):
        entry = {"tensor": np.eye(3).tolist()}
        assert nm.nics_zz(entry, [0, 0, 0]) is None

    def test_principal_components_are_ascending(self):
        entry = {"tensor": np.diag([9.0, 1.0, 5.0]).tolist()}
        assert nm.principal_components(entry) == pytest.approx((1.0, 5.0, 9.0))

    def test_anisotropy_matches_orca(self, real_out):
        """Computed from the tensor, it must reproduce ORCA's own summary column."""
        from orca_nics_analyzer.parser import NicsParser

        data = NicsParser().load(real_out)
        for entry in data["shieldings"].values():
            assert nm.anisotropy(entry) == pytest.approx(entry["aniso"], abs=0.01)

    @pytest.mark.parametrize(
        "value,expected",
        [(-10.0, "diatropic"), (10.0, "paratropic"), (0.5, "non-aromatic")],
    )
    def test_classification(self, value, expected):
        assert expected in nm.classify(value)

    def test_classification_of_missing_data(self):
        assert nm.classify(None) == "-"

    @pytest.mark.parametrize(
        "value,expected",
        [(-10.0, "diatropic"), (4.0, "non-aromatic"), (-4.0, "non-aromatic")],
    )
    def test_zz_classification_uses_the_scaled_band(self, value, expected):
        # +/-2 ppm is an iso rule; NICS_zz reads ~3x larger for the same current.
        assert expected in nm.classify(value, "zz")


class TestRings:
    def _benzene(self):
        symbols, coords = [], []
        for i in range(6):
            ang = np.pi / 3 * i
            symbols.append("C")
            coords.append([1.397 * np.cos(ang), 1.397 * np.sin(ang), 0.0])
        for i in range(6):
            ang = np.pi / 3 * i
            symbols.append("H")
            coords.append([2.484 * np.cos(ang), 2.484 * np.sin(ang), 0.0])
        return symbols, np.array(coords)

    def test_benzene_has_one_six_ring(self):
        rings = nm.ring_info(*self._benzene())
        assert len(rings) == 1
        assert rings[0]["size"] == 6
        assert rings[0]["planarity_rms"] == pytest.approx(0.0, abs=1e-9)

    def test_ring_centroid_and_normal(self):
        rings = nm.ring_info(*self._benzene())
        assert rings[0]["centroid"] == pytest.approx([0, 0, 0], abs=1e-9)
        assert abs(rings[0]["normal"] @ np.array([0, 0, 1.0])) == pytest.approx(1.0)

    def test_naphthalene_has_two_rings(self):
        # Two fused hexagons sharing an edge.
        symbols, coords = [], []
        for cx in (0.0, 2.42):
            for i in range(6):
                ang = np.pi / 3 * i
                symbols.append("C")
                coords.append([cx + 1.397 * np.cos(ang), 1.397 * np.sin(ang), 0.0])
        rings = nm.ring_info(symbols, np.array(coords))
        assert sum(1 for r in rings if r["size"] == 6) >= 2

    @staticmethod
    def _polygon(n, radius, z=0.0):
        angles = 2 * np.pi / n * np.arange(n)
        return [[radius * np.cos(a), radius * np.sin(a), z] for a in angles]

    @pytest.mark.parametrize("metal, height", [("Fe", 1.65), ("Li", 1.75)])
    def test_cp_rings_of_a_metallocene(self, metal, height):
        coords = self._polygon(5, 1.20, height) + self._polygon(5, 1.20, -height)
        rings = nm.ring_info([metal] + ["C"] * 10, np.array([[0, 0, 0]] + coords))
        assert [r["size"] for r in rings] == [5, 5]
        assert all(abs(r["normal"][2]) == pytest.approx(1.0) for r in rings)

    def test_chelate_rings_are_kept(self):
        """Ni(HN-CH=CH-NH): a five-membered ring through the metal."""
        symbols = ["Ni", "N", "C", "C", "N"]
        rings = nm.find_rings(symbols, np.array(self._polygon(5, 1.35)))
        assert [len(r) for r in rings] == [5]

    def test_alkene_on_a_metal_stays_a_triangle(self):
        coords = np.array([[0, 0, 0], [0.7, 2.0, 0], [-0.7, 2.0, 0]], float)
        assert len(nm.find_rings(["Pt", "C", "C"], coords)) == 1

    @pytest.mark.parametrize("seed", range(5))
    def test_inner_ring_of_coronene_in_any_atom_order(self, seed):
        points = {}
        a = 1.42
        centres = [(0.0, 0.0)] + [
            (a * 3**0.5 * np.cos(t), a * 3**0.5 * np.sin(t))
            for t in np.pi / 6 + np.pi / 3 * np.arange(6)
        ]
        for x, y in centres:
            for t in np.pi / 3 * np.arange(6):
                p = (round(x + a * np.cos(t), 3), round(y + a * np.sin(t), 3))
                points.setdefault((round(p[0], 1), round(p[1], 1)), (*p, 0.0))
        coords = np.random.default_rng(seed).permutation(list(points.values()))
        assert len(coords) == 24
        rings = nm.find_rings(["C"] * 24, coords)
        assert [len(r) for r in rings] == [6] * 7

    def test_s2n2_is_one_ring(self):
        coords = np.array(
            [[1.17, 0, 0], [0, 1.17, 0], [-1.17, 0, 0], [0, -1.17, 0]], float
        )
        rings = nm.find_rings(["S", "N", "S", "N"], coords)
        assert [len(r) for r in rings] == [4]

    def test_acyclic_molecule_has_no_rings(self):
        symbols = ["C", "C", "C"]
        coords = np.array([[0, 0, 0], [1.5, 0, 0], [3.0, 0, 0]], float)
        assert nm.ring_info(symbols, coords) == []

    def test_nearest_ring_reports_signed_height(self):
        rings = nm.ring_info(*self._benzene())
        _, height, in_plane = nm.nearest_ring([0, 0, 1.0], rings)
        assert height == pytest.approx(1.0)
        assert in_plane == pytest.approx(0.0, abs=1e-9)
        _, below, _ = nm.nearest_ring([0, 0, -1.0], rings)
        assert below == pytest.approx(-1.0)

    def test_nearest_ring_without_rings(self):
        assert nm.nearest_ring([0, 0, 0], []) == (None, None, None)

    def test_bond_list_finds_the_expected_count(self):
        symbols, coords = self._benzene()
        assert len(nm.bond_list(symbols, coords)) == 12


class TestLayoutDetection:
    def test_empty(self):
        assert nm.detect_layout(np.zeros((0, 3)))["kind"] == "none"

    def test_single_probe(self):
        assert nm.detect_layout(np.array([[1.0, 2.0, 3.0]]))["kind"] == "single"

    def test_line(self):
        pts = np.array([[0, 0, t] for t in range(7)], float)
        assert nm.detect_layout(pts)["kind"] == "line"

    def test_rectangular_plane(self):
        pts = np.array(
            [[x, y, 1.0] for x in np.linspace(-5, 5, 11) for y in np.linspace(-3, 3, 7)]
        )
        layout = nm.detect_layout(pts)
        assert layout["kind"] == "plane"
        assert sorted(layout["shape"]) == [1, 7, 11]
        assert layout["regular"]

    def test_square_plane_survives_svd_degeneracy(self):
        """Equal in-plane extents make the principal axes ambiguous.

        SVD is then free to hand back a frame rotated within the plane, which
        would smear each grid line across many clusters and lose the shape.
        """
        r = rotation([1, 2, 3], 0.7)
        steps = np.linspace(-4, 4, 9)
        pts = np.array([[x, y, 0.0] for x in steps for y in steps]) @ r.T
        pts = pts + np.array([1.0, 2.0, 3.0])
        layout = nm.detect_layout(pts)
        assert layout["kind"] == "plane"
        assert sorted(layout["shape"]) == [1, 9, 9]
        assert layout["regular"]

    def test_cubic_volume_survives_svd_degeneracy(self):
        r = rotation([0, 1, 1], 1.1)
        steps = np.linspace(-2, 2, 5)
        pts = np.array([[x, y, z] for x in steps for y in steps for z in steps]) @ r.T
        layout = nm.detect_layout(pts)
        assert layout["kind"] == "volume"
        assert layout["shape"] == (5, 5, 5)

    def test_anisotropic_volume(self):
        pts = np.array(
            [
                [x, y, z]
                for x in np.linspace(-3, 3, 7)
                for y in np.linspace(-2, 2, 5)
                for z in np.linspace(-1, 1, 3)
            ]
        )
        layout = nm.detect_layout(pts)
        assert layout["kind"] == "volume"
        assert sorted(layout["shape"]) == [3, 5, 7]

    def test_random_points_are_scattered(self):
        pts = np.random.RandomState(0).rand(25, 3) * 5
        assert nm.detect_layout(pts)["kind"] == "scattered"

    def test_incomplete_grid_is_scattered(self):
        """A grid with holes must not be reported as regular."""
        steps = np.linspace(-2, 2, 5)
        pts = np.array([[x, y, 0.0] for x in steps for y in steps])
        layout = nm.detect_layout(pts[:-3])
        assert not layout["regular"]
        assert layout["kind"] == "scattered"

    def test_index_map_reproduces_the_grid(self):
        steps = np.linspace(-2, 2, 5)
        pts = np.array([[x, y, 0.0] for x in steps for y in steps])
        layout = nm.detect_layout(pts)
        values = np.arange(len(pts), dtype=float)
        grid = nm.layout_grid_values(layout, values)
        assert grid.shape == layout["shape"]
        assert np.isfinite(grid).all()
        assert sorted(grid.ravel()) == pytest.approx(sorted(values))

    def test_grid_values_leave_gaps_as_nan(self):
        layout = {
            "shape": (2, 2, 1),
            "index_map": np.array([[0, 0, 0], [1, 1, 0]]),
        }
        grid = nm.layout_grid_values(layout, np.array([1.0, 2.0]))
        assert np.isnan(grid[0, 1, 0])
        assert grid[1, 1, 0] == pytest.approx(2.0)

    def test_axes_are_orthonormal(self):
        steps = np.linspace(-2, 2, 5)
        pts = np.array([[x, y, z] for x in steps for y in steps for z in steps])
        axes = nm.detect_layout(pts)["axes"]
        assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-9)


class TestMinSpacing:
    def test_ignores_duplicates(self):
        assert nm._min_spacing(np.array([0.0, 0.0, 1.0, 3.0])) == pytest.approx(1.0)

    def test_all_identical(self):
        assert nm._min_spacing(np.array([2.0, 2.0])) == 0.0


class TestEntryEdgeCases:
    """The parser can hand these functions partial or missing entries."""

    def test_a_missing_entry_has_no_value(self):
        assert nm.nics_iso(None) is None
        assert nm.nics_zz(None, (0, 0, 1)) is None
        assert nm.principal_components(None) is None
        assert nm.anisotropy(None) is None

    def test_iso_falls_back_to_the_tensor_trace(self):
        """ORCA prints the summary and the tensors in separate blocks."""
        entry = {"iso": None, "tensor": [[3.0, 0, 0], [0, 6.0, 0], [0, 0, 9.0]]}
        assert nm.nics_iso(entry) == pytest.approx(-6.0)

    def test_iso_is_none_without_either(self):
        assert nm.nics_iso({"iso": None, "tensor": None}) is None

    def test_principal_components_need_a_tensor(self):
        assert nm.principal_components({"tensor": None}) is None

    def test_anisotropy_falls_back_to_the_printed_value(self):
        assert nm.anisotropy({"tensor": None, "aniso": 42.0}) == pytest.approx(42.0)

    def test_zz_needs_a_usable_axis(self):
        entry = {"tensor": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]}
        assert nm.nics_zz(entry, None) is None
        assert nm.nics_zz(entry, (0.0, 0.0, 0.0)) is None

    def test_zz_normalises_the_axis(self):
        entry = {"tensor": [[0.0, 0, 0], [0, 0.0, 0], [0, 0, 8.0]]}
        assert nm.nics_zz(entry, (0, 0, 5.0)) == pytest.approx(-8.0)


class TestRingNormalSign:
    def _ring(self):
        import numpy as np

        angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        return np.stack([np.cos(angles), np.sin(angles), np.zeros(6)], axis=1)

    def test_a_reference_picks_the_face(self):
        import numpy as np

        pos = self._ring()
        up = nm.ring_normal(pos, reference=(0, 0, 1))
        down = nm.ring_normal(pos, reference=(0, 0, -1))
        assert up @ np.array([0, 0, 1.0]) > 0
        assert down @ np.array([0, 0, 1.0]) < 0

    def test_the_unreferenced_sign_is_deterministic(self):
        pos = self._ring()
        assert np.allclose(nm.ring_normal(pos), nm.ring_normal(pos[::-1]))

    def test_the_normal_is_a_unit_vector(self):
        import numpy as np

        assert np.linalg.norm(nm.ring_normal(self._ring())) == pytest.approx(1.0)


class TestLayoutFallbacks:
    def test_two_coincident_probes_do_not_break_layout_detection(self):
        layout = nm.detect_layout([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        assert layout["kind"] in ("single", "scattered")

    def test_a_single_probe_is_reported_as_such(self):
        layout = nm.detect_layout([[1.0, 2.0, 3.0]])
        assert layout["kind"] == "single"
        assert layout["shape"] == (1,)

    def test_no_probes_at_all(self):
        assert nm.detect_layout([])["kind"] == "none"


def test_large_layout_uses_reduced_svd(monkeypatch):
    original = np.linalg.svd

    def svd(points, **kwargs):
        assert kwargs.get("full_matrices") is False
        return original(points, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", svd)
    layout = nm.detect_layout(
        np.column_stack([np.arange(1000), np.zeros(1000), np.zeros(1000)])
    )
    assert layout["kind"] == "line"


def test_thin_regular_volume_is_not_mistaken_for_a_plane():
    points = np.array(
        [[x, y, z] for x in [-1, 0, 1] for y in [-1, 0, 1] for z in [0, 0.0005, 0.001]]
    )
    layout = nm.detect_layout(points)
    assert layout["kind"] == "volume"
    assert layout["regular"] and layout["rank"] == 3


@pytest.mark.parametrize(
    "points", [[[0, 0]], [[0, float("nan"), 1]], [[0, 0, float("inf")]]]
)
def test_invalid_probe_geometry_is_rejected(points):
    with pytest.raises(ValueError):
        nm.detect_layout(points)


def test_nonfinite_nics_is_not_classified_as_nonaromatic():
    assert nm.classify(float("nan")) == "-"
    assert nm.nics_iso({"iso": float("nan")}) is None


def test_projection_is_invariant_to_normal_sign_and_large_axis_scale():
    entry = {"tensor": [[10, 2, 0], [0, 20, 0], [0, 0, 30]]}
    assert nm.nics_zz(entry, [0, 0, 1e308]) == pytest.approx(-30)
    assert nm.nics_zz(entry, [0, 0, -1]) == pytest.approx(-30)
    assert nm.nics_zz(entry, [0, 0, float("nan")]) is None


def test_collinear_ring_plane_is_rejected():
    with pytest.raises(ValueError):
        nm.ring_normal([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
