"""Turns a parsed ORCA output into the probe records and fields the tabs show.

All the GUI-independent logic lives here so it can be tested headlessly.
"""

import logging
import os

try:
    import numpy as np
except ImportError:  # CI installs pytest only
    np = None

from . import cube_io
from . import nics_math as nm

logger = logging.getLogger(__name__)

#: How the z of ``NICS_zz`` is chosen.
AXIS_MODES = ("grid", "ring", "x", "y", "z")

COMPONENTS = ("iso", "zz")

#: abs(cos) from which a direction counts as running along a ring normal.
ALONG_NORMAL = 0.9

#: abs(cos) below which a tilted grid axis is worth a warning (about 14 degrees).
TILT_WARNING = 0.97

#: In-plane offset in Angstrom up to which a probe counts as over a ring centre.
ON_RING_AXIS = 0.5

#: Elements of ordinary rings. A three-membered ring with any other element is
#: a metal bonded to two atoms of a pi ligand, not a ring to read a normal from.
_RING_ELEMENTS = frozenset(
    ("B", "C", "N", "O", "Al", "Si", "P", "S", "Ga", "Ge", "As", "Se", "Te")
)


class NicsField:
    """Probe table, layout and grid fields for one ORCA output."""

    def __init__(self, parser, axis_mode="grid", custom_axis=None):
        self.parser = parser
        self.filename = getattr(parser, "filename", None)
        self._validate_axis(axis_mode, custom_axis)
        self.axis_mode = axis_mode
        self.custom_axis = custom_axis
        self._override_stack_axis = None
        self._grid_axis_follows_rings = True
        self._grid_axis_tilt = None

        data = parser.data
        self.warnings = list(data.get("warnings", []))
        self.has_tensors = bool(data.get("has_tensors"))

        real = parser.real_atoms
        self.real_symbols = [a["symbol"] for a in real]
        self.real_coords = (
            np.array([a["xyz"] for a in real], dtype=float)
            if real
            else np.zeros((0, 3))
        )
        self.rings = (
            nm.ring_info(self.real_symbols, self.real_coords)
            if len(self.real_coords) >= 3
            else []
        )

        probes = parser.probes
        self.probe_indices = [p[0] for p in probes]
        self.probe_coords = (
            np.array([p[1] for p in probes], dtype=float)
            if probes
            else np.zeros((0, 3))
        )
        self.entries = [p[2] for p in probes]

        self.layout = nm.detect_layout(self.probe_coords)
        self._axes_cache = None
        self.probes = self._build_probes()

    @staticmethod
    def _validate_axis(mode, custom_axis=None):
        if mode not in AXIS_MODES and mode != "custom":
            raise ValueError(
                f"unknown NICS_zz axis mode {mode!r}; "
                f"expected one of {AXIS_MODES + ('custom',)}"
            )
        if mode == "custom":
            if custom_axis is None:
                raise ValueError("custom NICS_zz axis requires a 3-vector")
            axis = np.asarray(custom_axis, dtype=float)
            if axis.shape != (3,) or not np.all(np.isfinite(axis)):
                raise ValueError("custom NICS_zz axis must be a finite 3-vector")
            if np.linalg.norm(axis) < 1e-12:
                raise ValueError("custom NICS_zz axis must be non-zero")

    # -- axes ------------------------------------------------------------
    def natural_stack_axis_index(self):
        """The layout's own slab axis, ignoring any viewing override.

        For a plane it is the flat axis. For a volume it is the axis most
        parallel to the molecule's ring normal — an ICSS map is conventionally
        read as slices parallel to the ring, and picking by index or by point
        count instead would slice a cubic grid edge-on.
        """
        layout = self.layout
        shape = layout.get("shape")
        if layout["kind"] == "plane":
            return next(a for a in range(3) if shape[a] <= 1)
        if layout["kind"] == "volume":
            ref = self.mean_ring_normal
            if ref is not None:
                return int(np.argmax(np.abs(layout["axes"] @ ref)))
            return int(np.argmin(shape))
        if layout["kind"] == "line":
            return 0
        return None

    def stack_axis_index(self):
        """Which lattice axis the 2D view slices along; the user may override it."""
        if self._override_stack_axis is not None:
            return self._override_stack_axis
        return self.natural_stack_axis_index()

    def set_stack_axis(self, axis_index):
        """Choose the axis a 3D volume is sliced along for the 2D map.

        Purely a viewing choice: it never moves the NICS_zz axis, so the
        numbers do not change when the user re-slices the same volume.
        """
        if axis_index in (0, 1, 2, None):
            self._override_stack_axis = axis_index

    @property
    def mean_ring_normal(self):
        """Average ring normal, sign-aligned, or None when no rings were found."""
        if not self.rings:
            return None
        ref = self.rings[0]["normal"]
        acc = np.zeros(3)
        for r in self.rings:
            n = r["normal"]
            acc += n if n @ ref >= 0 else -n
        norm = np.linalg.norm(acc)
        return acc / norm if norm > 1e-9 else ref

    @property
    def grid_normal(self):
        """Normal of the probe plane/slab, or None when the probes are not planar.

        Deliberately the layout's *natural* slab axis, not the one the 2D view
        happens to be sliced along: re-slicing a volume is a viewing choice and
        must not rotate the direction NICS_zz is projected onto.
        """
        if self.layout["kind"] == "line":
            return self.layout["axes"][0]
        if self.layout["kind"] in ("plane", "volume"):
            return self.layout["axes"][self.natural_stack_axis_index()]
        return None

    def _check_grid_axis(self, nearest):
        """True when the layout's axis is usable as the z of NICS_zz.

        One probe per ring on naphthalene forms a "line" and its NICS(0)/NICS(1)
        set a "plane", but the axis of those layouts lies in the ring plane, and
        NICS_zz along it is an in-plane component. *nearest* holds the
        :func:`nics_math.nearest_ring` result of every probe. A volume already
        picks its axis by the ring normal.
        """
        axis = self.grid_normal
        found = [n for n in nearest if n[0] is not None]
        if axis is None or not found:
            return True
        if any(self._is_metal_triangle(n[0]) for n in found):
            return True
        best = max(abs(float(axis @ n[0]["normal"])) for n in found)
        if best < TILT_WARNING:
            self._grid_axis_tilt = float(np.degrees(np.arccos(best)))
        if self.layout["kind"] not in ("line", "plane"):
            return True
        if self.layout["kind"] == "line":
            # Judge a line by the rings it passes over: the far end of a scan can
            # be nearest to a tilted ring beside the one being scanned.
            found = [n for n in found if n[2] <= ON_RING_AXIS] or found
        rings = {id(n[0]): n[0] for n in found}.values()
        along = [abs(float(axis @ r["normal"])) >= ALONG_NORMAL for r in rings]
        # A map also covers tilted neighbours, so following one ring is enough.
        return all(along) if self.layout["kind"] == "line" else any(along)

    def _is_metal_triangle(self, ring):
        return ring["size"] == 3 and any(
            self.real_symbols[a] not in _RING_ELEMENTS for a in ring["atoms"]
        )

    @property
    def effective_axis_mode(self):
        """The axis mode in use: "grid" becomes "ring" when the grid cannot serve."""
        if self.axis_mode == "grid" and not self._grid_axis_follows_rings:
            return "ring"
        return self.axis_mode

    def axis_for(self, probe):
        """The z direction used for this probe's NICS_zz."""
        mode = self.effective_axis_mode
        if mode == "x":
            return np.array([1.0, 0.0, 0.0])
        if mode == "y":
            return np.array([0.0, 1.0, 0.0])
        if mode == "z":
            return np.array([0.0, 0.0, 1.0])
        if mode == "custom" and self.custom_axis is not None:
            return np.asarray(self.custom_axis, dtype=float)
        if mode == "ring":
            ring = probe.get("ring")
            if ring is not None:
                return ring["normal"]
        # "grid", and the fallbacks: the probe plane's own normal, else the
        # nearest ring's, else the lab z.
        normal = self.grid_normal
        if normal is not None:
            return normal
        ring = probe.get("ring")
        if ring is not None:
            return ring["normal"]
        return np.array([0.0, 0.0, 1.0])

    # -- probes ----------------------------------------------------------
    def _build_probes(self):
        out = []
        nearest = [nm.nearest_ring(xyz, self.rings) for xyz in self.probe_coords]
        self._grid_axis_follows_rings = self._check_grid_axis(nearest)
        for n, idx in enumerate(self.probe_indices):
            entry = self.entries[n]
            xyz = self.probe_coords[n]
            ring, height, in_plane = nearest[n]
            probe = {
                "n": n,
                "idx": idx,
                "xyz": xyz,
                "entry": entry,
                "symbol": entry.get("symbol", "Bq"),
                "ring": ring,
                "ring_id": self.rings.index(ring) if ring is not None else None,
                "height": height,
                "in_plane": in_plane,
                "iso": nm.nics_iso(entry),
            }
            probe["zz"] = nm.nics_zz(entry, self.axis_for(probe))
            probe["classification"] = self._classify(probe)
            out.append(probe)
        return out

    @staticmethod
    def _classify(probe):
        """Label from NICS_zz when a tensor was printed, else NICS(iso)."""
        if probe["zz"] is not None:
            return nm.classify(probe["zz"], "zz")
        return nm.classify(probe["iso"], "iso")

    def set_axis_mode(self, mode, custom_axis=None):
        self._validate_axis(mode, custom_axis)
        self.axis_mode = mode
        self.custom_axis = custom_axis
        for probe in self.probes:
            probe["zz"] = nm.nics_zz(probe["entry"], self.axis_for(probe))
            probe["classification"] = self._classify(probe)

    def values(self, component):
        """Flat list of NICS values in probe order; missing entries are NaN."""
        if component not in COMPONENTS:
            raise ValueError(f"unknown NICS component {component!r}")
        key = component
        return np.array(
            [np.nan if p[key] is None else p[key] for p in self.probes], dtype=float
        )

    def display_span(self, component):
        """Symmetric +/- colour range covering the whole field, in ppm.

        Deliberately the whole field and not the slice on screen: scaling each
        slice to its own maximum gives the same colour a different meaning on
        every one of them, so slices cannot be compared with each other or
        with the 3D view of the same data.
        """
        values = self.values(component)
        finite = values[np.isfinite(values)]
        span = float(np.max(np.abs(finite))) if finite.size else 0.0
        return span if span > 0 else 1.0

    # -- gridded fields --------------------------------------------------
    @property
    def is_gridded(self):
        return self.layout["kind"] in ("plane", "volume") and self.layout.get("regular")

    def grid(self, component):
        """(values[i,j,k], origin, step-vectors) in the lattice frame, Angstrom."""
        if not self.is_gridded:
            raise ValueError("probe layout is not a regular grid")
        layout = self.layout
        cube = nm.layout_grid_values(layout, self.values(component))

        axes = layout["axes"]
        coords = layout["coords"]
        steps = []
        for a in range(3):
            if len(coords[a]) > 1:
                step = float(coords[a][-1] - coords[a][0]) / (len(coords[a]) - 1)
                steps.append(step * axes[a])
            else:
                # A flat axis still needs a non-zero voxel vector for the cube
                # format; 1 Angstrom keeps the slab visibly thin.
                steps.append(1.0 * axes[a])
        origin = layout["origin"] + sum(float(coords[a][0]) * axes[a] for a in range(3))
        return cube, origin, np.array(steps)

    @property
    def is_uniform(self):
        """True when every grid axis has a constant step, as a cube requires."""
        return bool(self.layout.get("uniform", True))

    def grid_points(self):
        """Exact probe positions on the grid, shape (n1, n2, n3, 3), Angstrom.

        Built from the per-axis coordinates rather than one step per axis, so
        an unevenly spaced grid is placed where its probes really are.
        """
        if not self.is_gridded:
            raise ValueError("probe layout is not a regular grid")
        coords = self.layout["coords"]
        axes = self.layout["axes"]
        i, j, k = np.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
        return (
            self.layout["origin"]
            + i[..., None] * axes[0]
            + j[..., None] * axes[1]
            + k[..., None] * axes[2]
        )

    def plane_data(self, component):
        """(2D values, axis-1 coords, axis-2 coords, in-plane axes, normal, origin).

        For a volume this returns the middle slice, so a 2D view always has
        something sane to show.
        """
        cube, origin, steps = self.grid(component)
        stack = self.stack_axis_index()
        order = [a for a in range(3) if a != stack] + [stack]

        arr = np.transpose(cube, order)
        if arr.ndim == 3 and arr.shape[2] > 1:
            arr = arr[:, :, arr.shape[2] // 2]
            slice_index = cube.shape[order[2]] // 2
        else:
            arr = arr.reshape(arr.shape[0], arr.shape[1])
            slice_index = 0

        coords = self.layout["coords"]
        a1 = np.asarray(coords[order[0]], dtype=float)
        a2 = np.asarray(coords[order[1]], dtype=float)
        axes = self.layout["axes"]
        return {
            "values": arr,
            "a1": a1,
            "a2": a2,
            "axis1": axes[order[0]],
            "axis2": axes[order[1]],
            "normal": axes[order[2]],
            "origin": origin,
            "steps": steps,
            "order": order,
            "slice_index": slice_index,
            "n_slices": cube.shape[order[2]],
        }

    def plane_slice(self, component, index):
        """The *index*-th slice of a volume, in the same shape as plane_data."""
        info = self.plane_data(component)
        cube, _, _ = self.grid(component)
        arr = np.transpose(cube, info["order"])
        index = max(0, min(int(index), arr.shape[2] - 1))
        info["values"] = arr[:, :, index]
        info["slice_index"] = index
        return info

    def extract_line(
        self, component, fixed_in_plane_axis, fixed_index, stack_index=None
    ):
        """Extract a 1D profile from a 2D plane or one layer of a 3D volume.

        Slices the in-plane 2D grid by fixing one in-plane coordinate and
        returning all values along the other.

        Args:
            component: ``"iso"`` or ``"zz"``.
            fixed_in_plane_axis: ``0`` to fix an axis-1 row and walk axis-2,
                or ``1`` to fix an axis-2 column and walk axis-1.
            fixed_index: Integer index of the row/column to fix.
            stack_index: For a 3D volume, which stack-axis layer to use.
                Defaults to the middle layer when ``None``.

        Returns:
            dict with keys compatible with :meth:`line_data` (``distance``,
            ``label``, ``axis``, ``iso``, ``zz``, ``values``, ``indices``,
            ``order``, ``offsets``), plus extra ``source``/``fixed_*``
            metadata for round-trip identification.

        Raises:
            ValueError: if the field is not a regular grid.
        """
        if not self.is_gridded:
            raise ValueError("probe layout is not a regular grid")

        base = self.plane_data(component)
        si = stack_index if stack_index is not None else base["slice_index"]
        info = self.plane_slice(component, si)

        values_2d = info["values"]  # shape (n_a1, n_a2)
        a1 = info["a1"]
        a2 = info["a2"]

        # fixed_in_plane_axis == 0  → fix a row along a1, walk a2
        # fixed_in_plane_axis == 1  → fix a column along a2, walk a1
        if fixed_in_plane_axis == 0:
            row = max(0, min(int(fixed_index), len(a1) - 1))
            profile = values_2d[row, :]
            distance = np.asarray(a2, dtype=float)
            walk_axis = info["axis2"]
            label = f"in-plane axis-2 / Å  (axis-1 row {row})"
        else:
            col = max(0, min(int(fixed_index), len(a2) - 1))
            profile = values_2d[:, col]
            distance = np.asarray(a1, dtype=float)
            walk_axis = info["axis1"]
            label = f"in-plane axis-1 / Å  (axis-2 col {col})"

        n = len(distance)
        nan_arr = np.full(n, np.nan)
        return {
            "distance": distance,
            "label": label,
            "axis": walk_axis,
            "iso": profile if component == "iso" else nan_arr,
            "zz": profile if component == "zz" else nan_arr,
            "values": profile,
            "indices": list(range(n)),
            "order": info["order"],
            "offsets": np.zeros(n, dtype=float),
            # Extra metadata for callers.
            "source": "extract_line",
            "fixed_in_plane_axis": int(fixed_in_plane_axis),
            "fixed_index": int(fixed_index),
            "stack_index": int(info["slice_index"]),
            "component": component,
        }

    # -- 1D scan ---------------------------------------------------------
    @property
    def is_scan(self):
        """True when the probes lie on a line — the classic NICS scan."""
        return self.layout["kind"] == "line"

    def _scan_ring(self):
        """The ring closest to any probe of the scan, or None without rings."""
        if not self.rings:
            return None

        def closest(ring):
            gaps = np.linalg.norm(self.probe_coords - ring["centroid"], axis=1)
            return round(float(gaps.min()), 3)

        return min(self.rings, key=closest)

    def line_data(self, component=None):
        """A NICS scan as ordered (distance, value) pairs.

        The abscissa is the signed height above one ring plane, the ring closest
        to the scan, when a ring is available — that is what a NICS scan is read
        against — and otherwise the arc length along the probe line from its
        first point.
        """
        if self.layout["kind"] not in ("line", "single"):
            raise ValueError("probe layout is not a line")

        axis = self.layout["axes"][0]
        origin = self.layout["origin"]
        along = (self.probe_coords - origin) @ axis

        # One ring for the whole scan: between two stacked rings the nearest one
        # changes, and heights above different rings would fold the scan.
        ring = self._scan_ring()
        # Height is only an abscissa when the scan runs along the ring normal. A
        # scan parallel to the ring plane (an XY-scan) has the same height at
        # every probe and would collapse onto one x value.
        if ring is not None and (
            self.layout["kind"] == "single"
            or abs(float(axis @ ring["normal"])) >= ALONG_NORMAL
        ):
            distance = (self.probe_coords - ring["centroid"]) @ ring["normal"]
            label = "height above the ring plane / A"
            if len({p["ring_id"] for p in self.probes}) > 1:
                label = (
                    f"height above the plane of ring R{self.rings.index(ring) + 1} / A"
                )
            # A scan running "downwards" would otherwise plot back to front.
            if len(along) > 1 and np.corrcoef(along, distance)[0, 1] < 0:
                axis = -axis
        else:
            distance = along - along.min()
            label = "distance along the scan / A"

        order = np.argsort(distance)
        result = {
            "distance": distance[order],
            "label": label,
            "axis": axis,
            "indices": [self.probes[i]["idx"] for i in order],
            "order": order,
            "offsets": np.array(
                [self.probes[i]["in_plane"] or 0.0 for i in order], dtype=float
            ),
        }
        for comp in COMPONENTS:
            result[comp] = self.values(comp)[order]
        if component is not None:
            result["values"] = result[component]
        return result

    def scan_extremum(self, component="zz"):
        """(distance, value) of the largest-magnitude point of a scan."""
        data = self.line_data()
        values = data[component]
        finite = np.isfinite(values)
        if not finite.any():
            return None, None
        idx = int(np.nanargmax(np.abs(np.where(finite, values, np.nan))))
        return float(data["distance"][idx]), float(values[idx])

    def scan_csv(self):
        data = self.line_data()
        lines = ["Index,Distance/A,Offset/A,NICS(iso)/ppm,NICS_zz/ppm"]
        for n, idx in enumerate(data["indices"]):
            iso = data["iso"][n]
            zz = data["zz"][n]
            lines.append(
                f"{idx},{data['distance'][n]:.4f},{data['offsets'][n]:.4f},"
                f"{'' if not np.isfinite(iso) else f'{iso:.4f}'},"
                f"{'' if not np.isfinite(zz) else f'{zz:.4f}'}"
            )
        return "\n".join(lines) + "\n"

    # -- cube export -----------------------------------------------------
    def cube_path(self, component, tag=None):
        return cube_io.cube_path_for(self.filename, component, tag)

    def write_cube(self, component, path=None, plugin_version="0.0.0", tag=None):
        """Write (or overwrite) the cube for *component*; returns its path."""
        if self.is_gridded and not self.is_uniform:
            raise ValueError(
                "the probe grid is unevenly spaced, and a cube file can only "
                "hold a constant step per axis"
            )
        cube, origin, steps = self.grid(component)
        path = path or self.cube_path(component, tag)
        if path is None:
            raise ValueError("no output path — the source file location is unknown")
        axis = self._cube_axis(component)
        axis_mode = self.effective_axis_mode if component == "zz" else None
        label = "NICS_iso" if component == "iso" else "NICS_zz"
        cube_io.write_cube(
            path,
            cube,
            origin,
            steps,
            symbols=self.real_symbols,
            coords=self.real_coords,
            comment=f"MoleditPy ORCA NICS Analyzer: {label} field in ppm (NICS = -sigma)",
            stamp=cube_io.stamp_line(
                plugin_version, component, cube.shape, axis, self.filename, axis_mode
            ),
        )
        return path

    def _cube_axis(self, component):
        """A global NICS_zz axis suitable for cube cache validation."""
        if component != "zz" or not self.probes:
            return None
        if self.effective_axis_mode == "ring":
            # Each probe may use a different nearest-ring normal.
            return None
        return self.axis_for(self.probes[0])

    def cached_cube(self, component, tag=None, plugin_version=None):
        """The cached cube for *component* if one is on disk and still matches."""
        path = self.cube_path(component, tag)
        if not path or not os.path.exists(path):
            return None
        if self.is_gridded and not self.is_uniform:
            return None
        info = cube_io.read_generation_settings(path)
        if plugin_version is not None and info.get("version") != plugin_version:
            return None
        if info.get("component") and info["component"] != component:
            return None
        if self.filename and info.get("version"):
            source_name = info.get("source_name")
            if source_name and source_name != os.path.basename(self.filename):
                return None
            try:
                stat = os.stat(self.filename)
            except OSError:
                return None
            if info.get("source_size") is None or info.get("source_mtime_ns") is None:
                return None
            if (stat.st_size, stat.st_mtime_ns) != (
                info["source_size"],
                info["source_mtime_ns"],
            ):
                return None
        if self.is_gridded:
            try:
                expected_cube, _, _ = self.grid(component)
                expected = expected_cube.shape
            except ValueError:
                expected = None
            if info.get("grid") and expected and tuple(info["grid"]) != tuple(expected):
                return None
            if component == "zz":
                saved_mode = info.get("axis_mode")
                if saved_mode is not None and saved_mode != self.effective_axis_mode:
                    return None
                # Old stamps do not identify non-grid projections, so do not
                # risk reusing a value field made with an unknown axis.
                if saved_mode is None and self.effective_axis_mode != "grid":
                    return None
                expected_axis = self._cube_axis(component)
                saved_axis = info.get("axis")
                if saved_axis is not None and expected_axis is not None:
                    saved_axis = np.asarray(saved_axis, dtype=float)
                    saved_axis /= np.linalg.norm(saved_axis)
                    expected_axis = np.asarray(expected_axis, dtype=float)
                    expected_axis /= np.linalg.norm(expected_axis)
                    if not np.isclose(abs(saved_axis @ expected_axis), 1.0, atol=1e-5):
                        return None
                elif saved_axis is not None or expected_axis is not None:
                    return None
        try:
            stored = cube_io.read_cube(path)
            expected_values, expected_origin, expected_vectors = self.grid(component)
            if (
                stored["data"].shape != expected_values.shape
                or not np.allclose(
                    stored["data"], expected_values, rtol=1e-5, atol=1e-8
                )
                or not np.allclose(stored["origin"], expected_origin, rtol=0, atol=1e-6)
                or not np.allclose(
                    stored["vectors"], expected_vectors, rtol=0, atol=1e-6
                )
            ):
                return None
        except (OSError, ValueError):
            return None
        return path

    def ensure_cube(self, component, plugin_version="0.0.0", tag=None, force=False):
        """Reuse the cached cube, or write it. Returns (path, was_cached)."""
        if not force:
            cached = self.cached_cube(component, tag, plugin_version=plugin_version)
            if cached:
                return cached, True
        return self.write_cube(component, plugin_version=plugin_version, tag=tag), False

    # -- text export -----------------------------------------------------
    def probe_rows(self):
        """Rows for the probe table / CSV, as plain strings and floats."""
        rows = []
        for p in self.probes:
            x, y, z = p["xyz"]
            rows.append(
                {
                    "index": p["idx"],
                    "symbol": p["symbol"],
                    "x": float(x),
                    "y": float(y),
                    "z": float(z),
                    "ring": "-" if p["ring_id"] is None else f"R{p['ring_id'] + 1}",
                    "ring_size": "-" if p["ring"] is None else p["ring"]["size"],
                    "height": p["height"],
                    "in_plane": p["in_plane"],
                    "nics_iso": p["iso"],
                    "nics_zz": p["zz"],
                    "class": p["classification"],
                }
            )
        return rows

    CSV_COLUMNS = (
        ("index", "Index"),
        ("symbol", "Symbol"),
        ("x", "X/A"),
        ("y", "Y/A"),
        ("z", "Z/A"),
        ("ring", "Nearest ring"),
        ("ring_size", "Ring size"),
        ("height", "Height/A"),
        ("in_plane", "Offset/A"),
        ("nics_iso", "NICS(iso)/ppm"),
        ("nics_zz", "NICS_zz/ppm"),
        ("class", "Character"),
    )

    def to_csv(self):
        keys = [k for k, _ in self.CSV_COLUMNS]
        out = [",".join(title for _, title in self.CSV_COLUMNS)]
        for row in self.probe_rows():
            cells = []
            for k in keys:
                v = row[k]
                if v is None:
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            out.append(",".join(cells))
        return "\n".join(out) + "\n"

    def summary_text(self, plugin_version="0.0.0"):
        """Human-readable header shown in the GUI and written into the report."""
        axis_info = f"{self.axis_mode}"
        replaced = self.effective_axis_mode != self.axis_mode
        if replaced:
            axis_info += " -> nearest ring normal"
        if self.probes:
            vec = self.axis_for(self.probes[0])
            norm = np.linalg.norm(vec)
            if np.isfinite(norm) and norm > 1e-12:
                v = vec / norm
                axis_info += f" ({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"
        lines = [
            f"ORCA NICS Analyzer v{plugin_version}",
            f"Source: {os.path.basename(self.filename) if self.filename else '(memory)'}",
            f"ORCA version: {self.parser.data.get('orca_version') or 'unknown'}",
            (
                f"Probes: {len(self.probes)}   Real atoms: {len(self.real_coords)}"
                f"   Rings: {len(self.rings)}"
            ),
            f"Layout: {self.layout['kind']}"
            + (
                f" {'x'.join(str(n) for n in self.layout['shape'])}"
                if self.layout.get("shape") and self.layout["kind"] != "single"
                else ""
            ),
            f"Shielding tensors: {'yes' if self.has_tensors else 'no (isotropic only)'}",
            f"NICS_zz axis: {axis_info}",
        ]
        if replaced and self.has_tensors:
            lines.append(
                "Warning: the axis of the probe layout does not follow the ring "
                "normal, so NICS_zz uses the normal of the ring nearest to each "
                "probe. Choose a manual vector for another direction."
            )
        elif self.has_tensors and self.axis_mode == "grid" and self._grid_axis_tilt:
            lines.append(
                f"Warning: the grid normal is tilted by {self._grid_axis_tilt:.0f} "
                "degrees against the ring normal, so NICS_zz contains an in-plane "
                "part. Choose the nearest ring's normal for the usual NICS_zz."
            )
        for w in self.warnings:
            lines.append(f"Warning: {w}")
        return "\n".join(lines)


def load_field(path, axis_mode="grid"):
    """Convenience: parse *path* and wrap it in a :class:`NicsField`."""
    from .parser import NicsParser

    parser = NicsParser()
    parser.load(path)
    return NicsField(parser, axis_mode=axis_mode)


def export_all(field, folder=None, plugin_version="0.0.0"):
    """Write every exportable artefact for *field* into one folder.

    Returns the list of paths written. Cube export is skipped, with a note in
    the returned list, when the probes do not form a regular grid.
    """
    if folder is None:
        folder = cube_io.cube_dir_for(field.filename)
    if folder is None:
        raise ValueError("no output folder — the source file location is unknown")
    os.makedirs(folder, exist_ok=True)

    base = (
        os.path.splitext(os.path.basename(field.filename))[0]
        if field.filename
        else "nics"
    )
    written = []

    csv_path = os.path.join(folder, f"{base}_NICS_probes.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(field.to_csv())
    written.append(csv_path)

    if field.is_scan:
        scan_path = os.path.join(folder, f"{base}_NICS_scan.csv")
        with open(scan_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(field.scan_csv())
        written.append(scan_path)

    txt_path = os.path.join(folder, f"{base}_NICS_summary.txt")
    with open(txt_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(field.summary_text(plugin_version) + "\n")
    written.append(txt_path)

    if field.is_gridded:
        for component in COMPONENTS:
            if component == "zz" and not field.has_tensors:
                continue
            try:
                written.append(
                    field.write_cube(
                        component,
                        path=os.path.join(folder, f"{base}_NICS_{component}.cube"),
                        plugin_version=plugin_version,
                    )
                )
            except (ValueError, OSError) as e:
                logger.warning(
                    "[orca_nics_analyzer] cube export (%s): %s", component, e
                )
    return written
