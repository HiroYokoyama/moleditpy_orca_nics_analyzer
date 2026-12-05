"""Probe table: every ghost centre with its NICS values, and 3D spheres.

While the tab is on show, each probe can be drawn in the host's 3D view as a
semi-transparent sphere coloured by its NICS value. One colour scale (component,
colormap and range) colours both the spheres and the table's NICS cells.

A model/view table rather than QTableWidget: a volume grid carries tens of
thousands of probes, and one QTableWidgetItem per cell (x 12 columns) makes
building — and rebuilding on every NICS_zz axis change — take seconds.
"""

import logging
import os

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QSortFilterProxyModel, Qt
from PySide6.QtGui import QBrush, QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

try:
    import pyvista as pv
except ImportError:  # pyvista is an optional dependency
    pv = None

from .analysis import NicsField
from .map2d_tab import COLORMAPS
from .tab_util import is_current_tab

logger = logging.getLogger(__name__)

#: Fallback ramp endpoints for the NICS cells when matplotlib is missing.
_DIATROPIC = QColor(60, 110, 200)
_PARATROPIC = QColor(200, 70, 60)

#: Samples taken from a colormap for the table cells.
_LUT_SIZE = 256

#: Host-viewer actor name of the probe spheres.
ACTOR_PROBE_SPHERES = "nics_probe_spheres"

#: Above this many probes the spheres are not drawn: a volume grid is read
#: through its isosurfaces (3D ICSS tab), not as thousands of balls.
MAX_SPHERES = 5000

#: Role carrying a cell's raw value, which the proxy sorts on.
SORT_ROLE = Qt.ItemDataRole.UserRole


def colormap_lut(name):
    """*name* sampled into QColors, or None when matplotlib cannot supply it."""
    try:
        from matplotlib import colormaps as mpl_colormaps

        cmap = mpl_colormaps[name]
    except (ImportError, KeyError):
        try:
            import matplotlib.pyplot as plt

            cmap = plt.get_cmap(name)
        except (ImportError, ValueError):
            return None
    colours = []
    for i in range(_LUT_SIZE):
        r, g, b, _ = cmap(i / (_LUT_SIZE - 1))
        colours.append(QColor(round(r * 255), round(g * 255), round(b * 255)))
    return colours


def nics_colour(value, span, lut=None):
    """The colour of *value* on the scale -span..+span, or None."""
    if value is None or span <= 0 or not np.isfinite(value):
        return None
    frac = max(-1.0, min(1.0, float(value) / span))
    if lut:
        return lut[round((frac + 1.0) / 2.0 * (len(lut) - 1))]
    # Without matplotlib: blue for diatropic, red for paratropic, pale near zero.
    base = _PARATROPIC if frac > 0 else _DIATROPIC
    return QColor(base.red(), base.green(), base.blue(), int(180 * abs(frac)))


def text_brush(background):
    """Black or white text, whichever reads on *background*."""
    if background is None or background.alpha() < 128:
        return None
    luma = (
        0.299 * background.red()
        + 0.587 * background.green()
        + 0.114 * background.blue()
    )
    return QBrush(QColor("black") if luma > 140 else QColor("white"))


def _sort_key(value):
    """Missing values ("-" or None) first, then numbers by value, then text."""
    if value is None or value == "-":
        return (0, 0.0, "")
    if isinstance(value, (int, float)):
        return (1, float(value), "")
    return (2, 0.0, str(value))


class ProbeTableModel(QAbstractTableModel):
    """The rows of :meth:`NicsField.probe_rows`, formatted on demand."""

    HEADERS = tuple(title for _, title in NicsField.CSV_COLUMNS)
    KEYS = tuple(key for key, _ in NicsField.CSV_COLUMNS)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []
        self._span = 0.0
        self._lut = None
        self.colour = True

    def set_rows(self, rows):
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def set_scale(self, span, lut):
        """Colour the NICS cells on -span..+span with *lut* (None: fallback)."""
        self._span = float(span)
        self._lut = lut
        self._colours_changed()

    def set_colour(self, enabled):
        self.colour = bool(enabled)
        self._colours_changed()

    def _colours_changed(self):
        if self._rows:
            self.dataChanged.emit(
                self.index(0, 0),
                self.index(len(self._rows) - 1, len(self.KEYS) - 1),
                [Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole],
            )

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self._rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.KEYS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return str(section + 1)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        key = self.KEYS[index.column()]
        value = self._rows[index.row()][key]
        if role == Qt.ItemDataRole.DisplayRole:
            if value is None:
                return "-"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)
        if role == SORT_ROLE:
            return value
        if role == Qt.ItemDataRole.TextAlignmentRole and isinstance(value, float):
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if (
            role in (Qt.ItemDataRole.BackgroundRole, Qt.ItemDataRole.ForegroundRole)
            and self.colour
            and key in ("nics_iso", "nics_zz")
        ):
            colour = nics_colour(value, self._span, self._lut)
            if role == Qt.ItemDataRole.BackgroundRole:
                return None if colour is None else QBrush(colour)
            return text_brush(colour)
        return None


class _ProbeSortProxy(QSortFilterProxyModel):
    """Sorts on the raw value, so "-10" lands before "-9"."""

    def lessThan(self, left, right):
        return _sort_key(left.data(SORT_ROLE)) < _sort_key(right.data(SORT_ROLE))


class ProbeTab(QWidget):
    """Sortable table of probes, with CSV copy/export and 3D spheres."""

    HEADERS = ProbeTableModel.HEADERS

    def __init__(self, field, parent=None, plotter_getter=None):
        super().__init__(parent)
        self.field = field
        self._plotter_getter = plotter_getter
        #: The range the user typed; the Auto span never overwrites it.
        self.manual_span = 10.0
        #: Kept for outputs without tensors, which cannot show the choice.
        self._saved_component = "zz"
        self._lut = None
        self._lut_name = None
        # No drawing until the dialog has the tab in place and the molecule
        # loaded; it calls draw_spheres itself then.
        self._ui_ready = False
        self._build_ui()
        self.refresh()
        self._ui_ready = True

    def _build_ui(self):
        layout = QVBoxLayout(self)

        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.model = ProbeTableModel(self)
        self.proxy = _ProbeSortProxy(self)
        self.proxy.setSourceModel(self.model)

        self.table = QTableView(self)
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        # No sort until a header is clicked: probe order is the file's order.
        self.table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)

        row = QHBoxLayout()
        self.colour_chk = QCheckBox("Colour by value")
        self.colour_chk.setChecked(True)
        self.colour_chk.toggled.connect(self.model.set_colour)
        row.addWidget(self.colour_chk)
        row.addStretch(1)

        copy_btn = QPushButton("Copy CSV")
        copy_btn.clicked.connect(self.copy_csv)
        row.addWidget(copy_btn)

        save_btn = QPushButton("Export CSV...")
        save_btn.clicked.connect(self.export_csv)
        row.addWidget(save_btn)
        layout.addLayout(row)

        layout.addLayout(self._build_scale_row())
        layout.addWidget(self._build_sphere_box())

    def _build_scale_row(self):
        """Component, colormap and range: shared by the table and the spheres."""
        row = QHBoxLayout()
        row.addWidget(QLabel("Colour:"))
        self.sphere_component_combo = QComboBox()
        self.sphere_component_combo.addItem("NICS_zz", "zz")
        self.sphere_component_combo.addItem("NICS(iso)", "iso")
        if not self.field.has_tensors:
            # Only the isotropic value exists; nothing to choose.
            self.sphere_component_combo.setCurrentIndex(1)
            self.sphere_component_combo.setEnabled(False)
        self.sphere_component_combo.setToolTip(
            "Which NICS value sets the colours of the spheres and the range."
        )
        self.sphere_component_combo.currentIndexChanged.connect(
            self._on_component_changed
        )
        row.addWidget(self.sphere_component_combo)

        row.addWidget(QLabel("Colormap:"))
        self.sphere_cmap = QComboBox()
        self.sphere_cmap.addItems(COLORMAPS)
        if "seismic" in COLORMAPS:
            self.sphere_cmap.setCurrentText("seismic")
        self.sphere_cmap.currentTextChanged.connect(self._on_scale_changed)
        row.addWidget(self.sphere_cmap)

        row.addWidget(QLabel("Range \u00b1"))
        self.sphere_range = QDoubleSpinBox()
        self.sphere_range.setRange(0.01, 1000.0)
        self.sphere_range.setDecimals(2)
        self.sphere_range.setSingleStep(1.0)
        self.sphere_range.setSuffix(" ppm")
        self.sphere_range.setValue(self.manual_span)
        self.sphere_range.setEnabled(False)
        self.sphere_range.valueChanged.connect(self._on_sphere_range_changed)
        row.addWidget(self.sphere_range)

        self.sphere_auto_range = QCheckBox("Auto")
        self.sphere_auto_range.setChecked(True)
        self.sphere_auto_range.setToolTip(
            "Colour range \u00b1 the largest |NICS| of the chosen component."
        )
        self.sphere_auto_range.toggled.connect(self._on_sphere_auto_toggled)
        row.addWidget(self.sphere_auto_range)
        row.addStretch(1)
        return row

    def _build_sphere_box(self):
        box = QGroupBox("3D spheres")
        row = QHBoxLayout(box)

        self.show_spheres = QCheckBox("Show in 3D")
        self.show_spheres.setChecked(True)
        self.show_spheres.setToolTip(
            "Draw a semi-transparent sphere at every probe in the 3D viewer, "
            "coloured on the scale above."
        )
        self.show_spheres.toggled.connect(self._on_sphere_control_changed)
        row.addWidget(self.show_spheres)

        row.addWidget(QLabel("Opacity:"))
        self.sphere_opacity = QSpinBox()
        self.sphere_opacity.setRange(5, 100)
        self.sphere_opacity.setSingleStep(5)
        self.sphere_opacity.setSuffix(" %")
        self.sphere_opacity.setValue(50)
        self.sphere_opacity.valueChanged.connect(self._on_sphere_control_changed)
        row.addWidget(self.sphere_opacity)

        row.addWidget(QLabel("Radius:"))
        self.sphere_radius = QDoubleSpinBox()
        self.sphere_radius.setRange(0.05, 3.0)
        self.sphere_radius.setSingleStep(0.05)
        self.sphere_radius.setDecimals(2)
        self.sphere_radius.setSuffix(" \u00c5")
        self.sphere_radius.setValue(0.35)
        self.sphere_radius.valueChanged.connect(self._on_sphere_control_changed)
        row.addWidget(self.sphere_radius)

        self.sphere_status = QLabel()
        self.sphere_status.setWordWrap(True)
        row.addWidget(self.sphere_status, 1)
        return box

    # -- data ------------------------------------------------------------
    def refresh(self):
        rows = self.field.probe_rows()
        self.model.set_rows(rows)
        # Sizing to contents measures every row; a sample says as much.
        if len(rows) <= 2000:
            self.table.resizeColumnsToContents()
        else:
            self.table.horizontalHeader().setDefaultSectionSize(90)
        self.info.setText(self._summary(rows))
        self.update_table_scale()
        self.draw_spheres()

    def update_table_scale(self):
        """Give the table the spheres' colormap and range."""
        name = self.sphere_cmap.currentText()
        if self._lut_name != name:
            self._lut = colormap_lut(name)
            self._lut_name = name
        self.model.set_scale(self.sphere_span(), self._lut)

    def cell_text(self, row, column):
        """The text shown at (*row*, *column*) of the table, as sorted on screen."""
        return self.proxy.index(row, column).data(Qt.ItemDataRole.DisplayRole)

    def cell_value(self, row, column):
        """The raw value at (*row*, *column*) of the table, as sorted on screen."""
        return self.proxy.index(row, column).data(SORT_ROLE)

    def _summary(self, rows):
        zz = [r["nics_zz"] for r in rows if r["nics_zz"] is not None]
        iso = [r["nics_iso"] for r in rows if r["nics_iso"] is not None]
        parts = [f"{len(rows)} probe(s)"]
        if iso:
            parts.append(f"NICS(iso) {min(iso):+.2f} to {max(iso):+.2f} ppm")
        if zz:
            parts.append(f"NICS_zz {min(zz):+.2f} to {max(zz):+.2f} ppm")
        else:
            parts.append("no shielding tensors in this output — isotropic values only")
        return "   |   ".join(parts)

    # -- 3D spheres --------------------------------------------------------
    def sphere_component(self):
        """The chosen component; ``"iso"`` whenever the output has no tensors."""
        if not self.field.has_tensors:
            return "iso"
        return self.sphere_component_combo.currentData() or "zz"

    def sphere_values(self):
        """NICS value per probe for the sphere colours; missing ones are NaN."""
        return self.field.values(self.sphere_component())

    def auto_span(self):
        values = self.sphere_values()
        finite = np.abs(values[np.isfinite(values)])
        peak = float(finite.max()) if finite.size else 0.0
        return peak if peak > 0 else 1.0

    def sphere_span(self):
        if self.sphere_auto_range.isChecked():
            return self.auto_span()
        return float(self.sphere_range.value())

    def apply_settings(self, settings):
        """Set the sphere controls from saved preferences, without drawing."""
        controls = (
            self.show_spheres,
            self.sphere_component_combo,
            self.sphere_cmap,
            self.sphere_opacity,
            self.sphere_radius,
            self.sphere_range,
            self.sphere_auto_range,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            self.show_spheres.setChecked(bool(settings["probe_spheres"]))
            self._saved_component = settings["probe_component"]
            if self.field.has_tensors:
                index = self.sphere_component_combo.findData(
                    settings["probe_component"]
                )
                if index >= 0:
                    self.sphere_component_combo.setCurrentIndex(index)
            if settings["probe_colormap"] in COLORMAPS:
                self.sphere_cmap.setCurrentText(settings["probe_colormap"])
            self.sphere_opacity.setValue(round(settings["probe_opacity"] * 100))
            self.sphere_radius.setValue(float(settings["probe_radius"]))
            self.manual_span = float(settings["probe_range"])
            self.sphere_auto_range.setChecked(bool(settings["probe_auto_range"]))
            self._sync_range_spin()
        finally:
            for control in controls:
                control.blockSignals(False)
        self.update_table_scale()

    def settings_values(self):
        return {
            "probe_spheres": self.show_spheres.isChecked(),
            "probe_component": self.sphere_component_combo.currentData()
            if self.field.has_tensors
            else self._saved_component,
            "probe_colormap": self.sphere_cmap.currentText(),
            "probe_opacity": self.sphere_opacity.value() / 100.0,
            "probe_radius": self.sphere_radius.value(),
            "probe_range": self.manual_span,
            "probe_auto_range": self.sphere_auto_range.isChecked(),
        }

    def _sync_range_spin(self):
        """Show the span in use; editable only while Auto is off."""
        auto = self.sphere_auto_range.isChecked()
        self.sphere_range.setEnabled(not auto)
        self.sphere_range.blockSignals(True)
        self.sphere_range.setValue(self.auto_span() if auto else self.manual_span)
        self.sphere_range.blockSignals(False)

    def _on_sphere_auto_toggled(self, _checked):
        self._sync_range_spin()
        self._on_scale_changed()

    def _on_sphere_range_changed(self, value):
        if not self.sphere_auto_range.isChecked():
            self.manual_span = float(value)
        self._on_scale_changed()

    def _on_component_changed(self, *_):
        if self.sphere_auto_range.isChecked():
            self._sync_range_spin()
        self._on_scale_changed()

    def _on_scale_changed(self, *_):
        self.update_table_scale()
        self.draw_spheres()

    def _on_sphere_control_changed(self, *_):
        self.draw_spheres()

    def _plotter(self):
        if self._plotter_getter is None:
            return None
        try:
            return self._plotter_getter()
        except (RuntimeError, AttributeError) as e:  # host window torn down
            logger.warning("[orca_nics_analyzer] no plotter: %s", e)
            return None

    def remove_spheres(self, plotter=None):
        plotter = plotter if plotter is not None else self._plotter()
        if plotter is None:
            return
        try:
            plotter.remove_actor(ACTOR_PROBE_SPHERES)
        except (KeyError, RuntimeError, AttributeError) as e:
            logger.debug("[orca_nics_analyzer] remove probe spheres: %s", e)

    def sphere_mesh(self):
        """One glyph mesh: a sphere at every probe carrying its NICS value."""
        cloud = pv.PolyData(np.asarray(self.field.probe_coords, dtype=float))
        cloud["NICS"] = self.sphere_values()
        ball = pv.Sphere(radius=1.0, theta_resolution=20, phi_resolution=20)
        return cloud.glyph(
            geom=ball, scale=False, orient=False, factor=self.sphere_radius.value()
        )

    def draw_spheres(self, force=False):
        """Redraw the probe spheres, when this tab is the one on show."""
        if not self._ui_ready or (not force and not is_current_tab(self)):
            return
        if pv is None:
            self.sphere_status.setText("pyvista is not installed.")
            return
        plotter = self._plotter()
        if plotter is None:
            return
        self.remove_spheres(plotter)
        n = len(self.field.probe_coords)
        if self.sphere_auto_range.isChecked():
            self._sync_range_spin()
        if not self.show_spheres.isChecked() or n == 0:
            self.sphere_status.setText("")
            self._render(plotter)
            return
        if n > MAX_SPHERES:
            self.sphere_status.setText(
                f"{n} probes: too many for spheres; use the 3D ICSS tab."
            )
            self._render(plotter)
            return
        span = self.sphere_span()
        title = "NICS_zz / ppm" if self.sphere_component() == "zz" else "NICS / ppm"
        try:
            plotter.add_mesh(
                self.sphere_mesh(),
                scalars="NICS",
                cmap=self.sphere_cmap.currentText(),
                clim=(-span, span),
                opacity=self.sphere_opacity.value() / 100.0,
                nan_color="lightgray",
                smooth_shading=True,
                name=ACTOR_PROBE_SPHERES,
                reset_camera=False,
                show_scalar_bar=True,
                scalar_bar_args={"title": title},
            )
        except (RuntimeError, ValueError, TypeError) as e:
            logger.warning("[orca_nics_analyzer] probe spheres: %s", e)
            self.sphere_status.setText(f"Could not draw the spheres: {e}")
            return
        self.sphere_status.setText("")
        self._render(plotter)

    @staticmethod
    def _render(plotter):
        try:
            plotter.render()
        except (RuntimeError, AttributeError) as e:
            logger.debug("[orca_nics_analyzer] render: %s", e)

    # -- export ----------------------------------------------------------
    def copy_csv(self):
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.field.to_csv())

    def export_csv(self):
        default = ""
        if self.field.filename:
            base = os.path.splitext(self.field.filename)[0]
            default = f"{base}_NICS_probes.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Export probe table", default, "CSV (*.csv);;All Files (*)"
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(self.field.to_csv())
        except OSError as e:
            logger.warning("[orca_nics_analyzer] CSV export: %s", e)
            QMessageBox.critical(
                self, "Export failed", f"Could not write the file:\n{e}"
            )
