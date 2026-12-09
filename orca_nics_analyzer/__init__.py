"""
MoleditPy ORCA NICS Analyzer
============================
Reads an ORCA output file containing NMR shielding data on ghost atoms and
turns it into NICS numbers, 2D NICS maps and 3D ICSS isosurfaces.

Everything is derived from the ``.out`` alone: ghost probes are identified by
their zero nuclear charge in the ``CARTESIAN COORDINATES (A.U.)`` block, and
the probe layout (single point / plane / volume) is reconstructed
geometrically, so outputs prepared by any means are understood.
"""

import logging
import os

from .parser import read_output_text

logger = logging.getLogger(__name__)

PLUGIN_NAME = "ORCA NICS Analyzer"
PLUGIN_VERSION = "0.8.2"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Analyze NICS data in ORCA output files: single-probe tables, 2D NICS maps "
    "and 3D ICSS isosurfaces, with Gaussian cube export."
)
PLUGIN_CATEGORY = "Analysis"
PLUGIN_TAGS = ["Analysis", "Visualization"]
PLUGIN_DEPENDENCIES = ["PySide6-Essentials", "numpy", "matplotlib", "pyvista"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

_context = None


def _read_output_file(path, parent_widget):
    """Read an ORCA output file, trying the encodings ORCA is seen to emit."""
    try:
        return read_output_text(path)
    except (OSError, ValueError) as exc:
        _warn(parent_widget, "Error Reading File", f"Could not read file:\n{exc}")
        return None


def _warn(parent, title, text):
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.critical(parent, title, text)


def parse_output_file(path, parent_widget):
    """Read and parse *path*; a parser with NICS probes, or None.

    Every failure — unreadable file, no ghost centres, ghosts without
    shieldings — is reported to the user here, so callers only branch on None.
    """
    content = _read_output_file(path, parent_widget)
    if content is None:
        return None

    from .parser import NicsParser

    parser = NicsParser()
    try:
        parser.load_from_memory(content, path)
    except (ValueError, TypeError) as exc:
        logger.warning("[orca_nics_analyzer] parsing output failed: %s", exc)
        _warn(parent_widget, "Invalid ORCA Output", str(exc))
        return None

    from PySide6.QtWidgets import QMessageBox

    if not parser.data["ghost_indices"]:
        QMessageBox.warning(
            parent_widget,
            "No NICS probes found",
            "This output has no ghost atoms with NMR shielding data.\n\n"
            "NICS requires ghost centres (e.g. 'H:') in the geometry "
            "and an NMR job that includes them.",
        )
        return None
    if not parser.data.get("probe_indices"):
        _warn_missing_shieldings(parent_widget)
        return None
    return parser


def _warn_missing_shieldings(parent):
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.warning(
        parent,
        "No NICS shielding data found",
        "This output contains ghost centres, but no matching NMR shielding "
        "values were parsed. Check that the NMR calculation included the ghost "
        "centres in its nuclei selection.",
    )


def open_file(path, context=None):
    """Open an ORCA output in the analyzer window. **Public API.**

    Other plugins (the ORCA Result Analyzer) hand NICS outputs over through
    this function, so its name and signature are a contract. *context* is the
    caller's plugin context and may be omitted: this plugin's own is used.
    Returns True when the file was loaded; problems are shown to the user.
    """
    context = context if context is not None else _context
    if context is None:
        return False
    return _open_file(path, context)


def _open_file(path, context):
    """Parse an ORCA output and load its data into the analyzer window.

    If the window is already open (empty or from a previous file) the existing
    dialog is reused; otherwise a new one is created. Kept under this name for
    ORCA Result Analyzer releases that call it directly.
    """
    mw = context.get_main_window()
    parser = parse_output_file(path, mw)
    if parser is None:
        return False

    existing = context.get_window("nics_analyzer")
    if existing is not None:
        try:
            # Reuse the existing dialog — just swap in the new data.
            existing.load_parser(parser)
            existing.raise_()
            existing.activateWindow()
            return True
        except (RuntimeError, AttributeError) as e:
            logger.warning("[orca_nics_analyzer] reusing previous window: %s", e)

    from .gui import NicsAnalyzerDialog

    dlg = NicsAnalyzerDialog(parser, context, parent=mw)
    context.register_window("nics_analyzer", dlg)
    dlg.show()
    return True


def initialize(context):
    """MoleditPy plugin entry point."""
    global _context
    _context = context

    def open_dialog():
        """Open the analyzer window; let the user pick a file inside it."""
        existing = context.get_window("nics_analyzer")
        if existing is not None:
            try:
                existing.raise_()
                existing.activateWindow()
                return
            except (RuntimeError, AttributeError):
                logger.debug(
                    "[orca_nics_analyzer] failed to raise existing window",
                    exc_info=True,
                )

        mw = context.get_main_window()
        from .gui import NicsAnalyzerDialog

        dlg = NicsAnalyzerDialog(None, context, parent=mw)
        context.register_window("nics_analyzer", dlg)
        dlg.show()

    context.add_menu_action("Extensions/ORCA NICS Analyzer...", open_dialog)

    def on_reset():
        win = context.get_window("nics_analyzer")
        if win is not None:
            if getattr(win, "_loading_structure", False) is True:
                return
            try:
                win.close()
            except (RuntimeError, AttributeError) as e:
                logger.warning("[orca_nics_analyzer] reset close: %s", e)

    if hasattr(context, "register_document_reset_handler"):
        context.register_document_reset_handler(on_reset)


def run(mw=None):  # pragma: no cover - host convenience entry point
    """Alternative entry point used when the host runs the plugin directly."""
    if _context is not None:
        from PySide6.QtWidgets import QFileDialog

        path, _ = QFileDialog.getOpenFileName(
            _context.get_main_window(),
            "Open ORCA Output with NICS Data",
            "",
            "ORCA Output (*.out *.log);;All Files (*)",
        )
        if path and os.path.exists(path):
            _open_file(path, _context)
