"""The open-a-file entry path: encodings, guards and window handling."""

from unittest.mock import MagicMock, patch

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PySide6.QtWidgets")

import orca_nics_analyzer as plugin

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture
def opened(fake_context):
    """Open a file through the plugin and yield the dialog that was registered."""
    created = []

    def _open(path):
        with patch("orca_nics_analyzer.gui.NicsAnalyzerDialog.show"):
            plugin._open_file(path, fake_context)
        for call in fake_context.register_window.call_args_list:
            if call.args[1] is not None:
                created.append(call.args[1])
        return created[-1] if created else None

    yield _open
    for dialog in created:
        dialog.close()


class TestReadFile:
    def test_reads_utf8(self, tmp_path):
        path = tmp_path / "a.out"
        path.write_text("hello", encoding="utf-8")
        assert plugin._read_output_file(str(path), None) == "hello"

    def test_reads_utf16(self, tmp_path):
        path = tmp_path / "a.out"
        path.write_text("hello", encoding="utf-16")
        assert "hello" in plugin._read_output_file(str(path), None)

    def test_undecodable_bytes_do_not_raise(self, tmp_path):
        path = tmp_path / "a.out"
        path.write_bytes(b"ok \xff\xfe\x00 more")
        assert plugin._read_output_file(str(path), None) is not None

    def test_missing_file_reports_an_error(self, tmp_path):
        with patch("orca_nics_analyzer._warn") as warn:
            assert plugin._read_output_file(str(tmp_path / "nope.out"), None) is None
        assert warn.called


class TestOpenFile:
    def test_opens_a_dialog_and_registers_it(self, opened, volume_out, fake_context):
        dialog = opened(volume_out)
        assert dialog is not None
        fake_context.register_window.assert_any_call("nics_analyzer", dialog)

    def test_output_without_probes_is_refused(self, no_ghosts_out, fake_context):
        with patch("PySide6.QtWidgets.QMessageBox.warning") as warn:
            plugin._open_file(no_ghosts_out, fake_context)
        assert warn.called
        assert "No NICS probes" in warn.call_args.args[1]

    def test_ghosts_without_shieldings_are_refused(self, tmp_path, fake_context):
        path = tmp_path / "ghosts_only.out"
        path.write_text(
            "CARTESIAN COORDINATES (ANGSTROEM)\n"
            "---------------------------------\n"
            "  C      0.000000    0.000000    0.000000\n"
            "  H:     0.000000    0.000000    1.000000\n\n",
            encoding="utf-8",
        )
        with patch("orca_nics_analyzer._warn_missing_shieldings") as warn:
            plugin._open_file(str(path), fake_context)
        warn.assert_called_once()
        fake_context.register_window.assert_not_called()

    def test_a_previous_window_is_reused(self, opened, volume_out, fake_context):
        previous = MagicMock()
        fake_context.get_window.return_value = previous
        opened(volume_out)
        previous.load_parser.assert_called_once()

    def test_a_previous_window_that_fails_to_load_is_survived(
        self, opened, volume_out, fake_context
    ):
        """A window from an earlier document may already be a dead C++ object."""
        previous = MagicMock()
        previous.load_parser.side_effect = RuntimeError("already deleted")
        fake_context.get_window.return_value = previous
        assert opened(volume_out) is not None

    def test_unreadable_file_opens_nothing(self, tmp_path, fake_context):
        with patch("orca_nics_analyzer._warn"):
            plugin._open_file(str(tmp_path / "nope.out"), fake_context)
        fake_context.register_window.assert_not_called()


class TestMenuAction:
    def _callback(self, context):
        plugin.initialize(context)
        return context.add_menu_action.call_args.args[1]

    def test_menu_action_opens_empty_dialog(self, fake_context):
        callback = self._callback(fake_context)
        with patch("orca_nics_analyzer.gui.NicsAnalyzerDialog.show"):
            callback()
        fake_context.register_window.assert_called_once()
        assert fake_context.register_window.call_args.args[0] == "nics_analyzer"

    def test_menu_action_activates_existing_dialog(self, fake_context):
        callback = self._callback(fake_context)
        previous = MagicMock()
        fake_context.get_window.return_value = previous
        callback()
        previous.raise_.assert_called_once()
        previous.activateWindow.assert_called_once()


class TestPublicOpenFile:
    """``open_file`` is what the ORCA Result Analyzer calls; keep its contract."""

    def test_uses_the_given_context(self, volume_out, fake_context):
        with patch("orca_nics_analyzer.gui.NicsAnalyzerDialog.show"):
            assert plugin.open_file(volume_out, fake_context) is True
        dialogs = [c.args[1] for c in fake_context.register_window.call_args_list]
        assert dialogs and dialogs[-1] is not None
        dialogs[-1].close()

    def test_falls_back_to_the_plugins_own_context(
        self, volume_out, fake_context, monkeypatch
    ):
        monkeypatch.setattr(plugin, "_context", fake_context)
        with patch("orca_nics_analyzer.gui.NicsAnalyzerDialog.show"):
            assert plugin.open_file(volume_out) is True
        fake_context.register_window.call_args_list[-1].args[1].close()

    def test_without_any_context_does_nothing(self, volume_out, monkeypatch):
        monkeypatch.setattr(plugin, "_context", None)
        assert plugin.open_file(volume_out) is False

    def test_an_unreadable_file_returns_false(self, tmp_path, fake_context):
        with patch("orca_nics_analyzer._warn"):
            assert plugin.open_file(str(tmp_path / "nope.out"), fake_context) is False
