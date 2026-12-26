"""Main window: open → map → align → edit → save."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QShortcut,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QAction,
    QComboBox,
    QMenuBar,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from align.excel import write_sheet
from align.pipeline import AlignConfig, align_workbook
from gui.dialogs import ColumnMapperDialog, SheetPickerDialog
from gui.editor import AlignEditor
from i18n import _, set_language, current_lang, available_languages

logger = logging.getLogger(__name__)


class AlignWorker(QThread):
    progress = pyqtSignal(str, float)
    finished_ok = pyqtSignal(dict, dict)
    failed = pyqtSignal(str)

    def __init__(self, path: str, sheets: List[str], config: AlignConfig):
        super().__init__()
        self.path = path
        self.sheets = sheets
        self.config = config

    def run(self):
        try:
            def cb(msg, frac):
                self.progress.emit(msg, frac)

            results, stats = align_workbook(
                self.path, self.sheets, self.config, progress=cb
            )
            self.finished_ok.emit(results, stats)
        except Exception as e:
            logger.exception("align failed")
            self.failed.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._lang = "en"
        self.setWindowTitle(_("Super-cool N-way Sentence Aligner for Corpus Cleaning"))
        self.resize(1400, 860)
        self._path: Optional[str] = None
        self._results: Dict[str, pd.DataFrame] = {}
        self._stats: dict = {}
        self._worker: Optional[AlignWorker] = None
        self._progress: Optional[QProgressDialog] = None

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self._build_menu()

        QShortcut(QKeySequence("Ctrl+S"), self, self.save)
        QShortcut(QKeySequence("Ctrl+O"), self, self.open_file)

        self.status.showMessage(_("Open an Excel file to begin (Ctrl+O)"))

    def _build_menu(self):
        menubar = self.menuBar()
        # ── File ──
        file_menu = menubar.addMenu(_("File"))
        act_open = QAction(_("Open Excel…"), self)
        act_open.triggered.connect(self.open_file)
        act_save = QAction(_("Save Aligned Excel…"), self)
        act_save.triggered.connect(self.save)
        act_quit = QAction(_("Quit"), self)
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_open)
        file_menu.addAction(act_save)
        file_menu.addSeparator()
        file_menu.addAction(act_quit)

        # ── Align ──
        run_menu = menubar.addMenu(_("Align"))
        act_run = QAction(_("Run alignment on file…"), self)
        act_run.triggered.connect(self.open_file)
        run_menu.addAction(act_run)

        # ── Language ──
        lang_menu = menubar.addMenu(_("Language"))
        self._lang_actions = {}
        for lang_info in available_languages():
            code = lang_info["code"]
            name = lang_info["native"]
            act = QAction(name, self)
            act.setCheckable(True)
            if code == current_lang():
                act.setChecked(True)
            act.triggered.connect(lambda checked, c=code: self._switch_lang(c))
            lang_menu.addAction(act)
            self._lang_actions[code] = act

        # ── Help ──
        help_menu = menubar.addMenu(_("Help"))
        act_keys = QAction(_("Keyboard shortcuts"), self)
        act_keys.triggered.connect(self._show_shortcuts)
        help_menu.addAction(act_keys)

    def _switch_lang(self, code: str):
        set_language(code)
        # Update menu checkmarks
        for c, act in self._lang_actions.items():
            act.setChecked(c == code)
        # Retranslate UI
        self._retranslate()

    def _retranslate(self):
        """Refresh all translatable strings in the UI."""
        self.setWindowTitle(_("Super-cool N-way Sentence Aligner for Corpus Cleaning"))
        # Rebuild menus (simplest way to refresh all menu strings)
        mb = self.menuBar()
        mb.clear()
        self._build_menu()
        # Refresh status
        if self.tabs.count() == 0:
            self.status.showMessage(_("Open an Excel file to begin (Ctrl+O)"))
        else:
            first_stats = next(iter(self._stats.get("sheets", {}).values()), {})
            rate = self._stats.get("review_rate", 0) * 100
            fails = self._stats.get("integrity_failures", 0)
            msg = _("Done: %d rows | review %d (%.1f%%) | integrity failures %d") % (
                self._stats.get("n_rows", 0),
                self._stats.get("review_rows", 0),
                rate,
                fails,
            )
            self.status.showMessage(msg)

    def _show_shortcuts(self):
        QMessageBox.information(
            self,
            _("Shortcuts"),
            _("Ctrl+O  Open\\n"
              "Ctrl+S  Save\\n"
              "Ctrl+1  Merge selected rows\\n"
              "Ctrl+2  Insert split marker ✂\\n"
              "Ctrl+Space  Confirm split\\n"
              "Ctrl+3  Insert blank row\\n"
              "Ctrl+Del  Delete rows\\n"
              "Ctrl+Z / Ctrl+Y  Undo / Redo\\n"
              "F3 / F4  Next / prev review row\\n"),
        )

    def open_file(self):
        path, selected_filter = QFileDialog.getOpenFileName(
            self,
            _("Open Excel"),
            str(Path.home()),
            _("Excel (*.xlsx *.xls)"),
        )
        if not path:
            return
        try:
            xl = pd.ExcelFile(path)
            sheets = xl.sheet_names
        except Exception as e:
            QMessageBox.critical(self, _("Open failed"), str(e))
            return

        picker = SheetPickerDialog(sheets, self)
        if picker.exec_() != picker.Accepted:
            return
        selected = picker.selected_sheets()

        # Union of columns across selected sheets for mapping
        cols = []
        seen = set()
        for s in selected:
            df = pd.read_excel(path, sheet_name=s, nrows=0)
            for c in df.columns:
                if c not in seen:
                    seen.add(c)
                    cols.append(str(c))
        mapper = ColumnMapperDialog(cols, self)
        if mapper.exec_() != mapper.Accepted:
            return
        mapping = mapper.mapping()

        config = AlignConfig(
            src_col=mapping["src"],
            tgt_col=mapping["tgt"],
            presegmented=mapping["presegmented"],
            precision=mapping["precision"],
            mt_cols=list(mapping.get("mt_cols") or []),
            meta_cols=[c for c in (mapping.get("domain"), mapping.get("name")) if c],
        )
        self._path = path
        self._start_align(path, selected, config)

    def _start_align(self, path: str, sheets: List[str], config: AlignConfig):
        self._progress = QProgressDialog(_("Aligning…"), _("Cancel"), 0, 100, self)
        self._progress.setWindowModality(Qt.WindowModal)
        self._progress.setMinimumDuration(0)
        self._progress.setValue(0)
        self._progress.show()

        self._worker = AlignWorker(path, sheets, config)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_aligned)
        self._worker.failed.connect(self._on_failed)
        self._progress.canceled.connect(self._worker.terminate)
        self._worker.start()

    def _on_progress(self, msg: str, frac: float):
        if self._progress:
            self._progress.setLabelText(msg)
            self._progress.setValue(int(frac * 100))
        self.status.showMessage(msg)

    def _on_aligned(self, results: dict, stats: dict):
        if self._progress:
            self._progress.close()
            self._progress = None
        self._results = results
        self._stats = stats
        self.tabs.clear()
        for sheet, df in results.items():
            sheet_stats = stats.get("sheets", {}).get(sheet, {})
            text_cols = ["src", "tgt", *sheet_stats.get("mt_cols", [])]
            editor = AlignEditor()
            editor.set_dataframe(df, text_cols=text_cols)
            editor.status_changed.connect(
                lambda m, s=sheet: self.status.showMessage(f"[{s}] {m}")
            )
            self.tabs.addTab(editor, sheet)

        rate = stats.get("review_rate", 0) * 100
        fails = stats.get("integrity_failures", 0)
        msg = _("Done: %d rows | review %d (%.1f%%) | integrity failures %d") % (
            stats.get("n_rows", 0),
            stats.get("review_rows", 0),
            rate,
            fails,
        )
        self.status.showMessage(msg)
        if rate > 5.0:
            QMessageBox.warning(
                self,
                _("Review rate high"),
                _("Review rows are %.1f%% of output (target ≤5%%).\\n"
                  "Use F3 to jump between flagged rows and merge/split as needed.") % rate,
            )
        if fails:
            QMessageBox.warning(
                self,
                _("Integrity"),
                _("%d document(s) failed reconstructibility checks.\\n"
                  "Those rows are flagged for review.") % fails,
            )
        ans = QMessageBox.question(
            self,
            _("Alignment complete"),
            _("Alignment finished.\\n\\nSave the Excel now? You can keep editing afterward."),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if ans == QMessageBox.Yes:
            self.save()

    def _on_failed(self, err: str):
        if self._progress:
            self._progress.close()
            self._progress = None
        QMessageBox.critical(self, _("Alignment failed"), err)

    def save(self):
        if self.tabs.count() == 0:
            QMessageBox.information(self, _("Save"), _("Nothing to save yet."))
            return
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            _("Save aligned Excel"),
            str(Path(self._path).with_name(
                Path(self._path).stem + "_aligned.xlsx"
            )) if self._path else "aligned.xlsx",
            "Excel (*.xlsx)",
        )
        if not path:
            return
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                for i in range(self.tabs.count()):
                    name = self.tabs.tabText(i)
                    editor: AlignEditor = self.tabs.widget(i)
                    df = editor.get_dataframe()
                    write_sheet(writer, df, name)
            self.status.showMessage(_("Wrote %s") % path)
            QMessageBox.information(self, _("Saved"), _("Wrote %s") % path)
        except Exception as e:
            QMessageBox.critical(self, _("Save failed"), str(e))


def run_app(argv=None):
    argv = argv or sys.argv
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    app = QApplication(argv)
    app.setApplicationName(_("Super-cool N-way Sentence Aligner for Corpus Cleaning"))
    win = MainWindow()
    win.show()
    from PyQt5.QtCore import QTimer

    if len(argv) > 1 and argv[1].endswith((".xlsx", ".xls")):
        path = argv[1]

        def _open_arg():
            win._path = path
            try:
                xl = pd.ExcelFile(path)
                sheets = xl.sheet_names
            except Exception as e:
                QMessageBox.critical(win, _("Open failed"), str(e))
                return
            picker = SheetPickerDialog(sheets, win)
            if picker.exec_() != picker.Accepted:
                return
            selected = picker.selected_sheets()
            cols, seen = [], set()
            for s in selected:
                df = pd.read_excel(path, sheet_name=s, nrows=0)
                for c in df.columns:
                    if c not in seen:
                        seen.add(c)
                        cols.append(str(c))
            mapper = ColumnMapperDialog(cols, win)
            if mapper.exec_() != mapper.Accepted:
                return
            mapping = mapper.mapping()
            config = AlignConfig(
                src_col=mapping["src"],
                tgt_col=mapping["tgt"],
                presegmented=mapping["presegmented"],
                precision=mapping["precision"],
                mt_cols=list(mapping.get("mt_cols") or []),
                meta_cols=[c for c in (mapping.get("domain"), mapping.get("name")) if c],
            )
            win._start_align(path, selected, config)

        QTimer.singleShot(200, _open_arg)
    else:
        QTimer.singleShot(300, win.open_file)
    return app.exec_()