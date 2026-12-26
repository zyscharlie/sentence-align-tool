"""Sheet picker and column mapper dialogs (N-way targets)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from i18n import _


class SheetPickerDialog(QDialog):
    def __init__(self, sheet_names: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Select sheets"))
        self.resize(360, 320)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(_("Select one or more sheets to align:")))
        self.list = QListWidget()
        for name in sheet_names:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            self.list.addItem(item)
        layout.addWidget(self.list)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept(self):
        if not self.selected_sheets():
            QMessageBox.warning(self, _("Select sheets"), _("Select at least one sheet."))
            return
        self.accept()

    def selected_sheets(self) -> List[str]:
        out = []
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.checkState() == Qt.Checked:
                out.append(item.text())
        return out


class ColumnMapperDialog(QDialog):
    """Map Excel headers → roles. Supports N-way: src + tgt + many extra targets."""

    CORE_ROLES = [
        ("src", _("Source (required)")),
        ("tgt", _("Target / human spine (required)")),
        ("domain", _("Domain (optional meta)")),
        ("name", _("Name (optional meta)")),
    ]
    DEFAULT_EXTRAS = ["gemini", "gpt"]

    def __init__(self, columns: Sequence[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle(_("Map columns (N-way)"))
        self.resize(480, 420)
        self._columns = list(columns)
        self._extra_combos: List[QComboBox] = []

        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                _("Map spreadsheet columns. tgt is the alignment spine;\\n"
                  "add as many extra target columns (MT / refs) as you need.")
            )
        )

        self.form = QFormLayout()
        self.combos: Dict[str, QComboBox] = {}
        lower = {c.lower(): c for c in columns}

        for role, label in self.CORE_ROLES:
            cb = self._make_combo(optional=(role not in ("src", "tgt")))
            if role in lower:
                cb.setCurrentIndex(cb.findData(lower[role]))
            self.combos[role] = cb
            self.form.addRow(label, cb)

        layout.addLayout(self.form)

        extras_box = QVBoxLayout()
        extras_box.addWidget(QLabel(_("Extra target columns (N-way):")))
        self.extras_form = QFormLayout()
        extras_box.addLayout(self.extras_form)
        btn_row = QHBoxLayout()
        add_btn = QPushButton(_("+ Add target column"))
        add_btn.clicked.connect(self._add_extra)
        btn_row.addWidget(add_btn)
        btn_row.addStretch(1)
        extras_box.addLayout(btn_row)
        layout.addLayout(extras_box)
        self.presegmented = QCheckBox(_("One sentence per line in all text columns (keep gaps)"))
        layout.addWidget(self.presegmented)
        self.precision = QCheckBox(_("Precision mode (slower, review uncertain links)"))
        layout.addWidget(self.precision)

        for name in self.DEFAULT_EXTRAS:
            if name in lower:
                self._add_extra(preselect=lower[name], label=name)
        if not self._extra_combos:
            self._add_extra()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _make_combo(self, optional: bool = True) -> QComboBox:
        cb = QComboBox()
        if optional:
            cb.addItem(_("— none —"), "")
        for col in self._columns:
            cb.addItem(col, col)
        return cb

    def _add_extra(self, preselect: str = "", label: str = ""):
        cb = self._make_combo(optional=True)
        if preselect:
            idx = cb.findData(preselect)
            if idx >= 0:
                cb.setCurrentIndex(idx)
        n = len(self._extra_combos) + 1
        row_label = label or f"target_{n}"
        self.extras_form.addRow(_("Extra #%d (%s)") % (n, row_label), cb)
        self._extra_combos.append(cb)

    def _accept(self):
        m = self.mapping()
        if not m.get("src") or not m.get("tgt"):
            QMessageBox.warning(self, _("Map columns (N-way)"), _("src and tgt are required."))
            return
        if m["src"] == m["tgt"]:
            QMessageBox.warning(self, _("Map columns (N-way)"), _("src and tgt must be different columns."))
            return
        self.accept()

    def mapping(self) -> Dict[str, object]:
        core = {role: self.combos[role].currentData() or "" for role, _ in self.CORE_ROLES}
        extras = []
        for cb in self._extra_combos:
            val = cb.currentData() or ""
            if val and val not in extras and val not in (core["src"], core["tgt"]):
                extras.append(val)
        core["mt_cols"] = extras
        core["presegmented"] = self.presegmented.isChecked()
        core["precision"] = self.precision.isChecked()
        return core