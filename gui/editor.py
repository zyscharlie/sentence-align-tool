"""Alignment table editor with merge/split/undo and review navigation."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor, QKeySequence
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QShortcut,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from i18n import _

SEGMENT_MARKER = " ✂ "

TEXT_COLS_DEFAULT = ["src", "tgt", "gemini", "gpt"]
META_SHOW = ["sheet", "doc_id", "para_idx", "sent_idx", "domain", "name",
             "src_type", "score", "needs_review"]


class TextEditDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        editor = QTextEdit(parent)
        editor.setLineWrapMode(QTextEdit.WidgetWidth)
        editor.setAcceptRichText(False)
        return editor

    def setEditorData(self, editor, index):
        editor.setPlainText(index.data() or "")

    def setModelData(self, editor, model, index):
        model.setData(index, editor.toPlainText())


class AlignEditor(QWidget):
    """Editable alignment grid with structural ops + undo."""

    status_changed = pyqtSignal(str)
    data_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.df: Optional[pd.DataFrame] = None
        self._undo: List[pd.DataFrame] = []
        self._redo: List[pd.DataFrame] = []
        self._review_only = False
        self._text_cols = list(TEXT_COLS_DEFAULT)
        self._all_cols: List[str] = []

        root = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.btn_merge = QPushButton(_("Merge (Ctrl+1)"))
        self.btn_mark = QPushButton(_("Split mark (Ctrl+2)"))
        self.btn_split = QPushButton(_("Confirm split (Ctrl+Space)"))
        self.btn_insert = QPushButton(_("Insert blank (Ctrl+3)"))
        self.btn_delete = QPushButton(_("Delete (Ctrl+Del)"))
        self.btn_undo = QPushButton(_("Undo (Ctrl+Z)"))
        self.btn_redo = QPushButton(_("Redo (Ctrl+Y)"))
        self.btn_next = QPushButton(_("Next review (F3)"))
        self.btn_prev = QPushButton(_("Prev review (F4)"))
        self.btn_filter = QPushButton(_("Review only"))
        self.btn_filter.setCheckable(True)
        for b in (
            self.btn_merge, self.btn_mark, self.btn_split, self.btn_insert,
            self.btn_delete, self.btn_undo, self.btn_redo, self.btn_prev,
            self.btn_next, self.btn_filter,
        ):
            toolbar.addWidget(b)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        self.table = QTableWidget()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setItemDelegate(TextEditDelegate())
        self.table.cellChanged.connect(self._on_cell_changed)
        root.addWidget(self.table)

        self.btn_merge.clicked.connect(self.merge_selected)
        self.btn_mark.clicked.connect(self.insert_split_marker)
        self.btn_split.clicked.connect(self.confirm_split)
        self.btn_insert.clicked.connect(self.insert_blank)
        self.btn_delete.clicked.connect(self.delete_selected)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_next.clicked.connect(lambda: self.jump_review(1))
        self.btn_prev.clicked.connect(lambda: self.jump_review(-1))
        self.btn_filter.toggled.connect(self._toggle_filter)

        QShortcut(QKeySequence("Ctrl+1"), self, self.merge_selected)
        QShortcut(QKeySequence("Ctrl+2"), self, self.insert_split_marker)
        QShortcut(QKeySequence("Ctrl+Space"), self, self.confirm_split)
        QShortcut(QKeySequence("Ctrl+3"), self, self.insert_blank)
        QShortcut(QKeySequence("Ctrl+Del"), self, self.delete_selected)
        QShortcut(QKeySequence("Ctrl+Z"), self, self.undo)
        QShortcut(QKeySequence("Ctrl+Y"), self, self.redo)
        QShortcut(QKeySequence("F3"), self, lambda: self.jump_review(1))
        QShortcut(QKeySequence("F4"), self, lambda: self.jump_review(-1))

        self._updating = False

    # ------------------------------------------------------------------ load
    def set_dataframe(self, df: pd.DataFrame, text_cols: Optional[Sequence[str]] = None):
        self._push_undo = False
        self.df = df.copy() if df is not None else pd.DataFrame()
        self._undo.clear()
        self._redo.clear()
        if text_cols:
            self._text_cols = [c for c in text_cols if c in self.df.columns]
        else:
            self._text_cols = [c for c in TEXT_COLS_DEFAULT if c in self.df.columns]
        self._rebuild_columns()
        self._reload_table()
        self._emit_status()

    def get_dataframe(self) -> pd.DataFrame:
        self._flush_table_to_df()
        return self.df.copy() if self.df is not None else pd.DataFrame()

    def _rebuild_columns(self):
        if self.df is None:
            self._all_cols = []
            return
        preferred = [c for c in META_SHOW if c in self.df.columns]
        preferred += [c for c in self._text_cols if c in self.df.columns]
        preferred += [c for c in self.df.columns if c not in preferred]
        self._all_cols = preferred

    # ------------------------------------------------------------------ table sync
    def _reload_table(self):
        if self.df is None:
            return
        self._updating = True
        self.table.blockSignals(True)
        view = self._view_df()
        cols = [c for c in self._all_cols if c in view.columns]
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(view))
        for r in range(len(view)):
            needs = bool(view.iloc[r].get("needs_review", False)) if "needs_review" in view.columns else False
            for c, col in enumerate(cols):
                val = view.iloc[r][col]
                if pd.isna(val):
                    val = ""
                item = QTableWidgetItem(str(val))
                if col not in self._text_cols and col not in ("needs_review",):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if needs:
                    item.setBackground(QColor(255, 243, 200))
                self.table.setItem(r, c, item)
            self.table.setRowHeight(r, 56)
        self.table.resizeColumnsToContents()
        for c, col in enumerate(cols):
            if col in self._text_cols:
                self.table.setColumnWidth(c, max(220, self.table.columnWidth(c)))
        self.table.blockSignals(False)
        self._updating = False
        self._view_index = list(view.index)

    def _view_df(self) -> pd.DataFrame:
        assert self.df is not None
        if self._review_only and "needs_review" in self.df.columns:
            return self.df[self.df["needs_review"].astype(bool)]
        return self.df

    def _flush_table_to_df(self):
        if self.df is None or self._updating:
            return
        cols = [c for c in self._all_cols if c in self.df.columns]
        for r in range(self.table.rowCount()):
            if r >= len(self._view_index):
                break
            di = self._view_index[r]
            for c, col in enumerate(cols):
                item = self.table.item(r, c)
                if item is None:
                    continue
                text = item.text()
                if col == "needs_review":
                    self.df.at[di, col] = text.strip().lower() in ("1", "true", "yes", "y")
                elif col in self._text_cols:
                    self.df.at[di, col] = text

    def _on_cell_changed(self, row, col):
        if self._updating:
            return
        # Qt has already updated the widget. Snapshot the previous frame first.
        self._checkpoint(flush=False)
        self._flush_table_to_df()
        self.data_changed.emit()
        self._emit_status()

    # ------------------------------------------------------------------ undo
    def _checkpoint(self, *, flush=True):
        if self.df is None:
            return
        if flush:
            self._flush_table_to_df()
        self._undo.append(self.df.copy())
        if len(self._undo) > 80:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self):
        if not self._undo:
            return
        self._flush_table_to_df()
        self._redo.append(self.df.copy())
        self.df = self._undo.pop()
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()

    def redo(self):
        if not self._redo:
            return
        self._flush_table_to_df()
        self._undo.append(self.df.copy())
        self.df = self._redo.pop()
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()

    # ------------------------------------------------------------------ ops
    def _selected_df_indices(self) -> List[Any]:
        self._flush_table_to_df()
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        return [self._view_index[r] for r in rows if r < len(self._view_index)]

    def merge_selected(self):
        idxs = self._selected_df_indices()
        if len(idxs) < 2:
            QMessageBox.information(self, _("Merge (Ctrl+1)"), _("Select 2+ consecutive rows to merge."))
            return
        for field in ("sheet", "doc_id"):
            if field in self.df and self.df.loc[idxs, field].nunique(dropna=False) > 1:
                QMessageBox.warning(self, _("Merge (Ctrl+1)"), _("Select rows in a single document."))
                return
        positions = [self.df.index.get_loc(i) for i in idxs]
        if sorted(positions) != list(range(min(positions), max(positions) + 1)):
            QMessageBox.warning(self, _("Merge (Ctrl+1)"), _("Select a contiguous block of rows."))
            return
        self._checkpoint()
        positions = sorted(positions)
        first_pos = positions[0]
        first_idx = self.df.index[first_pos]
        for col in self._text_cols:
            if col not in self.df.columns:
                continue
            parts = []
            for p in positions:
                v = self.df.iloc[p][col]
                if pd.isna(v) or str(v).strip() == "":
                    continue
                parts.append(str(v).strip())
            self.df.at[first_idx, col] = " ".join(parts)
        drop_idx = [self.df.index[p] for p in positions[1:]]
        self.df = self.df.drop(drop_idx).reset_index(drop=True)
        if "needs_review" in self.df.columns:
            self.df.at[first_pos, "needs_review"] = False
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()
        self.status_changed.emit(_("Merged %d rows") % len(positions))

    def insert_split_marker(self):
        item = self.table.currentItem()
        if item is None:
            return
        col_name = self._all_cols[item.column()] if item.column() < len(self._all_cols) else ""
        if col_name not in self._text_cols:
            QMessageBox.information(self, _("Split mark (Ctrl+2)"), _("Place the cursor in a text column (src/tgt/…)."))
            return
        text = item.text()
        if SEGMENT_MARKER.strip() in text:
            return
        item.setText(text + SEGMENT_MARKER)
        self._flush_table_to_df()
        self.status_changed.emit(_("Split marker inserted — move ✂ then Confirm split"))

    def confirm_split(self):
        idxs = self._selected_df_indices()
        if not idxs:
            row = self.table.currentRow()
            if row < 0 or row >= len(self._view_index):
                return
            idxs = [self._view_index[row]]
        self._checkpoint()
        for di in sorted(idxs, key=lambda i: self.df.index.get_loc(i), reverse=True):
            pos = self.df.index.get_loc(di)
            row = self.df.loc[di]
            split_col = None
            for col in self._text_cols:
                if col in self.df.columns and SEGMENT_MARKER in str(row.get(col, "")):
                    split_col = col
                    break
            if split_col is None:
                continue
            left_parts = {}
            right_parts = {}
            for col in self._text_cols:
                if col not in self.df.columns:
                    continue
                raw = str(row.get(col, "") or "")
                if SEGMENT_MARKER in raw:
                    a, b = raw.split(SEGMENT_MARKER, 1)
                    left_parts[col] = a.strip()
                    right_parts[col] = b.strip()
                else:
                    left_parts[col] = raw.strip()
                    right_parts[col] = ""
            new_left = row.copy()
            new_right = row.copy()
            for col, val in left_parts.items():
                new_left[col] = val
            for col, val in right_parts.items():
                new_right[col] = val
            if "needs_review" in self.df.columns:
                new_left["needs_review"] = False
                new_right["needs_review"] = False
            top = self.df.iloc[:pos]
            bottom = self.df.iloc[pos + 1:]
            self.df = pd.concat(
                [top, pd.DataFrame([new_left, new_right]), bottom],
                ignore_index=True,
            )
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()
        self.status_changed.emit(_("Split confirmed"))

    def insert_blank(self):
        idxs = self._selected_df_indices()
        if idxs:
            pos = self.df.index.get_loc(idxs[0])
        else:
            pos = self.table.currentRow()
            if pos < 0:
                pos = len(self.df)
            elif pos < len(self._view_index):
                pos = self.df.index.get_loc(self._view_index[pos])
        self._checkpoint()
        blank = {c: "" for c in self.df.columns}
        if "needs_review" in blank:
            blank["needs_review"] = True
        if "score" in blank:
            blank["score"] = 0.0
        top = self.df.iloc[:pos + 1]
        bottom = self.df.iloc[pos + 1:]
        self.df = pd.concat([top, pd.DataFrame([blank]), bottom], ignore_index=True)
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()

    def delete_selected(self):
        idxs = self._selected_df_indices()
        if not idxs:
            return
        self._checkpoint()
        self.df = self.df.drop(idxs).reset_index(drop=True)
        self._reload_table()
        self.data_changed.emit()
        self._emit_status()
        self.status_changed.emit(_("Deleted %d rows") % len(idxs))

    def jump_review(self, direction: int):
        if self.df is None or "needs_review" not in self.df.columns:
            return
        self._flush_table_to_df()
        if self._review_only:
            cur = self.table.currentRow()
            nxt = cur + direction
            if 0 <= nxt < self.table.rowCount():
                self.table.selectRow(nxt)
                self.table.setCurrentCell(nxt, 0)
            return
        review_positions = [
            i for i, v in enumerate(self.df["needs_review"].tolist()) if bool(v)
        ]
        if not review_positions:
            self.status_changed.emit(_("No review rows"))
            return
        cur = self.table.currentRow()
        cur_pos = self._view_index[cur] if 0 <= cur < len(self._view_index) else -1
        if direction > 0:
            candidates = [p for p in review_positions if p > cur_pos]
            target = candidates[0] if candidates else review_positions[0]
        else:
            candidates = [p for p in review_positions if p < cur_pos]
            target = candidates[-1] if candidates else review_positions[-1]
        try:
            view_row = self._view_index.index(self.df.index[target])
        except Exception:
            view_row = target
        self.table.selectRow(view_row)
        self.table.setCurrentCell(view_row, 0)
        self.table.scrollToItem(self.table.item(view_row, 0))

    def _toggle_filter(self, checked: bool):
        self._flush_table_to_df()
        self._review_only = checked
        self._reload_table()
        self._emit_status()

    def _emit_status(self):
        if self.df is None or self.df.empty:
            self.status_changed.emit(_("Empty"))
            return
        n = len(self.df)
        nr = int(self.df["needs_review"].astype(bool).sum()) if "needs_review" in self.df.columns else 0
        rate = (nr / n * 100) if n else 0
        self.status_changed.emit(_("%d rows | review %d (%.1f%%)") % (n, nr, rate))