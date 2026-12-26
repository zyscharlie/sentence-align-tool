"""Exercise the actual Qt editor without opening a desktop window."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from gui.app import MainWindow
from gui.editor import AlignEditor
from gui.dialogs import ColumnMapperDialog
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox


class TestEditor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_line_mode_mapping(self):
        dialog = ColumnMapperDialog(["src", "tgt", "extra"])
        self.assertFalse(dialog.mapping()["presegmented"])
        dialog.presegmented.setChecked(True)
        self.assertTrue(dialog.mapping()["presegmented"])
        self.assertFalse(dialog.mapping()["precision"])
        dialog.precision.setChecked(True)
        self.assertTrue(dialog.mapping()["precision"])
        dialog.close()

    def test_edit_save_and_undo(self):
        window = MainWindow()
        with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")):
            window.open_file()
        editor = AlignEditor()
        window.tabs.addTab(editor, "review")
        df = pd.DataFrame([dict(src="Yes", tgt="是", doc_id=1, para_idx=1, sent_idx=1,
                                needs_review=True, score=.23, integrity_ok=True)])
        editor.set_dataframe(df)
        pd.testing.assert_frame_equal(editor.get_dataframe(), df)
        editor.table.item(0, editor._all_cols.index("src")).setText("Changed")
        self.assertEqual(editor.get_dataframe().iloc[0].src, "Changed")
        editor.undo()
        pd.testing.assert_frame_equal(editor.get_dataframe(), df)
        editor.redo()
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.xlsx")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")), \
                    patch.object(QMessageBox, "information"), \
                    patch.object(QMessageBox, "critical") as error:
                window.save()
                error.assert_not_called()
            expected = df.assign(src="Changed")
            pd.testing.assert_frame_equal(pd.read_excel(path), expected)
        window.close()


if __name__ == "__main__":
    unittest.main()
