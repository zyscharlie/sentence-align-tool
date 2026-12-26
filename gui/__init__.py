"""Desktop UI. Qt 5 can misread non-ASCII virtual environment paths."""

import os
from pathlib import Path

import PyQt5
from PyQt5.QtCore import QLibraryInfo

_plugins = Path(PyQt5.__file__).parent / "Qt5" / "plugins" / "platforms"
if _plugins.is_dir() and not Path(QLibraryInfo.location(QLibraryInfo.PluginsPath)).is_dir():
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH", str(_plugins))
