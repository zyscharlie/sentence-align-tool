"""Sentence alignment package."""

__all__ = ["AlignConfig", "align_dataframe", "align_workbook"]


def __getattr__(name: str):
    if name in __all__:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
