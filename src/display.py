# src/display.py
"""Display helpers for the notebooks."""
import ast
import inspect
import sys

from IPython.display import Markdown


def _source_file(obj):
    """File of a module, or of the module where a function or a class is defined.
    Found from the module name, which stays correct even after autoreload has updated the function."""
    if inspect.ismodule(obj):
        return obj.__file__
    return sys.modules[obj.__module__].__file__


def _current_source(obj):
    """Source code of a function, a class or a module, read from its file as it is now on disk.
    Functions and classes are found by their name, not by remembered line numbers."""
    with open(_source_file(obj), encoding="utf-8") as file:
        text = file.read()

    if inspect.ismodule(obj):
        return text

    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == obj.__name__:
            start = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            return "\n".join(text.splitlines()[start - 1:node.end_lineno])

    raise ValueError(f"{obj.__name__} not found in {_source_file(obj)}")


def show_code(*objects):
    """Displays the source code of functions, classes or modules from src/,
    rendered as a Markdown code block so that it follows the notebook theme."""
    source = "\n\n".join(_current_source(obj) for obj in objects)
    return Markdown(f"````python\n{source}\n````")