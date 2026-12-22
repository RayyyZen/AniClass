"""Display in the notebooks the code written in src/."""

import inspect

from IPython.display import Markdown


def show_code(*objects):
    """Displays the source code of functions, classes or modules from src/ as a Markdown code block."""

    source = "\n\n".join(inspect.getsource(obj) for obj in objects)
    return Markdown(f"```python\n{source}\n```")