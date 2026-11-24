Installation

Prerequisites

Python (managed automatically by uv if needed)

uv

Clone the repository

git clone https://github.com/username/AniClass.git
cd AniClass

Install dependencies

uv sync

This command creates a local virtual environment (.venv) and installs the project dependencies using the versions specified in uv.lock.

Launch JupyterLab

uv run jupyter lab

JupyterLab will start locally. Open the URL displayed in the terminal (usually http://localhost:8888/lab) in your browser.

You can now explore and edit the notebooks.

Note: You can use any code editor or IDE you prefer. VS Code is not required.

Project data

Download and extract the competition dataset into the data/raw/ directory, following the expected folder structure described in the project documentation.