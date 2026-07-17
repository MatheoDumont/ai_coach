
Install uv on windows:
```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
  

Setup and run project:
```
uv venv
uv venv --python 3.11
./.venv/Scripts/activate
uv pip install -r requirements.txt
uv run main.py
```