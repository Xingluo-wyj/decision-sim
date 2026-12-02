# Tools

## `pip_shim.py` — install packages on a sandboxed Windows workspace

pip unpacks wheels into directories created by `tempfile.mkdtemp`. Under the
DSH Windows sandbox those directories are not writable by the confined process,
so pip fails with:

```
PermissionError: [Errno 13] Permission denied: '...\pip-unpack-xxxx\pytest-...whl'
```

Plain `os.mkdir` directories *are* writable. The shim patches
`tempfile.mkdtemp` to use `os.mkdir` before handing control to pip:

```powershell
$env:TMP = "D:\tw1\.tmp"; $env:TEMP = "D:\tw1\.tmp"
python tools/pip_shim.py install --target D:\tw1\pydeps `
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple pytest matplotlib
$env:PYTHONPATH = "D:\tw1\pydeps"
```

Installing into a `--target` directory inside the workspace avoids touching the
system interpreter. Use `PYTHONPATH` to make those packages importable.

If permissions on the workspace itself are wrong, run DSH's bundled
`diagnose-windows-sandbox-acl` skill first, then retry.

## `run_dashboard.cmd` — start the dashboard

Double-click it, or run:

```powershell
D:\tw1\decision-sim\tools\run_dashboard.cmd
```

Then open <http://localhost:8501>. `Ctrl+C` stops it.

The script points `PYTHONPATH` at `D:\tw1\pydeps`, keeps Streamlit's config and
credentials inside the workspace, and pre-creates the credentials file so the
first-run email prompt never appears.

Manual equivalent:

```powershell
$env:PYTHONPATH = "D:\tw1\pydeps"
& "C:\Users\wuyoujia\AppData\Roaming\tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" `
    -m streamlit run D:\tw1\decision-sim\apps\tokenpool\dashboard.py
```

Use the bundled Python 3.12: `pydeps` contains binary wheels built for it, so a
Python 3.9 interpreter will not import them.

## `plot_bench.py` — regenerate the README figures

```powershell
$env:PYTHONPATH = "D:\tw1\pydeps"
python tools/plot_bench.py
```

Writes `docs/figures/delivery_dispatch.png` and `docs/figures/tokenpool_pareto.png`.
Figures use English labels so they render without a CJK font installed.
