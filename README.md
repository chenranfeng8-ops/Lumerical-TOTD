# TOTD Main Workflow

This repository contains a time-domain optimization workflow built around Tidy3D and JAX. The main entry script for the current workflow is `TOTD_1.py`.

This README only documents the main route:
- Tidy3D simulation
- JAX-based optimization
- Geometry and data-processing dependencies

It does not cover the old Lumerical or `lumapi` route.

## Main Entry

- Main script: `TOTD_1.py`

## Environment Requirements

Recommended environment:
- Windows
- Python 3.10+
- Conda virtual environment
- Internet access for Tidy3D cloud services
- Valid Tidy3D API key

Recommended Python version:
- Python 3.10 to 3.12

Important package version requirement:
- `tidy3d >= 2.10.2`

## Core Dependencies

The main workflow requires these Python packages:

- `tidy3d`
- `numpy`
- `scipy`
- `matplotlib`
- `jax`
- `jaxlib`
- `optax`
- `autograd`
- `shapely`
- `trimesh`
- `scikit-image`
- `h5py`

Recommended extra packages for analysis and helper scripts:

- `pandas`
- `requests`
- `pillow`
- `gdstk`

## Create Environment

Example using Conda:

```bash
conda create -n tidy3d_env python=3.10 -y
conda activate tidy3d_env
```

## Install Packages

Install the main workflow dependencies:

```bash
pip install -U tidy3d numpy scipy matplotlib jax jaxlib optax autograd shapely trimesh scikit-image h5py
```

If you also want common helper dependencies:

```bash
pip install -U pandas requests pillow gdstk
```

## Configure Tidy3D API Key

The workflow requires a valid Tidy3D API key.

You can configure it in one of these ways.

### Option 1: Tidy3D CLI

```bash
tidy3d configure --apikey YOUR_API_KEY
```

### Option 2: Environment Variable

PowerShell:

```powershell
$env:TIDY3D_API_KEY="YOUR_API_KEY"
```

Command Prompt:

```bat
set TIDY3D_API_KEY=YOUR_API_KEY
```

### Option 3: Use the helper script

The repository provides:
- `configure_api.bat`

## Verify Environment

You can use the existing helper script:

- `test_environment.bat`

Or run a quick manual check:

```bash
python -c "import tidy3d as td; import tidy3d.web as web; print(td.__version__); web.test()"
```

## Run the Main Workflow

After the environment is ready, run:

```bash
python TOTD_1.py
```

There is also a helper launcher:

- `run_totd_local.bat`

## What This Workflow Uses

The main route is based on:
- Tidy3D for electromagnetic simulation
- JAX and Optax for optimization
- Shapely and Trimesh for geometry handling
- NumPy and SciPy for numerical processing
- Matplotlib for visualization
- HDF5-based data handling through `h5py`

## What Is Not Required For The Main Route

The following are not required if you only use the main workflow:

- Lumerical FDTD
- `lumapi`
- Ansys installation paths
- `.fsp`-based processing scripts

Those belong to older or alternate workflows in this repository.

## Notes

- If your installed `tidy3d` version is below `2.10.2`, upgrade it first.
- Some scripts in the repository are experimental or historical. For the main route, use `TOTD_1.py` as the primary entry point.
- On Windows, the code already includes UTF-8 and Rich-progress compatibility handling in the main script.

## Minimal Setup Summary

If you only want the main workflow, you need:

- Python 3.10+
- A Conda or virtual environment
- `tidy3d >= 2.10.2`
- JAX optimization packages
- Geometry and data-processing packages
- A valid Tidy3D API key

That is sufficient to run the main Tidy3D-based route without installing Lumerical.