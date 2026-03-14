# Lumerical-TOTD: Time-Domain Pulse Compression Optimization

Lumerical FDTD based pulse compression optimization using adjoint method.

## Project Goal

- **Input pulse**: 150 fs FWHM
- **Target**: 75 fs FWHM (2x compression)
- **Method**: Time-domain adjoint optimization
- **Platform**: Lumerical FDTD

## Requirements

### Software

- **Lumerical FDTD** (ANSYS Lumerical 2025 R1 or later)
- **Python 3.10+** (tested with Python 3.12)

### Python Dependencies

```bash
pip install numpy scipy matplotlib
```

Or use the provided requirements.txt:
```bash
pip install -r requirements.txt
```

### Lumerical API Setup

The script requires Lumerical Python API. Make sure Lumerical is installed at:
```
D:\Program Files\ANSYS Inc\v251\Lumerical\api\python
```

If your installation path is different, modify the `sys.path.insert()` line in the script.

## Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/chenranfeng8-ops/Lumerical-TOTD.git
   cd Lumerical-TOTD
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run optimization**
   ```bash
   python lumerical_optimization_v5_fixed.py
   ```

## Project Structure

```
Lumerical-TOTD/
├── lumerical_optimization_v5_fixed.py  # Main optimization script
├── 20.fsp                               # Base structure file
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
└── results/                             # Output directory
    ├── lumerical_params.npy             # Optimized parameters
    └── lumerical_v5_results.png         # Optimization history
```

## Design Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Design region | 8 × 5 μm | X × Y |
| Block size | 200 nm | Minimum feature |
| Grid size | 50 nm | FDTD mesh |
| Silicon thickness | 220 nm | Standard SOI |
| Waveguide width | 500 nm | Single-mode |
| Wavelength | 1550 nm | Center wavelength |

## FOM (Figure of Merit)

The optimization uses a combined FOM:
```
FOM = 0.6 × FWHM_error + 0.4 × Shape_error
```

- **FWHM_error**: Deviation from target 75 fs
- **Shape_error**: Deviation from ideal Gaussian shape

## Important Notes

### Structure Alignment

The design region and waveguides must be properly aligned:
- Waveguide y-position: 0 (center)
- Design region center: (0, 0)
- Substrate z-max must equal silicon z-min for proper contact

### Z-Coordinates

```
Silicon structures: z ∈ [-110, +110] nm  (220nm thick)
Substrate (SiO2):   z ∈ [-1110, -110] nm (1μm thick)
```

The substrate top (z = -110 nm) contacts the waveguide bottom (z = -110 nm).

### Parameter File

If `results/lumerical_params.npy` exists, the script will resume from saved parameters.
Delete this file to start fresh optimization.

## Output

- **FSP files**: Each iteration saves a `.fsp` file (21.fsp, 22.fsp, ...)
- **Parameters**: Saved to `results/lumerical_params.npy`
- **Plots**: Optimization history saved to `results/lumerical_v5_results.png`

## Troubleshooting

### "No module named lumapi"
- Verify Lumerical installation path
- Check `sys.path.insert()` in the script

### "Substrate floating / not aligned"
- Use the provided `20.fsp` as base structure
- Or ensure z-coordinates are correct (see Z-Coordinates section)

### "Waveguide not connected to design region"
- Verify design region size matches parameter shape (40×25)
- Check block positions at design region edges

## License

MIT License

## Author

chenranfeng8-ops

## Acknowledgments

Based on time-domain adjoint optimization methods for photonic device design.