"""Compatibility entry point for gen_KdV_unit_dispersion."""

if __name__ == "__main__":
    from pathlib import Path
    from runpy import run_path

    run_path(str(Path(__file__).with_name("gen_KdV_unit_dispersion.py")), run_name="__main__")
else:
    from .gen_KdV_unit_dispersion import main, save_h5, simulator, smooth_corr
