"""
pycalphad imports matplotlib, xarray, pint and scipy.optimize on first use; check that
the public names stay importable.
"""
import subprocess
import sys


def _run_python(code):
    return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout


def test_lazy_imports_keep_public_names():
    out = _run_python(
        "import sys, pycalphad\n"
        "heavy = [m for m in ('matplotlib', 'xarray', 'pint', 'scipy.optimize') if m in sys.modules]\n"
        "print('heavy', heavy)\n"
        "ns = {}\n"
        "exec('from pycalphad import *', ns)\n"
        "assert {'eqplot', 'binplot', 'ternplot', 'Database', 'equilibrium', 'Workspace', 'variables'} <= set(ns)\n"
        "assert pycalphad.mapping.TielineStrategy and pycalphad.plot\n"
        "from pycalphad import __version__\n"
        "from pycalphad.mapping import plot_binary, plot_ternary, plot_isopleth, plot_step\n"
        "from pycalphad.property_framework import DimensionalityError\n"
        "from pycalphad.property_framework.units import Q_, ureg\n"
        "from pycalphad.core.light_dataset import Dataset\n"
        "from pycalphad.core.utils import Q_ as Q2\n"
        "assert Q_ is Q2 and Q_(1, 'atom').to('mol').magnitude > 0\n"
        "print('ok')\n")
    assert 'heavy []' in out
    assert out.strip().endswith('ok')


def test_lazy_pint_keeps_user_application_registry():
    out = _run_python(
        "import pycalphad, pint\n"
        "mine = pint.UnitRegistry()\n"
        "pint.set_application_registry(mine)\n"
        "from pycalphad.property_framework.units import ureg\n"
        "print(pint.get_application_registry().get() is mine, ureg is not mine)\n")
    assert out.strip() == 'True True'
