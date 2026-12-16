"""
Convert the RICE50x decile income shares from GDX to CSV, without a GAMS licence.

Source: data_ed57/data_mod_inequality_converted.gdx, parameter quantiles(ssp, t, n, dist),
from data_ed57.zip of RICE50x (https://github.com/witch-team/RICE50xmodel). Period t = 1..18
is the year 2015 + 5 (t - 1) (RICE50x data_ed57/time.inc: year('1') = 2015, five-year steps).

The values are written exactly as stored: no interpolation, no renormalization. Two SSP2
cells do not sum to 1 (sui 2015: 1.0548, golf57 2015: 1.0109); the model code that reads
this file must renormalize and must test that it did.

Run once, in a throwaway environment (keep these packages out of pyproject.toml):

    python -m venv /tmp/gdx && /tmp/gdx/bin/pip install "gamsapi[transfer]" gamspy_base pandas
    /tmp/gdx/bin/python convert_rice50x_deciles.py path/to/data_mod_inequality_converted.gdx out.csv [ssp2]

gamspy_base is passed as a folder, not imported: importing it fails on Python 3.10
(it needs enum.StrEnum). Tested on 2026-12-16 with gamsapi 55.1.0, Python 3.10.
"""

import glob
import sys
import sysconfig

import gams.transfer as gt

gdx_path, out_path = sys.argv[1], sys.argv[2]
ssp = sys.argv[3] if len(sys.argv) > 3 else "ssp2"

system_directory = glob.glob(sysconfig.get_paths()["purelib"] + "/gamspy_base")[0]
container = gt.Container(gdx_path, system_directory=system_directory)
table = container["quantiles"].records
table.columns = ["ssp", "t", "region", "dist", "share"]

table = table[table["ssp"].astype(str).str.lower() == ssp].copy()
table["year"] = 2015 + 5 * (table["t"].astype(int) - 1)
table["decile"] = table["dist"].astype(str).str[1:].astype(int)  # "D1".."D10" -> 1..10
table["region"] = table["region"].astype(str)
table = table[["region", "year", "decile", "share"]].sort_values(["region", "year", "decile"])

n_regions, n_years = table["region"].nunique(), table["year"].nunique()
assert len(table) == n_regions * n_years * 10, "missing cells"
table.to_csv(out_path, index=False, float_format="%.17g")
print(f"{ssp}: {len(table)} rows, {n_regions} regions, years {table['year'].min()} to {table['year'].max()}")
