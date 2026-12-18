"""Tecplot ASCII (.dat) writer for one-dimensional profiles.

Writes ordered zones in POINT format (one line per point, i fastest), which
Tecplot reads directly. No third-party packages besides NumPy.
"""

from __future__ import annotations

import numpy as np


def write_dat(path, title, variables, zones):
    """Write a Tecplot ASCII file.

    Parameters
    ----------
    path : str or Path
        Output file path.
    title : str
        Dataset title (written as TITLE = "...").
    variables : sequence of str
        Variable names, in column order.
    zones : sequence of dict
        Each zone has name (str) and data (array of shape (len(variables), n)).
    """
    variables = [str(v) for v in variables]
    lines = ['TITLE = "%s"' % str(title).replace('"', "'"),
             "VARIABLES = " + ", ".join('"%s"' % v for v in variables)]
    for zone in zones:
        data = np.asarray(zone["data"], dtype=np.float64)
        if data.ndim == 1:
            data = data[None, :]
        nvar, npts = data.shape
        if nvar != len(variables):
            raise ValueError("zone %r has %d rows but %d variables were given"
                             % (zone.get("name"), nvar, len(variables)))
        lines.append('ZONE T="%s"' % str(zone["name"]).replace('"', "'"))
        lines.append("I = %d, F = POINT" % npts)
        for j in range(npts):
            lines.append(" ".join("%.10g" % data[k, j] for k in range(nvar)))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
