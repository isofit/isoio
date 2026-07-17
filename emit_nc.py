"""
Convert NASA EMIT L1B netCDF radiance + observation files to ISOFIT-ready ENVI format.

Unlike NEON, EMIT already stores physically-scaled float32 values (no
integer/scale-factor reconstruction is needed) and ships radiance and
observation geometry as two separate granule files:

- ``EMIT_L1B_RAD_*.nc`` — at-sensor radiance (``/radiance``) plus per-pixel
  geolocation (``/location/lon``, ``lat``, ``elev``)
- ``EMIT_L1B_OBS_*.nc`` — per-pixel observation geometry (``/obs``), with its
  own (duplicate) copy of ``/location``

Both files carry native, non-orthorectified pushbroom data on a
(downtrack, crosstrack, bands) grid, along with a GLT (``glt_x``/``glt_y``)
that maps that native grid onto a map-projected output grid. The GLT is only
needed to orthorectify retrieval *outputs* after the fact — apply_oe itself
runs on the native grid, so this module does not use it and does not write
ENVI map info for the outputs it produces.

This module writes the same three ENVI binary files that ISOFIT's apply_oe
expects:

- ``.rad``  — at-sensor radiance, Band-Interleaved-by-Line (BIL)
- ``.loc``  — per-pixel location (longitude, latitude, elevation), BIL
- ``.obs``  — per-pixel observation geometry (angles, path length, time), BIP

Call graph:
----------
::

    convert_emit_nc                         # main entry point
    ├── convert_rad                         # copy & write radiance
    │       ├── _decode                     # bytes/numpy scalar → str
    │       └── _write_envi_header          # write .hdr text file
    ├── convert_loc                         # write location cube
    │       └── _write_envi_header
    └── convert_obs                         # write geometry cube
            ├── _decode
            └── _write_envi_header
"""

from __future__ import annotations

import re
from pathlib import Path

import h5py
import numpy as np

# Band name constants exposed so callers can reference them without magic strings
LOC_BAND_NAMES = ["longitude", "latitude", "elevation_m"]

NO_DATA = -9999.0


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


# --------------------------------
# Called by: convert_obs
# Calls:     _decode (recursive)
# --------------------------------
def _decode(x) -> str:
    """Return a plain string from an H5 scalar/element that may be bytes or a numpy void."""
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    if hasattr(x, "shape") and x.shape == () and x.dtype.kind in ("S", "O"):
        return _decode(x[()])
    return str(x)


# --------------------------------
# Called by: convert_rad, convert_loc, convert_obs
# Calls:     (none)
# --------------------------------
def _write_envi_header(
    path: str,
    *,
    samples: int,
    lines: int,
    bands: int,
    interleave: str,
    no_data: float = NO_DATA,
    wavelengths: np.ndarray | None = None,
    fwhm: np.ndarray | None = None,
    band_names: list[str] | None = None,
    map_info: str | None = None,
    coord_sys: str | None = None,
    description: str = "EMIT netCDF → ENVI",
) -> None:
    """
    Write a minimal ENVI ``.hdr`` file.

    Parameters
    ----------
    path : str
        Output path for the header (typically ``<data_file>.hdr``).
    samples, lines, bands : int
        Spatial and spectral dimensions.
    interleave : str
        ``"bil"``, ``"bip"``, or ``"bsq"``.
    no_data : float
        Fill value written to the ``data ignore value`` field.
    wavelengths : np.ndarray, optional
        Centre wavelengths in nm (written for ``.rad`` files).
    fwhm : np.ndarray, optional
        Full-width half-maximum values in nm.
    band_names : list[str], optional
        Per-band labels.
    map_info : str, optional
        ENVI map info string. Only meaningful for data on a regular map
        grid — the native EMIT swath grid is not, so ``.rad``/``.loc``/
        ``.obs`` outputs never set this; only orthorectified outputs do.
    coord_sys : str, optional
        Coordinate system (WKT) string, paired with ``map_info``.
    description : str
        Short description written into the header.
    """
    rows = [
        "ENVI",
        f"description = {{{description}}}",
        f"samples = {samples}",
        f"lines   = {lines}",
        f"bands   = {bands}",
        "header offset = 0",
        "file type = ENVI Standard",
        "data type = 4",  # float32
        "byte order = 0",  # little-endian
        f"interleave = {interleave.lower()}",
        f"data ignore value = {no_data}",
    ]
    if wavelengths is not None:
        rows.append("wavelength = {" + ", ".join(f"{w:.6f}" for w in wavelengths) + "}")
    if fwhm is not None:
        rows.append("fwhm = {" + ", ".join(f"{v:.6f}" for v in fwhm) + "}")
    if band_names is not None:
        rows.append("band names = {" + ", ".join(band_names) + "}")
    if map_info is not None:
        rows.append(f"map info = {{{map_info}}}")
    if coord_sys is not None:
        rows.append(f"coordinate system string = {{{coord_sys}}}")

    Path(path).write_text("\n".join(rows) + "\n")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# --------------------------------
# Called by: convert_emit_nc
# Calls:     _write_envi_header
# --------------------------------
def convert_rad(
    rad_nc_path: str, out_basename: str, chunk_rows: int = 64
) -> tuple[str, str]:
    """
    Convert an EMIT L1B RAD netCDF file to an ENVI BIL ``.rad`` file.

    EMIT radiance is already physically scaled (µW cm⁻² sr⁻¹ nm⁻¹), so this
    is a straight copy/reshape rather than a reconstruction — unlike NEON,
    there is no integer + scale-factor decoding step.

    Parameters
    ----------
    rad_nc_path : str
        Path to an ``EMIT_L1B_RAD_*.nc`` file.
    out_basename : str
        Output path without extension.  A ``.rad`` data file and a ``.hdr``
        header are written next to each other.
    chunk_rows : int, default 64
        Number of downtrack rows processed at once. EMIT radiance cubes are
        large (~2 GB); reduce this if memory is limited.

    Returns
    -------
    rad_path : str
    hdr_path : str
    """
    rad_path = out_basename + ".rad"
    hdr_path = out_basename + ".rad.hdr"

    with h5py.File(rad_nc_path, "r") as f:
        ds = f["radiance"]  # (downtrack, crosstrack, bands)
        n_lines, n_samples, n_bands = ds.shape

        wavelengths = f["sensor_band_parameters"]["wavelengths"][:]
        fwhm = f["sensor_band_parameters"]["fwhm"][:]

        with open(rad_path, "wb") as out:
            row = 0
            while row < n_lines:
                r1 = min(row + chunk_rows, n_lines)
                R = ds[row:r1].astype(np.float32)

                # BIL: each row on disk is (bands, samples) — transpose (samples, bands)
                for i in range(R.shape[0]):
                    out.write(R[i].T.tobytes(order="C"))
                row = r1

    _write_envi_header(
        hdr_path,
        samples=n_samples,
        lines=n_lines,
        bands=n_bands,
        interleave="bil",
        wavelengths=wavelengths,
        fwhm=fwhm,
        description="EMIT L1B RAD netCDF → ENVI radiance",
    )
    return rad_path, hdr_path


# --------------------------------
# Called by: convert_emit_nc
# Calls:     _write_envi_header
# --------------------------------
def convert_loc(rad_nc_path: str, out_basename: str) -> tuple[str, str]:
    """
    Export the EMIT ``location`` group (longitude, latitude, elevation) to an
    ENVI BIL ``.loc`` file.

    The ``location`` group is present (identically) in both the RAD and OBS
    granule files; either may be passed here.

    Parameters
    ----------
    rad_nc_path : str
        Path to an ``EMIT_L1B_RAD_*.nc`` (or ``EMIT_L1B_OBS_*.nc``) file.
    out_basename : str
        Output path without extension.

    Returns
    -------
    loc_path : str
    hdr_path : str
    """
    with h5py.File(rad_nc_path, "r") as f:
        loc_grp = f["location"]
        lon = loc_grp["lon"][:]
        lat = loc_grp["lat"][:]
        elev = loc_grp["elev"][:]

    loc = np.stack([lon, lat, elev], axis=-1).astype(np.float32)  # (lines, samples, 3)
    n_lines, n_samples, n_bands = loc.shape

    loc_path = out_basename + ".loc"
    with open(loc_path, "wb") as out:
        for i in range(n_lines):
            out.write(loc[i].T.tobytes(order="C"))  # BIL: (bands, samples) per row

    hdr_path = loc_path + ".hdr"
    _write_envi_header(
        hdr_path,
        samples=n_samples,
        lines=n_lines,
        bands=n_bands,
        interleave="bil",
        band_names=LOC_BAND_NAMES,
        description="EMIT netCDF → ENVI location",
    )
    return loc_path, hdr_path


# --------------------------------
# Called by: convert_emit_nc
# Calls:     _decode, _write_envi_header
# --------------------------------
def convert_obs(obs_nc_path: str, out_basename: str) -> tuple[str, str]:
    """
    Export the EMIT L1B OBS ``obs`` cube (observation geometry) to an ENVI
    BIP ``.obs`` file.

    EMIT's 11 observation bands (already documented by name inside the file,
    at ``/sensor_band_parameters/observation_bands``) are: path length,
    to-sensor azimuth/zenith, to-sun azimuth/zenith, solar phase, slope,
    aspect, cosine(i), UTC time (already decimal hours), and Earth-sun
    distance. Band names are read directly from the file rather than
    hardcoded, so this stays correct across EMIT product versions.

    ISOFIT expects observation geometry in BIP (Band-Interleaved-by-Pixel)
    format, which is why this file uses a different interleave from ``.rad``
    and ``.loc``.

    Parameters
    ----------
    obs_nc_path : str
        Path to an ``EMIT_L1B_OBS_*.nc`` file.
    out_basename : str
        Output path without extension.

    Returns
    -------
    obs_path : str
    hdr_path : str
    """
    with h5py.File(obs_nc_path, "r") as f:
        obs = f["obs"][:].astype(np.float32)  # (downtrack, crosstrack, bands)
        band_names = [_decode(b) for b in f["sensor_band_parameters"]["observation_bands"][:]]

    n_lines, n_samples, n_bands = obs.shape

    obs_path = out_basename + ".obs"
    with open(obs_path, "wb") as out:
        for i in range(n_lines):
            # BIP: each row is (samples, bands) in C order — no transpose needed
            out.write(obs[i].tobytes(order="C"))

    hdr_path = obs_path + ".hdr"
    _write_envi_header(
        hdr_path,
        samples=n_samples,
        lines=n_lines,
        bands=n_bands,
        interleave="bip",
        band_names=band_names,
        description="EMIT L1B OBS netCDF → ENVI observation geometry",
    )
    return obs_path, hdr_path


# --------------------------------
# Called by: (user / external callers)
# Calls:     convert_rad, convert_loc, convert_obs
# --------------------------------
def convert_emit_nc(
    rad_nc_path: str, obs_nc_path: str, out_root: str, *, subdir: bool = True
) -> dict[str, str]:
    """
    Convert an EMIT L1B RAD/OBS netCDF pair to the full ISOFIT input triplet
    (.rad, .loc, .obs).

    Parameters
    ----------
    rad_nc_path : str
        Path to the ``EMIT_L1B_RAD_*.nc`` granule file.
    obs_nc_path : str
        Path to the matching ``EMIT_L1B_OBS_*.nc`` granule file.
    out_root : str
        Root output directory.  With ``subdir=True`` (default), files are
        placed in ``<out_root>/<rad_stem>/``; with ``subdir=False`` directly
        in ``<out_root>/``.
    subdir : bool, default True
        Whether to create a per-file subdirectory named after the RAD file's
        stem.

    Returns
    -------
    dict[str, str]
        Mapping of ``{"rad", "rad_hdr", "loc", "loc_hdr", "obs", "obs_hdr"}``
        to the written file paths.

    Examples
    --------
    >>> paths = convert_emit_nc("EMIT_L1B_RAD_...nc", "EMIT_L1B_OBS_...nc", "./envi_output")
    >>> paths["rad"]
    './envi_output/EMIT_L1B_RAD_.../EMIT_L1B_RAD_....rad'
    """
    rad_nc_path = Path(rad_nc_path)
    out_dir = Path(out_root) / rad_nc_path.stem if subdir else Path(out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = str(out_dir / rad_nc_path.stem)

    rad, rad_hdr = convert_rad(str(rad_nc_path), base)
    loc, loc_hdr = convert_loc(str(rad_nc_path), base)
    obs, obs_hdr = convert_obs(str(obs_nc_path), base)

    return {
        "rad": rad,
        "rad_hdr": rad_hdr,
        "loc": loc,
        "loc_hdr": loc_hdr,
        "obs": obs,
        "obs_hdr": obs_hdr,
    }


# ---------------------------------------------------------------------------
# Orthorectification
#
# apply_oe runs on the native (non-orthorectified) swath grid produced above
# and its reflectance output stays on that same grid. Getting a map-projected
# raster out of that output is a separate resampling step, done with the GLT
# (glt_x/glt_y) carried in the RAD/OBS files' ``location`` group: for each
# cell of the map-projected ("ortho") grid, the GLT gives the 1-based
# (row, col) of the native-grid pixel to sample — 0 means no native pixel
# maps there. This section reads an arbitrary ENVI file (e.g. ISOFIT's
# reflectance output), remaps it through the GLT, and writes the result as a
# new ENVI file with proper map info this time, since it now genuinely is on
# a regular map grid.
# ---------------------------------------------------------------------------

_ENVI_DTYPES = {
    1: np.uint8,
    2: np.int16,
    3: np.int32,
    4: np.float32,
    5: np.float64,
    12: np.uint16,
}


# --------------------------------
# Called by: _read_envi
# Calls:     (none)
# --------------------------------
def _parse_envi_header(hdr_path: str) -> dict[str, str]:
    """Parse an ENVI ``.hdr`` file into a ``{field: value}`` dict of raw strings."""
    text = Path(hdr_path).read_text()
    fields: dict[str, str] = {}
    for m in re.finditer(r"([a-zA-Z_ ]+?)\s*=\s*(\{[^}]*\}|[^\n]+)", text, re.DOTALL):
        key = m.group(1).strip().lower()
        val = m.group(2).strip()
        if val.startswith("{") and val.endswith("}"):
            val = val[1:-1].strip()
        fields[key] = val
    return fields


# --------------------------------
# Called by: orthorectify
# Calls:     _parse_envi_header
# --------------------------------
def _read_envi(hdr_path: str) -> np.ndarray:
    """
    Read an ENVI raster into a ``(lines, samples, bands)`` array.

    Supports BIL, BIP, and BSQ interleave and the handful of ENVI data-type
    codes ISOFIT actually writes (see ``_ENVI_DTYPES``).
    """
    fields = _parse_envi_header(hdr_path)
    samples = int(fields["samples"])
    lines = int(fields["lines"])
    bands = int(fields["bands"])
    interleave = fields["interleave"].lower()
    dtype = _ENVI_DTYPES[int(fields["data type"])]
    offset = int(fields.get("header offset", 0))

    data_path = hdr_path[: -len(".hdr")] if hdr_path.endswith(".hdr") else hdr_path
    raw = np.fromfile(data_path, dtype=dtype, offset=offset)

    if interleave == "bsq":
        return raw.reshape(bands, lines, samples).transpose(1, 2, 0)
    if interleave == "bil":
        return raw.reshape(lines, bands, samples).transpose(0, 2, 1)
    if interleave == "bip":
        return raw.reshape(lines, samples, bands)
    raise ValueError(f"Unsupported interleave: {interleave!r}")


# --------------------------------
# Called by: orthorectify
# Calls:     _decode
# --------------------------------
def read_glt(nc_path: str) -> dict:
    """
    Read the GLT (geometric lookup table) and map georeferencing from an
    EMIT L1B RAD or OBS netCDF file's ``location`` group.

    Either file works — both carry an identical ``location`` group.

    Returns
    -------
    dict with keys ``glt_x``, ``glt_y`` (1-based native-pixel indices, 0 =
    no data), ``geotransform`` (GDAL-style 6-element array), and
    ``spatial_ref`` (WKT coordinate system string).
    """
    with h5py.File(nc_path, "r") as f:
        glt_x = f["location"]["glt_x"][:]
        glt_y = f["location"]["glt_y"][:]
        geotransform = f.attrs["geotransform"][:]
        spatial_ref = _decode(f.attrs["spatial_ref"])
    return {
        "glt_x": glt_x,
        "glt_y": glt_y,
        "geotransform": geotransform,
        "spatial_ref": spatial_ref,
    }


# --------------------------------
# Called by: orthorectify
# Calls:     (none)
# --------------------------------
def apply_glt(
    cube: np.ndarray, glt_x: np.ndarray, glt_y: np.ndarray, fill_value: float = NO_DATA
) -> np.ndarray:
    """
    Resample a native-grid ``(lines, samples, bands)`` cube onto the ortho
    grid defined by a GLT, via nearest-neighbor lookup (no interpolation —
    each ortho cell just copies the one native pixel the GLT points at).

    Parameters
    ----------
    cube : np.ndarray
        Native-grid data, shape ``(lines, samples, bands)``.
    glt_x, glt_y : np.ndarray
        Ortho-grid arrays of 1-based native-pixel column/row indices, shape
        ``(ortho_lines, ortho_samples)``. A value of 0 in either means no
        native pixel maps to that ortho cell.
    fill_value : float
        Value written to ortho cells with no corresponding native pixel.

    Returns
    -------
    np.ndarray
        Shape ``(ortho_lines, ortho_samples, bands)``.
    """
    n_ortho_lines, n_ortho_samples = glt_x.shape
    n_bands = cube.shape[-1]

    valid = (glt_x > 0) & (glt_y > 0)
    out = np.full((n_ortho_lines, n_ortho_samples, n_bands), fill_value, dtype=cube.dtype)
    out[valid] = cube[glt_y[valid] - 1, glt_x[valid] - 1]
    return out


# --------------------------------
# Called by: (user / external callers)
# Calls:     _read_envi, read_glt, apply_glt, _write_envi_header
# --------------------------------
def orthorectify(in_envi_hdr_path: str, nc_path: str, out_basename: str) -> tuple[str, str]:
    """
    Orthorectify an ENVI file (e.g. apply_oe's native-grid reflectance
    output) onto EMIT's map-projected ortho grid, using the GLT carried in
    an EMIT L1B RAD or OBS netCDF file.

    Note this can be memory-heavy for full scenes: the output array is
    ``ortho_lines x ortho_samples x bands`` in memory at once (e.g. for a
    typical EMIT scene with a 285-band reflectance cube, several GB).

    Parameters
    ----------
    in_envi_hdr_path : str
        Path to the ``.hdr`` file of the native-grid ENVI raster to
        orthorectify (BIL, BIP, or BSQ; the matching data file is assumed to
        sit alongside it with the ``.hdr`` suffix stripped).
    nc_path : str
        Path to the EMIT L1B RAD or OBS netCDF file carrying the GLT for
        this scene.
    out_basename : str
        Output path without extension.  A ``.ortho`` data file (BIP) and a
        ``.ortho.hdr`` header are written next to each other.

    Returns
    -------
    ortho_path : str
    hdr_path : str
    """
    cube = _read_envi(in_envi_hdr_path)
    glt = read_glt(nc_path)

    ortho = apply_glt(cube, glt["glt_x"], glt["glt_y"])
    n_ortho_lines, n_ortho_samples, n_bands = ortho.shape

    ortho_path = out_basename + ".ortho"
    np.ascontiguousarray(ortho).tofile(ortho_path)  # (lines, samples, bands) C-order == BIP

    gt = glt["geotransform"]
    map_info = (
        f"Geographic Lat/Lon, 1.0000, 1.0000, {gt[0]:.6f}, {gt[3]:.6f}, "
        f"{abs(gt[1]):.8f}, {abs(gt[5]):.8f}, WGS-84, units=Degrees"
    )

    hdr_path = ortho_path + ".hdr"
    _write_envi_header(
        hdr_path,
        samples=n_ortho_samples,
        lines=n_ortho_lines,
        bands=n_bands,
        interleave="bip",
        map_info=map_info,
        coord_sys=glt["spatial_ref"],
        description="EMIT GLT orthorectified output",
    )
    return ortho_path, hdr_path
