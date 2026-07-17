"""
Tests for emit_nc:

Synthetic EMIT L1B RAD and OBS netCDF (HDF5-backed) files are constructed in
a temporary directory for each test so no real EMIT granule is required. The
structure mirrors the actual EMIT L1B product layout (verified against a
real EMIT_L1B_RAD/OBS granule pair).
"""

import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Import the module directly by path (repo root is flat, no package install
# required to run these tests).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location(
    "emit_nc",
    Path(__file__).resolve().parents[1] / "emit_nc.py",
)
emit_nc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(emit_nc)

convert_rad = emit_nc.convert_rad
convert_loc = emit_nc.convert_loc
convert_obs = emit_nc.convert_obs
convert_emit_nc = emit_nc.convert_emit_nc
LOC_BAND_NAMES = emit_nc.LOC_BAND_NAMES
apply_glt = emit_nc.apply_glt
read_glt = emit_nc.read_glt
orthorectify = emit_nc.orthorectify
_write_envi_header = emit_nc._write_envi_header
_read_envi = emit_nc._read_envi

# ---------------------------------------------------------------------------
# Synthetic netCDF (HDF5) fixtures
# ---------------------------------------------------------------------------

N_LINES, N_SAMPLES, N_BANDS = 4, 5, 6
NO_DATA = -9999.0

WAVELENGTHS = np.array([400.0, 420.0, 440.0, 460.0, 480.0, 500.0], dtype=np.float32)
FWHM = np.full(N_BANDS, 8.5, dtype=np.float32)

OBS_BAND_NAMES = [
    "Path length (sensor-to-ground in meters)",
    "To-sensor azimuth (0 to 360 degrees CW from N)",
    "To-sensor zenith (0 to 90 degrees from zenith)",
    "To-sun azimuth (0 to 360 degrees CW from N)",
    "To-sun zenith (0 to 90 degrees from zenith)",
    "Solar phase",
    "Slope",
    "Aspect",
    "Cosine(i)",
    "UTC Time (decimal hours for mid-line pixels)",
    "Earth-sun distance (AU)",
]
N_OBS_BANDS = len(OBS_BAND_NAMES)


def _make_location_group(f: h5py.File, lon, lat, elev) -> None:
    loc = f.create_group("location")
    loc.create_dataset("lon", data=lon)
    loc.create_dataset("lat", data=lat)
    loc.create_dataset("elev", data=elev)
    # glt_x/glt_y intentionally omitted: the converter does not use them.


def _make_rad_nc(path: Path, lon, lat, elev) -> Path:
    """Write a minimal synthetic EMIT L1B RAD netCDF-like H5 file."""
    rng = np.random.default_rng(0)
    radiance = rng.uniform(0, 50, size=(N_LINES, N_SAMPLES, N_BANDS)).astype(np.float32)

    with h5py.File(path, "w") as f:
        ds = f.create_dataset("radiance", data=radiance)
        ds.attrs["_FillValue"] = np.float32(NO_DATA)
        ds.attrs["units"] = b"uW/cm^2/SR/nm"

        sbp = f.create_group("sensor_band_parameters")
        sbp.create_dataset("wavelengths", data=WAVELENGTHS)
        sbp.create_dataset("fwhm", data=FWHM)

        _make_location_group(f, lon, lat, elev)

    return path


def _make_obs_nc(path: Path, lon, lat, elev) -> Path:
    """Write a minimal synthetic EMIT L1B OBS netCDF-like H5 file."""
    rng = np.random.default_rng(1)
    obs = rng.uniform(0, 100, size=(N_LINES, N_SAMPLES, N_OBS_BANDS)).astype(np.float32)
    obs[:, :, 9] = 16.25  # UTC time already in decimal hours

    with h5py.File(path, "w") as f:
        ds = f.create_dataset("obs", data=obs)
        ds.attrs["_FillValue"] = np.float32(NO_DATA)

        sbp = f.create_group("sensor_band_parameters")
        sbp.create_dataset(
            "observation_bands",
            data=np.array([n.encode() for n in OBS_BAND_NAMES], dtype=object),
        )

        _make_location_group(f, lon, lat, elev)

    return path


@pytest.fixture
def nc_pair(tmp_path):
    rng = np.random.default_rng(2)
    lon = rng.uniform(-120.5, -120.0, size=(N_LINES, N_SAMPLES)).astype(np.float64)
    lat = rng.uniform(34.5, 35.0, size=(N_LINES, N_SAMPLES)).astype(np.float64)
    elev = rng.uniform(100, 500, size=(N_LINES, N_SAMPLES)).astype(np.float64)

    rad_path = _make_rad_nc(tmp_path / "EMIT_L1B_RAD_001_test.nc", lon, lat, elev)
    obs_path = _make_obs_nc(tmp_path / "EMIT_L1B_OBS_001_test.nc", lon, lat, elev)
    return rad_path, obs_path, lon, lat, elev


# ---------------------------------------------------------------------------
# convert_rad
# ---------------------------------------------------------------------------


def test_convert_rad_files_created(tmp_path, nc_pair):
    rad_nc, _, *_ = nc_pair
    base = str(tmp_path / "out")
    rad_path, hdr_path = convert_rad(str(rad_nc), base)
    assert Path(rad_path).exists()
    assert Path(hdr_path).exists()


def test_convert_rad_file_size(tmp_path, nc_pair):
    """BIL float32: file size = lines x bands x samples x 4 bytes."""
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    rad_path, _ = convert_rad(str(rad_nc), base)
    expected = N_LINES * N_BANDS * N_SAMPLES * 4
    assert Path(rad_path).stat().st_size == expected


def test_convert_rad_values_passthrough(tmp_path, nc_pair):
    """EMIT radiance is already physical — output should equal the source array exactly."""
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    convert_rad(str(rad_nc), base)

    raw = np.fromfile(base + ".rad", dtype=np.float32)
    bil = raw.reshape(N_LINES, N_BANDS, N_SAMPLES).transpose(0, 2, 1)

    with h5py.File(rad_nc, "r") as f:
        expected = f["radiance"][:]

    np.testing.assert_array_equal(bil, expected)


def test_convert_rad_header_content(tmp_path, nc_pair):
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    _, hdr_path = convert_rad(str(rad_nc), base)
    hdr = Path(hdr_path).read_text()
    assert "interleave = bil" in hdr
    assert "data type = 4" in hdr
    assert "400.000000" in hdr  # first wavelength


def test_convert_rad_chunking_matches_single_shot(tmp_path, nc_pair):
    """A small chunk_rows should produce identical output to the default."""
    rad_nc, *_ = nc_pair
    base_a = str(tmp_path / "a")
    base_b = str(tmp_path / "b")
    convert_rad(str(rad_nc), base_a, chunk_rows=64)
    convert_rad(str(rad_nc), base_b, chunk_rows=1)

    a = np.fromfile(base_a + ".rad", dtype=np.float32)
    b = np.fromfile(base_b + ".rad", dtype=np.float32)
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# convert_loc
# ---------------------------------------------------------------------------


def test_convert_loc_files_created(tmp_path, nc_pair):
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    loc_path, hdr_path = convert_loc(str(rad_nc), base)
    assert Path(loc_path).exists()
    assert Path(hdr_path).exists()


def test_convert_loc_file_size(tmp_path, nc_pair):
    """BIL float32: lines x 3 bands x samples x 4 bytes."""
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    loc_path, _ = convert_loc(str(rad_nc), base)
    expected = N_LINES * 3 * N_SAMPLES * 4
    assert Path(loc_path).stat().st_size == expected


def test_convert_loc_band_names_in_header(tmp_path, nc_pair):
    rad_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    _, hdr_path = convert_loc(str(rad_nc), base)
    hdr = Path(hdr_path).read_text()
    for name in LOC_BAND_NAMES:
        assert name in hdr


def test_convert_loc_values(tmp_path, nc_pair):
    """LOC band order should be [longitude, latitude, elevation], matching the source."""
    rad_nc, _, lon, lat, elev = nc_pair
    base = str(tmp_path / "out")
    loc_path, _ = convert_loc(str(rad_nc), base)

    raw = np.fromfile(loc_path, dtype=np.float32)
    bil = raw.reshape(N_LINES, 3, N_SAMPLES).transpose(0, 2, 1)

    expected = np.stack([lon, lat, elev], axis=-1).astype(np.float32)
    np.testing.assert_allclose(bil, expected, rtol=1e-5)


def test_convert_loc_reads_from_obs_file_too(tmp_path, nc_pair):
    """The location group is duplicated in the OBS file; convert_loc should work from either."""
    _, obs_nc, lon, lat, elev = nc_pair
    base = str(tmp_path / "out")
    loc_path, _ = convert_loc(str(obs_nc), base)

    raw = np.fromfile(loc_path, dtype=np.float32)
    bil = raw.reshape(N_LINES, 3, N_SAMPLES).transpose(0, 2, 1)
    expected = np.stack([lon, lat, elev], axis=-1).astype(np.float32)
    np.testing.assert_allclose(bil, expected, rtol=1e-5)


# ---------------------------------------------------------------------------
# convert_obs
# ---------------------------------------------------------------------------


def test_convert_obs_files_created(tmp_path, nc_pair):
    _, obs_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    obs_path, hdr_path = convert_obs(str(obs_nc), base)
    assert Path(obs_path).exists()
    assert Path(hdr_path).exists()


def test_convert_obs_file_size(tmp_path, nc_pair):
    """BIP float32: lines x samples x 11 bands x 4 bytes."""
    _, obs_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    obs_path, _ = convert_obs(str(obs_nc), base)
    expected = N_LINES * N_SAMPLES * N_OBS_BANDS * 4
    assert Path(obs_path).stat().st_size == expected


def test_convert_obs_interleave_is_bip(tmp_path, nc_pair):
    _, obs_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    _, hdr_path = convert_obs(str(obs_nc), base)
    assert "interleave = bip" in Path(hdr_path).read_text()


def test_convert_obs_band_names_from_file(tmp_path, nc_pair):
    """Band names should be read from the file's own observation_bands dataset."""
    _, obs_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    _, hdr_path = convert_obs(str(obs_nc), base)
    hdr = Path(hdr_path).read_text()
    for name in OBS_BAND_NAMES:
        assert name in hdr


def test_convert_obs_values_passthrough(tmp_path, nc_pair):
    """EMIT OBS time band is already decimal hours — values pass through unchanged."""
    _, obs_nc, *_ = nc_pair
    base = str(tmp_path / "out")
    obs_path, _ = convert_obs(str(obs_nc), base)

    raw = np.fromfile(obs_path, dtype=np.float32).reshape(N_LINES, N_SAMPLES, N_OBS_BANDS)
    time_band = raw[:, :, 9]
    np.testing.assert_allclose(time_band, 16.25, rtol=1e-5)

    with h5py.File(obs_nc, "r") as f:
        expected = f["obs"][:]
    np.testing.assert_array_equal(raw, expected)


# ---------------------------------------------------------------------------
# convert_emit_nc (end-to-end triplet)
# ---------------------------------------------------------------------------


def test_convert_emit_nc_all_files_created(tmp_path, nc_pair):
    rad_nc, obs_nc, *_ = nc_pair
    paths = convert_emit_nc(str(rad_nc), str(obs_nc), str(tmp_path))
    for key in ("rad", "rad_hdr", "loc", "loc_hdr", "obs", "obs_hdr"):
        assert key in paths
        assert Path(paths[key]).exists(), f"Missing: {key}"


def test_convert_emit_nc_subdir(tmp_path, nc_pair):
    """With subdir=True (default) files should land in <out>/<rad_stem>/."""
    rad_nc, obs_nc, *_ = nc_pair
    paths = convert_emit_nc(str(rad_nc), str(obs_nc), str(tmp_path))
    stem = Path(rad_nc).stem
    assert Path(paths["rad"]).parent.name == stem


def test_convert_emit_nc_no_subdir(tmp_path, nc_pair):
    """With subdir=False files should land directly in out_root."""
    rad_nc, obs_nc, *_ = nc_pair
    paths = convert_emit_nc(str(rad_nc), str(obs_nc), str(tmp_path), subdir=False)
    assert Path(paths["rad"]).parent == tmp_path


# ---------------------------------------------------------------------------
# apply_glt / read_glt / orthorectify
# ---------------------------------------------------------------------------

GEOTRANSFORM = np.array([-120.5, 0.0005, 0.0, 35.0, 0.0, -0.0005])
SPATIAL_REF = 'GEOGCS["WGS 84",DATUM["WGS_1984"]]'


def test_apply_glt_places_pixels_and_fills_nodata():
    # 2x3 native cube, 1 band, distinctive values so placement is obvious.
    cube = np.arange(6, dtype=np.float32).reshape(2, 3, 1)

    # 2x2 ortho grid: three cells map to native pixels (1-based), one is nodata.
    glt_x = np.array([[1, 3], [0, 2]], dtype=np.int32)
    glt_y = np.array([[1, 2], [0, 1]], dtype=np.int32)

    ortho = apply_glt(cube, glt_x, glt_y, fill_value=-9999.0)

    assert ortho.shape == (2, 2, 1)
    np.testing.assert_array_equal(ortho[0, 0], cube[0, 0])  # (y=1,x=1) -> native (0,0)
    np.testing.assert_array_equal(ortho[0, 1], cube[1, 2])  # (y=2,x=3) -> native (1,2)
    np.testing.assert_array_equal(ortho[1, 0], [-9999.0])   # glt 0 -> nodata
    np.testing.assert_array_equal(ortho[1, 1], cube[0, 1])  # (y=1,x=2) -> native (0,1)


def test_apply_glt_multiband_consistent():
    cube = np.random.default_rng(3).uniform(0, 1, size=(4, 5, 3)).astype(np.float32)
    glt_x = np.array([[2, 5], [0, 3]], dtype=np.int32)
    glt_y = np.array([[1, 4], [0, 2]], dtype=np.int32)

    ortho = apply_glt(cube, glt_x, glt_y)

    np.testing.assert_array_equal(ortho[0, 0], cube[0, 1])
    np.testing.assert_array_equal(ortho[0, 1], cube[3, 4])
    np.testing.assert_array_equal(ortho[1, 1], cube[1, 2])


def test_read_glt(tmp_path):
    glt_x = np.array([[0, 1], [2, 3]], dtype=np.int32)
    glt_y = np.array([[0, 1], [1, 2]], dtype=np.int32)

    nc_path = tmp_path / "glt_test.nc"
    with h5py.File(nc_path, "w") as f:
        loc = f.create_group("location")
        loc.create_dataset("glt_x", data=glt_x)
        loc.create_dataset("glt_y", data=glt_y)
        f.attrs["geotransform"] = GEOTRANSFORM
        f.attrs["spatial_ref"] = SPATIAL_REF.encode()

    glt = read_glt(str(nc_path))
    np.testing.assert_array_equal(glt["glt_x"], glt_x)
    np.testing.assert_array_equal(glt["glt_y"], glt_y)
    np.testing.assert_allclose(glt["geotransform"], GEOTRANSFORM)
    assert glt["spatial_ref"] == SPATIAL_REF


@pytest.mark.parametrize("interleave", ["bil", "bip", "bsq"])
def test_read_envi_roundtrip(tmp_path, interleave):
    lines, samples, bands = 3, 4, 2
    cube = np.random.default_rng(4).uniform(0, 100, size=(lines, samples, bands)).astype(
        np.float32
    )

    data_path = tmp_path / f"test.{interleave}"
    hdr_path = str(data_path) + ".hdr"
    with open(data_path, "wb") as out:
        if interleave == "bsq":
            out.write(np.ascontiguousarray(cube.transpose(2, 0, 1)).tobytes())
        elif interleave == "bil":
            for i in range(lines):
                out.write(cube[i].T.tobytes(order="C"))
        else:  # bip
            out.write(np.ascontiguousarray(cube).tobytes())

    _write_envi_header(
        hdr_path, samples=samples, lines=lines, bands=bands, interleave=interleave
    )

    result = _read_envi(hdr_path)
    np.testing.assert_array_equal(result, cube)


def test_orthorectify_end_to_end(tmp_path):
    # A tiny "isofit output"-style native-grid ENVI file, 2 bands, BIP.
    native = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    native_path = tmp_path / "reflectance.bip"
    native_hdr = str(native_path) + ".hdr"
    with open(native_path, "wb") as out:
        out.write(np.ascontiguousarray(native).tobytes())
    _write_envi_header(native_hdr, samples=3, lines=2, bands=2, interleave="bip")

    glt_x = np.array([[1, 2], [0, 3]], dtype=np.int32)
    glt_y = np.array([[1, 1], [0, 2]], dtype=np.int32)
    nc_path = tmp_path / "glt.nc"
    with h5py.File(nc_path, "w") as f:
        loc = f.create_group("location")
        loc.create_dataset("glt_x", data=glt_x)
        loc.create_dataset("glt_y", data=glt_y)
        f.attrs["geotransform"] = GEOTRANSFORM
        f.attrs["spatial_ref"] = SPATIAL_REF.encode()

    out_base = str(tmp_path / "ortho_out")
    ortho_path, hdr_path = orthorectify(native_hdr, str(nc_path), out_base)

    raw = np.fromfile(ortho_path, dtype=np.float32).reshape(2, 2, 2)
    np.testing.assert_array_equal(raw[0, 0], native[0, 0])
    np.testing.assert_array_equal(raw[0, 1], native[0, 1])
    np.testing.assert_array_equal(raw[1, 0], [-9999.0, -9999.0])
    np.testing.assert_array_equal(raw[1, 1], native[1, 2])

    hdr = Path(hdr_path).read_text()
    assert "map info" in hdr
    assert "-120.500000" in hdr
    assert SPATIAL_REF in hdr
