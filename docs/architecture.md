# isoio architecture

`isoio` is a collection of **readers** and **writers** for ISOFIT data products.
Readers convert on-disk products into a single, shared in-memory format (an
`xarray.Dataset`), and writers consume that same format. Standardizing on one
format is what lets any reader feed any writer without bespoke conversions.

## High-level flow

An input product is routed through dispatch to a matching reader, collapses to the
common `xarray.Dataset`, then flows out through a chosen writer to a saved product.

```mermaid
flowchart LR
    in["Input product<br/>(ENVI, NetCDF, GeoTIFF…)"]

    dispatch{{"engine=isoio<br/>dispatch"}}

    subgraph readers["Readers"]
        direction TB
        r_envi["ENVI"]
        r_nc["NetCDF"]
        r_tif["GeoTIFF"]
    end

    common(["Common<br/>xarray.Dataset"])

    subgraph writers["Writers"]
        direction TB
        w_envi["ENVI"]
        w_nc["NetCDF"]
        w_zarr["Zarr"]
    end

    out["Saved product"]

    in --> dispatch
    dispatch -->|picks best match| r_envi & r_nc & r_tif
    r_envi & r_nc & r_tif --> common
    common -->|choose writer| w_envi & w_nc & w_zarr
    w_envi & w_nc & w_zarr --> out

    classDef hub fill:#e8f0fe,stroke:#4285f4,stroke-width:2px;
    class common hub;
```

The pinch at the **common `xarray.Dataset`** is the point — every reader fans in to
it, every writer fans out from it, so any input format can become any output format.

## The xarray backend connection

`isoio` plugs into xarray as a set of **backends**, so the entry point is xarray's
own `xr.open_dataset(...)` — there is no separate `isoio` open API to learn. You
select a backend with the `engine=` argument:

```python
import xarray as xr

# Auto-detect: dispatch inspects the path and picks the matching reader
ds = xr.open_dataset("scene.hdr", engine="isoio")

# Explicit reader: skip dispatch and use a named reader directly
ds = xr.open_dataset("scene.hdr", engine="isoio-envi")
ds = xr.open_dataset("scene.nc",  engine="isoio-netcdf")
```

Every call returns the same common `xarray.Dataset` (see the contract below),
regardless of which engine produced it.

### How the engines are wired

Each engine name maps to a `BackendEntrypoint` class through the
`xarray.backends` **entry points** declared in `pyproject.toml`:

```toml
[project.entry-points."xarray.backends"]
isoio      = "isoio.readers.dispatch:IsoioBackend"
isoio-envi = "isoio.readers.envi:Envi"
```

xarray discovers these on import, so `engine="<name>"` resolves to the class on the
right. There are two flavors:

- **`engine="isoio"` → `IsoioBackend` (dispatch).** It doesn't read any format
  itself. It asks the registry (`find_reader`) for the first reader whose
  `guess_can_open` matches the path, then delegates `open_dataset` to it. Use this
  when you don't want to hard-code the product type.
- **`engine="isoio-<fmt>"` → a concrete reader** (e.g. `Envi`). This bypasses
  dispatch and opens the file with exactly that reader. Use it to force a format or
  when auto-detection would be ambiguous.

```mermaid
flowchart LR
    entry["xr.open_dataset(path, engine=…)"]

    subgraph ep["xarray.backends entry points"]
        e_auto["isoio"]
        e_envi["isoio-envi"]
        e_nc["isoio-netcdf"]
    end

    dispatch{{"IsoioBackend<br/>find_reader(path)"}}
    reg["registry<br/>READERS"]

    subgraph rd["Concrete readers"]
        direction TB
        envi["Envi"]
        nc["NetCDF"]
    end

    common(["Common<br/>xarray.Dataset"])

    entry --> e_auto & e_envi & e_nc
    e_auto --> dispatch
    dispatch -->|guess_can_open| reg
    reg -->|selected reader| dispatch
    dispatch -.delegates.-> envi & nc
    e_envi --> envi
    e_nc --> nc
    envi & nc --> common

    classDef hub fill:#e8f0fe,stroke:#4285f4,stroke-width:2px;
    class common hub;
```

### Adding a new engine

A reader becomes an engine in two steps: subclass `Reader` and set its `name`
(this auto-registers it into `READERS` via `__init_subclass__`, so dispatch can
find it), then add an `xarray.backends` entry point named `isoio-<name>` pointing
at the class. After that, both `engine="isoio"` (via dispatch) and
`engine="isoio-<name>"` (direct) can open the format — no framework changes
required.

## System diagram

```mermaid
flowchart TB
    subgraph disk_in["On-disk products"]
        envi_files["ENVI raster<br/>(.hdr + .img/.dat)"]
        future_in["future formats…"]
    end

    subgraph xarray["xarray entry"]
        eng_auto["engine=isoio<br/>(auto-detect)"]
        eng_envi["engine=isoio-envi<br/>(explicit)"]
    end

    subgraph pkg["isoio package"]
        direction TB

        subgraph readers["readers/"]
            dispatch["IsoioBackend<br/>(dispatch.py)"]
            envi_reader["Envi reader<br/>(envi.py)"]
            reader_tmpl["TemplateReader<br/>(template.py)"]
        end

        registry["registry.py<br/>READERS / WRITERS<br/>find_reader · get_writer"]

        core["core.py<br/>Reader(BackendEntrypoint)<br/>Writer<br/>__init_subclass__ auto-register"]

        fmt["format.py<br/>common-format contract<br/>DIMS · DATA_VAR · BAND_DIM"]

        subgraph writers["writers/"]
            writer_tmpl["TemplateWriter<br/>validate() + _write()"]
            future_w["future product writers…"]
        end
    end

    common["xarray.Dataset<br/>(band, y, x) · band_data<br/>band/wavelength/fwhm · attrs"]

    subgraph disk_out["On-disk products"]
        out_files["written products…"]
    end

    %% open flow
    envi_files --> eng_auto & eng_envi
    future_in -.-> eng_auto
    eng_auto --> dispatch
    eng_envi --> envi_reader
    dispatch -->|find_reader| registry
    registry -->|selected class| dispatch
    dispatch -->|delegates open_dataset| envi_reader
    envi_reader --> common
    reader_tmpl -.-> common

    %% write flow
    common --> writer_tmpl
    writer_tmpl -->|validate against contract| out_files
    future_w -.-> out_files

    %% structural relationships
    envi_reader -. subclass .-> core
    reader_tmpl -. subclass .-> core
    writer_tmpl -. subclass .-> core
    core -->|register on subclass| registry
    fmt -.->|shared constants| envi_reader
    fmt -.->|shared constants| writer_tmpl
    common -.->|defined by| fmt

    classDef contract fill:#e8f0fe,stroke:#4285f4,stroke-width:2px;
    class common,fmt contract;
```

## How to read it

- **Two entry points, one destination.** `engine="isoio-envi"` goes straight to
  the `Envi` reader; `engine="isoio"` hits `IsoioBackend`, which asks the
  **registry** (`find_reader`) which reader claims the path, then delegates to it.
  Both converge on the **common `xarray.Dataset` format**.
- **`format.py` is the contract** (highlighted). Every reader produces it and every
  writer consumes it — that's the pivot that lets any reader feed any writer.
- **`core.py` + registry are the backbone.** Concrete readers/writers subclass the
  bases in `core.py`, and `__init_subclass__` auto-registers them into
  `READERS`/`WRITERS` on import — no manual wiring.
- **Writers validate, then write.** A writer checks the dataset carries its
  required vars/coords/dims before serializing.
- **Dotted lines are extension points** — `TemplateReader`, `TemplateWriter`, and
  the "future…" nodes show where new formats plug in without touching the
  framework.

## Common format contract

See [`isoio/format.py`](../isoio/format.py) for the authoritative definition.

| Aspect       | Contract                                                             |
| ------------ | -------------------------------------------------------------------- |
| Dimensions   | Ordered `("band", "y", "x")`                                         |
| Data var     | `band_data` with dims `("band", "y", "x")`                           |
| Coordinates  | `band` (1-based); optional `wavelength`/`fwhm` tied to `band`        |
| Attributes   | Product metadata on `Dataset.attrs`, mirrored onto `band_data.attrs` |
```
