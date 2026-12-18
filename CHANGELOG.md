# Changes

What changed in each release, newest first. The version is in `pyproject.toml`; a release
has a matching git tag.

## Unreleased

- **Contours coloured by level** (Figure workspace): a contour layer's *Colour by level*
  (under Look) draws each level in its own colour from a colormap (with *Reverse*), from
  the lowest level to the highest; a diverging map keeps white at 0. Its legend line
  and the contour key use the same colours.
- **Fix**: **Save animation** (GIF or MP4) in the Figure workspace's Export dialog failed
  with "name 'config' is not defined" before drawing anything.
- **CM1 output in a zarr store**: a run folder holding `cm1out.zarr`, as written by
  `output_format = 3` (zarr with ZFP compression) in the cm1r22.0_NSSL fork of CM1, opens
  as a CM1 run. Fields, coordinates and times are read as from `cm1out.nc`. While the run
  is going, only finished output times are shown (those the store's metadata lists), and
  **Reopen** picks up new ones. Each field is read and cached as a whole volume, since its
  chunks hold all levels. A folder with both netCDF files and a store is read from the
  netCDF files. Pressure decomposition is not offered on these runs, because it writes
  its fields into the output files. Needs `numcodecs` and `zfpy`
  (`conda install -c conda-forge numcodecs zfpy`, now in `environment.yml`).
- **Terrain in CM1 zarr runs**: with `zs` and `zhval` in the output, the levels follow the
  ground, which may move with the domain. Heights above ground or sea level, maps at a
  height, sections, soundings and the 3D view use each output time's own level heights,
  and the fields `zagl` and `zmsl` are offered. The ground line in sections, the ground
  in the 3D view and the sounding's surface height are still the first time's.
- **Fix**: see-through isosurfaces (and the volume layer's surfaces) in the 3D view no
  longer look inside out when seen from below or from inside the scene. Their triangles
  were drawn in the order they were made, bottom up, so above the camera the far side was
  drawn over the near one. The browser now orders them farthest first for the camera
  whenever the scene is drawn and each time you let go after rotating, zooming or
  panning. While you drag, the old order holds until you let go.
- **Fix**: runs on a **stretched horizontal grid** (CM1's `stretch_x` / `stretch_y`) are
  placed by their real grid coordinates, not a mean spacing. Zooming in on the map showed
  only a small box around the middle of the view; clicked soundings, cross-sections, the
  3D view, streamlines and parcels, time-series and azimuthal regions, tracking and swath
  shifts looked up cells away from where they are. The map draws a stretched window on
  even pixels, each showing the cell it lies in, and the run's spacing reads as a range
  (e.g. "250–7000 m (stretched)").
- **Log colour scale on the map and cross-section**: **Scale → Logarithmic** in a fill's
  Style drawer (the first fill's and every more fill's). With Auto range on, the scale runs
  up to the decade above the largest value shown (37 → 100) and down to the decade below
  its 1st percentile, 6 decades at most. A field with negative values (u, v, w, vorticity)
  gets a **symmetric log** scale instead: ± the decade above its largest |value|, linear
  within 1/1000 of that and log beyond, with its diverging colours white at 0 (a small
  negative noise, as in a mixing ratio, keeps the plain log scale). A figure made from the
  map or section keeps it; in the Figure workspace, a log fill whose range crosses 0 is now
  drawn symlog (it used to leave the negative values blank).

## 2.4.0 (2026-12-07)

- **Okubo–Weiss** is in s⁻² (the equation's own units), no longer scaled to 10⁻⁴ s⁻².
- **Fix**: the server no longer accepts connections from pages of any site by default
  (`ATMO3D_ORIGINS` was `*`): without it only the server's own host may connect, so another
  website in your browser cannot drive the viewer. Behind a proxy, set `ATMO3D_ORIGINS`.
- **Fix**: public mode writes only to the cache's `public/` and `switch/` folders (not the
  demo run or caches beside them), and downloads no NEXRAD volumes.
- **Fix**: public mode checks a series or track file's path as it is opened (after `$VAR`
  and `~` are expanded), not as typed; the track file's storm list is checked too.
- **Fix**: two atmo3d processes starting together no longer break the cached demo copy.
- **Field menus** are no longer hidden behind or cut off by the panel beside the map (or any
  other part of the page around their button).
- **Public mode for a hosted demo**: `atmo3d --public RUN [RUN ...]` (or `ATMO3D_PUBLIC=1`)
  is a view-only viewer anyone can open. It shows only the runs given (a list first when
  there are several; a WoFS run's members and a radar run's regridded copy count as part
  of it) and ignores `?session=` and `?model=`. Settings, sessions, data export, saved
  series and tracks, Your fields, Clear cache and Reload are grayed out with a note; the
  Figure workspace, Parcels (trajectories) and the pressure decomposition are not offered,
  and the radar regrid settings and NEXRAD fetching are fixed or off. Nothing is written
  outside the cache folder and no figure code runs. 3D scenes use a quarter of the usual
  voxel budget (no Full). At most `ATMO3D_PUBLIC_SESSIONS` pages (default 3) are open at
  once (the next visitor gets a "busy" page), and a page idle for
  `ATMO3D_PUBLIC_IDLE_MIN` minutes (default 10) is closed. `ATMO3D_PREFIX` serves the
  viewer under a URL prefix behind a proxy, and `ATMO3D_ORIGINS` names the hosts whose pages
  may open its websocket (unset: the server's own host only). See [Host a public demo](https://bobbysaba.com/docs/atmo3d/help/public-demo/).
- **Fix**: a restarted server finds its own port again instead of moving to the next one
  while its last connections close.
- **Fix**: a closed browser tab's session is now freed after 30 s as intended (the setting
  was passed to the server under a name it ignored, so its own 15 to 30 s applied).
- **3D volume**: the 3D workspace and 3D scene figures can draw the whole of a 3D field,
  translucent (*Volume*: field, colormap, range, opacity), faint at the bottom of its
  range and solid at the top (a signed field: clear at 0). Radar runs start with a volume
  of reflectivity instead of isosurfaces; model runs keep isosurfaces and can add one.
  Sessions and figures keep it. See [Volume](https://bobbysaba.com/docs/atmo3d/guides/3d/#volume).
- **Radar 3D floor**: at height 0 it is the lowest sweep laid on the ground (it was the
  field sampled at 0 km, which the beam only reaches near the radar).
- **Ragged CfRadial**: CfRadial files whose rays have different numbers of gates
  (`n_gates_vary`, fields on `n_points`, as the ATD MPAR files) open as radar runs; the
  short field names (`REF`, `VEL`, `ZDR`, `DBZ`, ...) are labelled and coloured like the
  long ones, `REF`/`DBZ` play reflectivity and `VEL` is dealiased. See
  [Radar volumes](https://bobbysaba.com/docs/atmo3d/guides/radar/).
- **Fix**: `atmo3d <radar folder>` on the command line crashed at start-up (it printed
  a grid size radar runs do not have).
- **Fix**: switching WoFS members reloaded the whole page, except between member 1 and
  the mean. Now only the data changes, and the view stays as it was. Members' level
  heights differ by a few metres, so they no longer have to match exactly.
- **Fix**: the radar PPI panel was empty in the browser (every radar run: CfRadial and
  NEXRAD Level II).
- **A cleaner home page (the run picker)**: filters by data type above the list (All,
  then each data type with runs, e.g. CM1, WoFS, Radar, with counts; a data type a
  package adds appears there too), one search box for names and folders (a pasted folder
  still lists the runs in it), and rows that show each run's data type, a few words on
  it (e.g. "43 volumes") and its folder, your recent runs in a section of their own
  first. A double click or Enter opens a run; the arrow keys move through the list. The
  data types' own sources (*NEXRAD from AWS…*) sit under *Get data*. The search for
  runs goes no deeper than before; the few words on a run are read for the rows shown
  only, and kept a few minutes. A radar run in a folder whose name has no date (an ATD
  `.../0423/cfrad`) is named by its first volume's date (*2022-04-23*), and
  its folder column shows the whole folder. A WoFS experiment keeps its folder's name
  (often the experiment's), its dates beside it (*36 members · 2022-05-23*, or
  *2022-05-23 to 2022-05-24* across 00 UTC). A data type names its runs with
  `Model.name(path)` (default: the folder's name).
- **A locator map in the 3D workspace** (runs on a map projection: WoFS, radar): a small
  map in the scene's upper-right corner, with the same coasts and borders as the map's
  inset, shows the domain and the 3D box on the Earth (before a box is chosen, the map's
  view, dashed). It follows the box as it changes and lets the scene under it still
  rotate. *Scene → Inset map* turns it off, apart from the map's own inset; sessions keep
  the choice.
- **The documentation moved to <https://bobbysaba.com/docs/atmo3d/>.** The pages are no
  longer in this repository (`docs/`, `mkdocs.yml` and the GitHub Pages site are gone).
  `README.md`, `CONTRIBUTING.md`, `DEVELOPING.md` and this file stay here. The old
  GitHub Pages address stops being updated.

## 2.3.0 (2026-11-24)

- **NEXRAD Level II**: a folder of WSR-88D Level II files (`KTLX20130520_195111_V06`,
  `.gz` or not) opens as a radar run, decoded by atmo3d itself. The low elevations'
  split cuts are merged into one sweep, and SAILS repeats are listed with their times.
  See [NEXRAD Level II](https://bobbysaba.com/docs/atmo3d/guides/radar/#nexrad-level-ii).
- **NEXRAD from AWS**: the run picker's *NEXRAD from AWS…* downloads a site's Level II
  volumes for a time window from the public archive and opens them; `atmo3d-nexrad` does
  the same from a shell (for login nodes: compute nodes often have no internet). New
  setting `radar_nexrad_dir`. See [From the AWS archive](https://bobbysaba.com/docs/atmo3d/guides/radar/#from-the-aws-archive).
- **Dealiased velocity**: radar runs with radial velocity also offer *Radial velocity
  (dealiased)*, unfolded sweep by sweep (region based). See
  [Dealiased velocity](https://bobbysaba.com/docs/atmo3d/guides/radar/#dealiased-velocity).
- **Live NEXRAD**: *Live* in *NEXRAD from AWS…* (and `atmo3d-nexrad SITE --live`) keeps
  fetching a site's new volumes as they come; a page at the newest time follows them
  (*Follow new volumes* in the PPI tool). See [Live](https://bobbysaba.com/docs/atmo3d/guides/radar/#live).
- **Fix**: a cross-section of a run without winds (a NEXRAD Level II folder, a radar
  without retrieved `u`, `v`) failed with `KeyError: 'u'`; its wind vectors are now off.
- A run without the fields for any vector (no `u`, `v`: a NEXRAD Level II folder) no
  longer offers the *Vectors* menu on the map or in the cross-section, nor 3D vectors
  and streamlines; streamlines need the wind.
- **Fix**: a 3D box on a run without winds (a NEXRAD Level II folder) did nothing: the
  3D view failed as it first opened (`KeyError: None`) and the box was lost.
- **Extension API 1.1**: `viewer.picker.register_source` lets a data type add another way
  to get a run to the run picker ([the registration calls](https://bobbysaba.com/docs/atmo3d/extend/data-types/#the-registration-calls)).

## 2.2.0 (2026-11-24)

- **Your fields in the app**: ⚙ Settings has a *Your fields* tab (also *✎ Your fields…*
  at the bottom of every field menu) that edits your fields file, checks each field
  against the open run as you type, and applies it on *Save and apply*: no restart. A
  changed field is drawn again wherever it is shown. See
  [Your own derived fields](https://bobbysaba.com/docs/atmo3d/guides/user-fields/).
- **Layer functions** in your fields: `layer_mean`, `layer_integral`, `layer_max`,
  `layer_min` (between two heights, km above ground, or to `top`) and `at_height` make a
  2D column field, as the built-in updraft helicity is: `layer_mean(maximum(w, 0), 0, 3)`,
  `(at_height(tempc, 1) - at_height(tempc, 3)) / 2`.
- A loaded session's own fields are in the viewer's field menus at once (they needed a
  page reload).

## 2.1.0 (2026-11-24)

- **Your own computer**: atmo3d runs on Linux, macOS and Windows, and the tests run on all
  three. On macOS and Windows the reader processes now read 3D fields in parallel too
  (they hand reads back through the temporary folder, where Linux uses `/dev/shm`), and
  on Windows the run picker's search, the automatic cache size and `atmo3d bench` no
  longer fail. See [Installing](https://bobbysaba.com/docs/atmo3d/install/#on-your-own-computer).
- **Windows**: every text file atmo3d writes or reads (figure bundles, storm tracks, series,
  settings, user fields) is UTF-8. Saving a figure bundle or a storm file failed there, and
  a file written on one OS could read garbled on another. A test checks every `open`.
- **Saved figure scripts on Windows**: a bundle's script ran nowhere when a run's path was a
  Windows one (`C:\Users\...` in its docstring read as an escape); it does now.
- **Parcel colours**: the colour bar appears with the new colours, not a moment before them.
- **3D scenes without OpenGL**: on a machine with no working OpenGL, a 3D scene says why it
  was not drawn instead of crashing atmo3d (VTK crashes rather than raising, so a test
  picture is drawn once in a separate process first). See [Installing](https://bobbysaba.com/docs/atmo3d/install/#3d-scene-figures-and-opengl).
- **WoFS file names without colons**: WRF's `nocolons` names (`wrfout_d01_2022-05-23_22_00_00_1`,
  the only ones Windows allows) are read as the usual ones. See [WoFS](https://bobbysaba.com/docs/atmo3d/guides/wofs/).
- **Run names on Windows**: the run picker, the figure's run lists and difference maps name
  runs as `project/run`, as elsewhere, not by their whole path; the first-run window no
  longer fails when recent runs are on different drives.

## 2.0.0 (2026-11-24)

- **Field menus**: a field picker without a label (the map's and the cross-section's fill)
  no longer shows a made-up name such as "FieldSelect00506" above it, and the menu and its
  sections open beside the item hovered, in a toolbar pill or a floating window too, not
  shifted away from it.
- **Tests in parallel**: `pytest -n auto` (pytest-xdist, now in the environment and the
  `test` extra) runs the suite in one worker per CPU the job may use, at most 8; plain
  `pytest` still runs them one at a time. See [Developing](DEVELOPING.md#tests).
- **Tests by package**: `tests/core/` for the core and a folder per data-type package
  (`tests/cm1/`, `tests/wofs/`, `tests/radar/`, `tests/example/`), so `pytest tests/wofs`
  runs one package's tests; the `tests/<package>-tests.txt` lists are gone.
  `tools/new_datatype.py` writes a new type's test into `tests/<name>/`.
- **Figure workspace, new layout**: laid out as the viewer. A top bar (the runs, **Find**, New,
  undo and redo, Auto-redraw, Redraw, Export), a tool rail (**Layout**, **Layers**, **Look**,
  **Marks**, **Times**, **Runs**) with one drawer open at a time, and the preview with its time
  slider. The tree and the inspector are gone: a switch at the top of the drawer (*Figure · All
  plan views · Panel b · Layer*) says where a change goes and follows the panel clicked in the
  preview. Every setting the old editor had is still there, at every level it could be set at,
  drawn from one table of settings (a test checks none is lost). See [Figures](https://bobbysaba.com/docs/atmo3d/figures/#the-editor).
  - **Find** is in the top bar: it opens the setting's tool at the panel picked (else the
    figure), its section open and the setting marked; it reaches the runs' settings too.
  - What a panel sets for itself is marked, with ↺ to take it back; a shared layer changed in a
    panel offers *↺ Use the shared settings*. At the figure, and a kind's own settings at the
    kind, a section counts what differs from a new figure, and its reset goes back to a new
    figure's.
  - Soundings, series, distributions, profiles, joint distributions, azimuthal means and
    tables list their entries in Layers at the panel (add, move, copy, *In panel*, *One per
    run*); a 3D scene's surfaces, floor, vectors, streamlines and parcels are in Layers too.
    Sections are in Layers (all of them at *All cross-sections*, a panel's above its layers).
  - Annotations, the contour key and the maximum and minimum marks are in **Marks**; one placed
    by clicking opens there, one whose panels were all removed says so. A panel's area dragged,
    or a new zoom inset dragged, opens Layout at it.
  - The **Runs** tool lists each run's label, colour, time zero and storm track (the viewer's,
    a track file found beside the run or typed, and the storm in it), how several runs line up,
    adding and removing one.
  - Changing the grid's rows or columns redraws the grid map and lists the panels set aside at
    once. The Export dialog's image settings are the same table's as everything else.
  - The Figures guide is rewritten for the new layout.
  - Its accent is the viewer's cyan in place of amber: the mark on a setting a panel sets
    for itself, the box dragged on the preview, its dots, and the outline of the
    colour-vision preview.
- **Figure workspace, grid first**: the grid is the editor. Headers above the preview's columns
  and beside its rows name what each differs in (a run, a time, a height, a field); clicking one
  picks that row or column, and an edit made there is written to each of its panels (its time,
  look, titles, its share of the figure). Chips above the preview list the layers all plan views
  share, each opening it. A dot marks a panel with changes of its own, listed in its Layers with
  **Use the shared ones**. *What the grid varies* (Layout, at the figure) lists each row's and
  column's value, editable in place. A plan view or cross-section added to a free cell starts as
  a copy of the one beside it, at its own row's and column's run and time. See
  [Rows and columns](https://bobbysaba.com/docs/atmo3d/figures/panels/#picking-a-row-or-a-column).
- **Figure workspace, click a part of the preview**: clicking a panel's title, an axis label,
  a row label, a panel label, a legend, a colorbar, or the figure's title or legend opens that
  setting where it is set (its tool, the place that owns it, its section open, the setting
  outlined), as Find does; the part under the mouse is outlined. A colorbar opens at the figure,
  its row or column, or its panel, as its mode says; a shared one says which panels it serves and
  whose colours it shows, with **Jump to** buttons for that panel's fill, all colorbars and the
  panel's own colorbar settings. Clicking elsewhere in a panel still picks it, and the *Click*
  list's placing still comes first. See [Figures](https://bobbysaba.com/docs/atmo3d/figures/#the-editor).
- **The map's and the cross-section's layers on the figures' controls**: the Style drawer, More
  fills, Contours and Vectors of the map and of the Cross-section tool are now the same
  component as a figure's layers, from the same table of settings, so the names, ranges and
  help match (*Drawn*, *Draw as*, *Contour intervals*, *Line width*, ...). Settings show only
  where they apply: *Min* and *Max* when *Auto range* is off, *Contour intervals* for filled
  contours, *Minus run* and *Minus time* with a difference, *Arrows across* or *Streamline
  density* by the vectors' style (each keeps its value). Opacity and line width are number
  boxes (steps of 0.05 and 0.25) where they were sliders. See [The map](https://bobbysaba.com/docs/atmo3d/guides/map/).
- **Sessions keep the layers as they are drawn** (session FORMAT 3): the map's and the section's
  layers are saved in a figure layer's own keys (`field`, `z`, `reverse`, `minus`, ...). Sessions
  saved by 1.1.0 and earlier still open (read into the new form when loaded); a session saved
  now does not open in 1.1.0.
- **New figures start empty**: the Figure workspace opens on one plan view at the map's time
  that draws nothing, and the New dialog's colour fill starts at *None*: what the panels show
  is yours to add in the Layers tool. A fill chosen there is the panels' only layer (no
  contours or vectors added with it); the first plan view or cross-section added to a figure
  with no layers draws nothing either. Figures sent from the viewer's tools, templates, saved
  figures and `atmo3d render` are as before.

## 1.1.0 (2026-11-20)

- **Contributing**: a new page for first-time contributors (fork, set up, test, open a
  pull request, what review looks for), [Contributing](CONTRIBUTING.md); pull request and
  issue templates; the maintainer's side (collaborators, code owners, tag protection,
  releases) in [Developing](DEVELOPING.md#maintaining-the-repository).
- **Extension API 1.0**: what a data-type package may use is now named and versioned
  (`atmo3d.API_VERSION`): a minor release only adds to it. A data type says the version
  it is written for (`Model.api`); one the core cannot serve is left out with a warning.
  `atmo3d.testing.check_datatype(key, folder)` checks a data type against the contract
  in one call. See [Writing a data type](https://bobbysaba.com/docs/atmo3d/extend/data-types/).
- **The worked example of a data type**, `packages/example` (`atmo3d_example`): a small,
  real reader of gridded netCDF with named x, y, z and time (several times to a file, a
  staggered field, a unit converted on read, fill values), its synthetic run and tests,
  every file saying what is required and what is optional. Not installed with the app;
  CI runs its tests on every core change. See
  [Writing a data type](https://bobbysaba.com/docs/atmo3d/extend/data-types/#the-worked-example).
- `tools/new_datatype.py <name>` starts a data type as a copy of the example, renamed,
  with its tests: in this repository (`packages/<name>`), or as a package of your own
  (`--out DIR`).
- [A playbook for a coding agent](https://bobbysaba.com/docs/atmo3d/extend/agent-playbook/) that adds a data type: what to
  ask, how to inspect the files without loading them, when to stop and ask, and what to
  report. `AGENTS.md` at the top of the repository points agents to it.
- **Your own derived fields**: write a field as an expression in `fields.toml` (beside the
  settings file, or the `fields_file` setting), for example `expr = "tempc * 9/5 + 32"`,
  over the fields as the viewer shows them (display units), the built-in derived fields
  and derivatives such as `ddz.w`. They are listed under *User* in the field menus,
  marked as user-defined and not reviewed; one a run cannot compute is greyed out with the
  reason. Figures and sessions record the definitions they use, and reopen with them
  where the field is not defined (the figure's own wins where yours differs); data exports
  record the expression. Installed packages can add fields the same way
  (`atmo3d.fields` entry points). See [Your own derived fields](https://bobbysaba.com/docs/atmo3d/guides/user-fields/);
  the checklist for adding a built-in one is in
  [Developing](DEVELOPING.md#adding-a-derived-field).

## 1.0.0 (2026-11-19)

One core with a data type per package (CM1, WoFS and radar under `packages/`), and a
registration API for more ([Writing a data type](https://bobbysaba.com/docs/atmo3d/extend/data-types/#the-registration-calls)).

### Radar volumes
- A folder of CfRadial volumes (the bistatic KTLX files) opens as a run, read in native
  polar geometry. The map draws a sweep, a constant height or the column max / min; the PPI
  tool lists the sweeps and gives the gate and column under a click; cross-sections and 3D
  sample the volumes. New settings: `radar_sampling`, `radar_max_gap_km`. See
  [Radar volumes](https://bobbysaba.com/docs/atmo3d/guides/radar/).
- **Optional regrid**, off unless chosen: the toolbar's *Native sweeps | Regridded* switch
  opens a dialog that confirms the settings (`radar_regrid_*`) before opening a regular-grid
  run, so series, figures, sessions and derived wind fields work on radar. Views are labelled
  "regridded: method, spacing"; the settings are in the run's name and so in sessions,
  figures and exports.
- Radar tests on a synthetic radar with hand-worked answers (`tests/radar-tests.txt`).

### WoFS: no parcels
- WoFS runs no longer offer parcels: the Parcels tool is gone from their rail, and no
  trajectories are traced through their winds.

### Derived fields: audited, documented
- Every derived field's equation was reviewed (Phase 2b). A new **Derived fields** page
  in the guide lists each one: the equation as coded, units, sign, inputs and what it
  leaves out. Each field's note in the code is the page's "Leaves out / assumes" text.
- A derived field not yet reviewed (not in `fields.CONFIRMED`) is listed only under the
  hidden fields, marked "(unverified)". It still draws in saved figures.

### A real demo run
- `cm1view --demo` opens a real CM1 run instead of synthetic ones: CM1 r21.1's supercell
  case (Weisman and Rotunno 2000, quarter-circle hodograph), 1 km grid spacing, 44
  stretched levels (100 m at the ground to 500 m above 6 km), 2 h of output every 10 min
  and 1500 parcels, cut to an 80 × 80 km box around the split storms. It ships with the
  repository in `demo_data/supercell` (about 35 MB, 16-bit packed fields) and is copied to
  the cache folder once. `tools/make_real_demo.py` builds it from a full run.
- The synthetic runs are now test data only (`tests/synthetic.py`).

### Soundings drawn as images again
- The live skew-T, hodograph and profile panels are matplotlib images again, as before 0.6.0:
  the same drawing as the Figure workspace (45° isotherms at any size), click to expand,
  drag-box zoom and pan redrawn with clean axes, − and ⟲, SVG save, and the hover readout
  under each image. Sounding zoom limits are saved in sessions again. The browser-drawn
  Bokeh panels of 0.6.0 are gone; they saved little time (a redraw is about 0.3 s,
  against seconds to read the columns on a large grid).
- T / Td and hodograph lines back to 2.2 and 2.4 wide.
- **Click a point** and **Drag a box (area mean)** are two separate buttons (still one at a
  time, the chosen one lit), and **Domain mean** stays lit while the domain mean is shown.

### Runs still going
- A run the model is still writing opens with its finished output: the newest file is left
  out while it changed in the last `settle_seconds` (60) or will not open yet (locked by
  the writer, or half written). For WoFS the newest cycle waits until that member's file is
  done; the ensemble mean waits until every member's file of the cycle is done. The run
  picker's "This run" box names the files left out.
- **Reload run** (⟳ by the run's name) opens the run again with the output finished since,
  keeping the view (in place when nothing is new, else the page reopens on the same view).
- Parcel output that will not open (being written) no longer stops the run from opening:
  the run opens without parcels until a reload.

## 0.6.0 (2026-11-10)

WoFS and WRF ensemble output (members, the ensemble mean, terrain, map boundaries, several
storms per member); faster reads in parallel, and grids larger than the job's memory read in
parts; `cm1view bench` and `--timing` to size a job.

### Viewer

- A **cross-section with several layers computes them side by side** (extra fills, contours and vectors, up to 4 threads) instead of one after another.
- A **new cross-section starts at once** when you move the line or step the time while the last one is still computing; before, it waited behind it.
- **Saving an animation draws frames in parallel**: the data is still read in order, but the frames are drawn and encoded in the reader processes (most of `workers`, at most 8). A 3D scene animation, or one with a single worker, draws in one process as before.
- A **cross-section reads ahead**: once drawn, the next time's fields (in the direction you last stepped) load in the background, so stepping on is a cache hit. Not while playing, and only when two times' fields fit in half the 3D cache.
- The live **skew-T, hodograph and profile panels are drawn in the browser** (Bokeh): zoom, pan,
  hover and save (PNG) are instant, and a new sounding sends only its profiles. The five profile
  panels share one height axis. The old image zoom (drag a box, pan mode, − and ⟲ buttons, SVG
  save, click to expand) is gone, as are the sounding zoom limits saved in sessions (old sessions
  still open). The Figure workspace still uses matplotlib.
- **Faster 3D reads**: each field is split into blocks of levels shared by all the reader
  processes. The blocks are written straight into one shared array, with no temporary file to load
  back. Up to 16 reader processes now (was 8); each holds only a few levels at a time.
- **Faster column fields, derived maps and tracking on large output**: the levels they need
  (every level of w for column-max w; the 2–5 km levels of w and ζ for updraft helicity; the two
  levels around a height of each input of θe) are read together in the reader processes instead
  of one after another. The sounding-parameter maps (CAPE, STP, ...) read only the columns they
  compute. Small reads (under 16 MB) stay in the main process.
- **Less memory and more threads for derived 3D fields**: a derived field's volume (θe, buoyancy,
  ...) and a derivative's are computed a few levels at a time, on up to 8 threads, straight into
  the array that is kept. The working memory is a few levels' worth instead of several copies of
  the whole volume (θe: about ten). Cross-sections, distributions, azimuthal means, exports,
  isosurfaces and column max/min of a g/kg field (qv, qc, ...) take the part they need before
  converting units, instead of converting a copy of the whole volume each time.
- **Work over many output times reads several times at once**: tracking reads the next times'
  fields while it searches the current one (the track is the same; when it stops, the few times
  read past its end are dropped), a swath or storm-following composite reads its outputs'
  planes side by side, and azimuthal-mean composites and fields sampled along parcels do the
  same where a time's volumes are small. Traced trajectories read the next output's winds while
  a step is integrated, when three outputs' winds fit in half the 3D cache. At most 8 times at
  once, most of `workers`, and no more than about 1 GB of reads in flight (a quarter of the 3D
  cache if that is less), so on a very large grid it falls back to one time ahead. With one
  worker everything runs in turn as before.
- **Fields larger than the 3D cache are read in parts** instead of as whole volumes. When
  what a request needs does not fit in half the 3D cache, a cross-section (in the viewer and
  in figures, strips and differences too) reads only the columns along its line, up to its
  top; a live sounding reads its box of columns, as a pinned one does; an azimuthal mean, a
  distribution over a box and a data export read their box and levels; a field sampled along
  parcels reads the columns around the parcels on the levels they span; and a column max or
  min is reduced in the reader processes one level at a time. Derived fields and derivatives
  are computed from those parts of their inputs (with the neighbours a gradient needs), so the
  values are the same as from the volumes. Nothing changes for fields that fit: their volumes
  are still read once and kept, so the next section or sounding at that time is instant.
- **3D views and traced trajectories read in parts too** when their fields do not fit: a 3D
  view reads its box at the scene's stride for isosurfaces and the levels up to its top for
  streamlines, and trajectories read the winds in bands around the parcels, reading a wider
  band again for parcels that leave one. The scenes and traces are the same as from whole
  volumes. A whole-domain 3D view still reads its streamline winds at full resolution for a
  moment.
- **Soundings and sections load early**: picking the Sounding or Section tool, or having its
  panel open, starts reading its fields at the shown time (when they fit), so the first click
  joins a read already under way. Soundings now read ahead to the next time as sections do.
  Also fixed: a section's read-ahead had stopped working.
- **Time series over a layer or of column fields use less memory**: a layer mean keeps a
  running sum instead of every value of the region, and fewer readers run at once when each
  would hold a lot, keeping the series within about a quarter of the 3D cache.
- `cm1view render --gif` **draws frames in parallel** in the reader processes, as saving an
  animation from the editor does.
- The memory a job may use is read from the job's own cgroup (v1 or v2), not the whole node's; `--timing` and `cm1view bench` count reads on helper threads as reading,
  and give tracking, swaths and trajectories a reading column.
- The **map planes kept in memory are bounded by size** as well as by number (40): at most 1/16 of
  the 3D cache. On a 4000 x 4000 grid that is about 11 planes with the default 12 GB cache, where
  40 planes took 2.5 GB.
- **One set of reader processes for everything**, started when cm1view starts instead of at
  the first 3D read. Every open run reads with it, and time series, animation frames and the
  inputs of the pressure decomposition use it too instead of starting processes of their own, so
  `workers` is the most processes busy at once. Series and animations leave a quarter of the
  readers free, so the page keeps reading while they run. A reader keeps the last 3 files it
  read open (closed before a file is written to), and a run of 24 or more files is scanned by
  the readers the first time it is opened. If a reader dies (out of memory), new ones start at
  the next read; before, reads failed until restart.
- **`cm1view bench RUN`** times a fixed list of viewer actions on a run without a browser (map
  steps, column fields, soundings and a section read whole and in parts, a 3D view, tracking and
  a swath over `--window` outputs), split into reading and computing, and ends with the most
  memory the job held (processes and cached fields); `cm1view RUN --timing` logs
  every update of a real session, browser included (`cm1view bench --report FILE` summarizes
  it). [Running on a cluster](https://bobbysaba.com/docs/atmo3d/cluster/) says how to use them to size a job,
  and what a grid larger than the job's memory needs.
- The run picker has a **model** box (*Auto-detect* or a model) and lists the runs of that model;
  `cm1view --model` and `cm1view export --model` do the same on the command line.
- **WoFS and WRF ensemble output** opens: an experiment folder (date folders of cycle folders of
  `wrfout_d01_*` files; date folders across 00 UTC joined) is one run, and a **Member** box picks
  a member or the ensemble mean, keeping the view; the new `wofs_member` setting picks the one
  it opens on (default 1); switching member keeps the page (no reload). Levels keep
  following the terrain: maps at a model level, km AGL or km MSL, cross-sections on a km MSL axis
  with the ground drawn, soundings and column fields on each column's heights, 3D views on terrain.
  Trajectories are traced through the winds, and turned off when the output comes less often than
  the new `traj_max_interval` setting (300 s). Not supported: pressure decomposition, a
  probability-matched mean, DART files ([WoFS](https://bobbysaba.com/docs/atmo3d/guides/wofs/)).
- `cm1view --demo wofs` opens a small synthetic WoFS ensemble.
- WoFS runs know where their grid sits on the Earth: the map projection in the files (Lambert
  conformal, polar stereographic or Mercator), checked against their `XLAT`, `XLONG`. cm1view now
  ships coastline, country, state/province, lake and US county lines (public-domain US Census
  and Natural Earth data, about 5 MB; nothing is downloaded) and needs `pyproj`.
- WoFS maps have a **Boundaries** pill: coastlines, countries, states, lakes and US counties
  (each on or off, colour and width), dotted lat/lon lines with edge labels, and lat, lon in the
  map's hover; sessions keep them ([WoFS](https://bobbysaba.com/docs/atmo3d/guides/wofs/#on-the-map)).
- Figures of WoFS runs: a **Map boundaries** layer for plan views (the same lines, lat/lon
  lines labelled at the panel edges), on top of a new figure and copied from the map's
  Boundaries by *New figure from the map*; saved with the figure's data, so exported scripts
  draw them too.
- A map that takes a while shows **Loading…** in the status line, and for the ensemble mean how
  many members of each field are read so far (*Ensemble mean: reading th · 18/36 members ·
  4 s*); sections, soundings, 3D views and figure previews show the member count too. Moving to
  another time or field stops reading what the old map needed.
- WoFS winds are ground-relative only for now: no storm-relative frame, and no storm-relative
  helicity, STP, SCP or streamwise vorticity (no storm motion yet).
- Track files can hold **several storms**: a `storm` column names each row's storm. Saving a
  named storm replaces only its rows, and loading picks one storm (by default the first);
  `cm1view export --track-storm NAME` does the same. One-storm files are unchanged
  ([Several storms in one file](https://bobbysaba.com/docs/atmo3d/guides/track-a-storm/#several-storms-in-one-file)).
- The Track panel has a **Storm** box (shown for WoFS members, or when the file has storms):
  pick one of the file's storms to load it, or type a new name to save the track as that storm.
  The Storm chip and sessions keep the name, and switching member loads the same storm from that
  member's own track file (before, the other member's track was carried over).
- Figures follow a chosen storm: a run whose track file holds several has a **Storm** list
  in the editor's Runs. Templates and **Apply to other runs** carry the storm's name to the
  other run (e.g. the same storm in another member), a run on the viewer's track saves the
  viewer's storm, and `cm1view render --storm NAME` picks one for every run.
- New `track_motion_window` setting: storm motion is fitted over this many minutes of track.
  auto is 0 for CM1 (centred differences, as before) and 30 for WoFS, whose fixes jump from
  cycle to cycle ([Storm motion](https://bobbysaba.com/docs/atmo3d/guides/track-a-storm/#storm-motion)).
- The run picker looks in a typed folder once it ends in `/` (or on Enter), not on every key,
  and never searches shared folders (`/`, top-level folders, folders owned by root, the folders
  above your home); nor does the runs_root search or the list of runs next to a run.

### Figures

- Runs: a run's **✕** now also removes a run in use, with its panels and the layers of it alone
  (Undo brings them back). Long run paths wrap instead of running off the page.
- Values of a time series or profile: **Add row** puts in a point the run does not have.
- Hand-edited lines no longer say "(edited)" in the legend unless you turn on *Plot → Mark edited
  lines*. Figures saved with it on keep it on until you untick it.

## 0.5.0 (2026-11-04)

A new three-pane figure editor that replaces the old tabs, with panels of any kinds on one grid,
zoom insets, MP4 video and publication 3D scenes; also parcel trajectories, derived diagnostics,
live differences and run time alignment.

### Figures

- **A new figure editor**: three panes, a tree of what the figure holds, the preview, and an
  inspector of what is picked ([The editor](https://bobbysaba.com/docs/atmo3d/figures/#the-editor)). Where you pick says what an
  edit reaches: the figure, all panels of a kind, or one panel. It replaces the tabs and the panel
  tree, and panels of any kinds now share one grid in place of figure parts. Figures, templates and
  sessions saved earlier open in it, and figures with parts open as one grid. Exported scripts keep
  working.
- **Also new in it**: panels with an area of their own, zoom insets, a time slider on the preview,
  MP4 video, saving the figure for several runs, tables as CSV and LaTeX, a colour-vision preview,
  Find for any setting, and a mark on settings that have changed.
- **Copy a layer**: a layer's card has a copy button, for a second contour field or a fill with
  another range ([What a layer is](https://bobbysaba.com/docs/atmo3d/figures/layers/#what-a-layer-is)).
- **Undo keeps the cards**: undo and redo leave cards folded or open as they were, and cards the
  step did not change are left alone instead of being built again.
- **A gallery of saved figures**: the new-figure dialog shows saved figures as thumbnails, newest
  first, in place of a list, and a click opens one. It can also apply a template
  ([The New dialog](https://bobbysaba.com/docs/atmo3d/figures/)). Saving writes the thumbnail to
  `_src/<name>_thumb.png`.
- **Apply to this run** works straight away: it failed on a template listed when the page opened
  until you picked one from the list.
- **A figure survives a closed page**: the editor keeps the figure as you work, and the new-figure
  dialog offers *Reopen the last figure* ([Reopening](https://bobbysaba.com/docs/atmo3d/figures/export/)). Session files now hold
  the figure too.
- **One Export dialog**: *Export* above the preview holds where and how a figure is saved (save as,
  format, DPI, background, image size, script and data, download), and the preview has the room
  the bar took. The *File* tab's *Image* settings moved there.
- **Every saved figure can be reopened**: *Save* now also writes `_src/<name>_spec.json`, so a figure
  saved as an image alone appears under *Saved figures*.
- **Exact image size**: *Image size* adds *Exact width, trim the height*, so a 3.25 in figure saves
  at 3.25 in, not 3.27 in ([Image size](https://bobbysaba.com/docs/atmo3d/figures/export/#image-size)).
- **Saving waits for series**: a figure whose series are still being computed saves when they are
  done, instead of asking you to save again.
- **Style presets**: *Style → Apply a style* gives the figure the Default, AMS journal, Talk or Dark
  look in one go ([Style preset](https://bobbysaba.com/docs/atmo3d/figures/style/#style-preset)).
- **Label sizes follow the base font**: in new figures, a blank *Size* on the panel letters, time,
  height and run labels is 1.2 × the base size. Saved figures keep their sizes.
- **A figure of parts saves the same whichever part you are editing**: format, DPI, trimming,
  background and spacing now belong to the whole figure, and set in any part apply to all of
  them. Its fonts, matplotlib style and one colorbar's look come from the first part.
- **Labels fit narrow panels**: at one journal column the panel letter and time label ran into
  each other. In new figures they now shrink together to fit (*Style → Panel labels*); figures
  with room look as before, and saved figures keep their sizes.
- **Soundings keep their labels and hodograph clear**: a new sounding has its letter and time
  above the panel rather than over the barbs, and *Inset at → Auto* looks at all four corners and
  the parcel trace too, so a typical hodograph goes to the empty lower left. Saved figures keep
  their place (*Auto, top corners only*).
- **Moving things keeps what goes with them**: moving or removing a layer takes its *Tree* changes
  with it, and the contour key and *Maximum / minimum* stay on their layer. A new grid of plan views
  (another column, a run taken out of a grid of runs, ...) leaves each panel's *Tree* changes, title,
  row label, annotations, layer *In panels* and legend panels with that panel.
- **A run added again comes back as it was**: its label, time zero, colour and track, after it was
  removed or dropped for not being used.
- **The workspaces use the whole window**: every workspace stopped 100 px short of the bottom,
  which also cut off the preview's colorbar labels.
- **A table figure is as tall as its rows**, without blank height under a short table, and its
  type shrinks only when the panel it finally gets is too small.
- **One panel, no letter**: a new figure of one panel starts without a panel letter; letters
  come on with a second panel, until you set them yourself.
- **A 3D scene fills its figure**, and the *Tree* tab shows it, where it used to stop the preview.
- **Tables**: a new kind of figure, *Tables*, sets out sounding parameters and field statistics
  you pick across runs and times: rows and columns either way round, the values or their
  differences from the first run or first time. Several cards make one table
  ([Tables](https://bobbysaba.com/docs/atmo3d/figures/panels/#tables)).
- **No more gaps in a card's options**: when a choice shows another option (say *Vertical: At a
  height* showing *Height*), it now sits right beside the options around it, not one cell along.
- **Pick a run's track file from a list**: *Track file* in *Layers → Runs used* lists the
  files in your track folders, this run's first; *Type a path…* still takes any other.
- **Animations can be reopened**: *Save animation* also saves the figure's settings as
  `_src/<name>_spec.json`, so a GIF appears among the saved figures and its path opens it.
- **Colorbar labels on shared bars**: a label or ticks on any card now reach a colorbar shared
  by several panels, not only those on the first panel's card, and a figure-wide bar also
  finds them on any part. The Style tab's label and ticks are now named for what they do: bars
  with none of their own. Joint histograms get a *Colorbar label*.
- **Each sounding's own line looks**: *Own line looks* on a sounding card sets the colour,
  style and width of its temperature, dewpoint and parcel lines (say two soundings both red
  and green, one dashed).
- **Hold an entry's time in animations**: *Keep this time in animations* on sounding,
  distribution, profile, joint and azimuthal cards leaves it where it is while the rest step,
  such as t = 0 dashed under the moving time. Saved figures are unchanged.
- **Adding a layer keeps your grid**: a new series, sounding, distribution, profile, joint
  distribution or azimuthal mean goes in an empty panel of the rows and columns you set, or
  with the last card when they are full, instead of always in a new panel. A grid that grew
  for a card goes back to your rows and columns when the card moves back or is removed.
- **Y range for one time-series panel** ([Time series](https://bobbysaba.com/docs/atmo3d/figures/panels/#time-series)):
  the **Tree** tab sets a panel's own *y from* and *y to* for its left axis. Blank boxes use
  the figure's values from *Layers → Plot*. Saved figures are unchanged.
- **Tidier cards and sections**: cards now run where (run, time, panel), what, look, extras.
  Panels are picked and shown by letter on every card; *In panels*, annotations and the
  legend's *From panels* take letters or numbers. *Duplicate* is on sounding, distribution,
  joint and azimuthal cards too. A fill's *Difference*, *Ensemble* and *Time window* fold away
  and open when in use. In *Style → Panel labels* each label is one row with its checkbox first,
  and a switch that reveals settings now sits above or beside them (contour key, maximum and
  minimum, grid lines, line labels, hodograph heights and key). Saved figures are unchanged.
- **Panels that differ in field use full fill cards**: *Panels → Time and fields* has a folded
  fill card per row, column or panel, the same as a fill in *Layers*. Each panel's fill can now
  set its scale, colour steps, opacity, blanking, reverse, derivative, difference, ensemble and
  time window. In a grid of fields × heights a new fill now follows its column's height, unless
  *Own height* is ticked. Saved figures open and draw as before.
- **One legend block**: every kind of panel's legend (shown or not, where, columns, frame) is
  now set in *Style → Legend*, showing only what reaches the kind of panel in the figure.
  The separate copies in each kind's *Plot* section are gone. Saved figures are unchanged.
- **Clearer wording in the figure editor**: one name for one thing across the cards
  (*Colour*, *Colormap*, *Reverse*, *Start from white*, *Colorbar arrows*, *Colour steps*,
  *Line style*, *Legend text*). On cards, the layer read is now *Read from* / *Read to*, and
  the height axis's range *Axis from* / *Axis to*; *Plot* on series and profile cards is now
  *Then apply*. The sounding layout is *Sounding layout*. Long hints fold after their first
  sentence: click to read the rest. Saved figures are unchanged.
- **The Style tab shows what applies** ([Style](https://bobbysaba.com/docs/atmo3d/figures/style/)): settings
  that change nothing for a figure kind are hidden, such as *Colorbar* on joint and azimuthal
  panels, *Contour key* away from maps, and axis labels and grid on a 3D scene. Saved
  figures are unchanged.
- **One home for each setting**: a time series' or time–height figure's axes, legend and
  marks are now in *Layers → Plot* (they were in *Panels*); a section figure's *Top* and x
  axis sit above its cards in *Layers*; panel title position and bold are in *Style → Panel
  labels*; the *Export* tab is now *File*. Time zero is set per run in *Layers → Runs used*:
  the *Minutes counted from* box and the series cards' *Time zero* appear only in figures
  that use them, and still count there. Series cards no longer edit storm tracks: they say
  what each run's track gives and point to *Runs used*. Saved figures are unchanged.
- **Time zero per run** ([Runs](https://bobbysaba.com/docs/atmo3d/figures/panels/#runs)): plan views and
  cross-sections of several runs line up by time since each run's time zero, including
  their time labels, differences and ensembles. A time picked for a run stays its model
  time; figures saved before are unchanged. New time label text `{model}`: model minutes.
  Time series and time–height panels (parcel series too) count each run's times from it,
  on top of the figure's and the card's, so a card of several runs and its ensemble band
  line up. *Runs used* now shows on those figures. A profile card of several runs reads each
  run at the matching time, and says when a run has no output there. Cards with their own
  time (soundings, distributions, profiles, joint distributions, azimuthal means) move
  with a time zero and with a new run, as section cards do. Time labels (3D scenes too) and
  automatic legends count from the time zero.
- **Line runs up by output number** ([Runs](https://bobbysaba.com/docs/atmo3d/figures/panels/#runs)): a figure's runs
  can pair by their nth output instead of by time zero. The first run's times label the panels
  and time axes; past a shorter run's end its panels are blank.
- **Custom grid for figure parts**
  ([Figure parts](https://bobbysaba.com/docs/atmo3d/figures/panels/#layout-and-size)): besides side by side and stacked,
  parts can go anywhere on a grid of rows and columns, each spanning as many cells as it
  needs, e.g. a plan view on the left with a cross-section above a sounding on its right.
  A map in the editor shows where the parts are. Figures saved before keep their layout.

### Parcels

- **Parcel trajectories** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): runs with CM1 parcel output
  (`cm1out_pdata.nc`; new setting `parcel_glob`; several files, e.g. one per restart,
  are joined by time) get a **Parcels** tool. Click the map to choose the parcels near a
  point, or drag a box, limited by height, by a value range of a parcel variable and by
  a cap (every n-th or a random sample), at the shown time or the first parcel time.
  Each choice is a named set, drawn as trajectories coloured by height, by any parcel
  variable or in the set's colour, with tails over all parcel times, up to the shown
  time or the last minutes, and heads at the shown time. Parcel times are their own
  axis: heads are interpolated between them when the 3D output is coarser. Sets can be
  saved, loaded, renamed and removed (also from the items tray) and are kept in
  sessions. Parcels that wrap across a periodic boundary are not joined across the
  domain; parcels that leave an open domain stop there. The demo run `supercell` now
  has parcels, written every 60 s. Reading, selection and caching are in
  `cm1view/core/parcels.py`, usable without the viewer.
- **Parcels on cross-sections, in 3D and in a plot** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): the
  parcels within a distance of a cross-section's line are drawn on it, projected (the
  parts of their tails near it, or the whole tails of those near it now), at the
  section's time; the sets' tails and heads are drawn in the 3D view inside its region.
  The Parcels panel plots a parcel variable over the parcel times (each parcel, the mean
  or median, and a band) or two variables against each other at the shown time.
- **Parcels in figures** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): plan-view and
  cross-section figures have a *Parcels* layer (tails up to each panel's time and heads
  there, in the set's colour or coloured by a parcel variable, with its own colorbar
  when the panel has no fill). *From the map* and *From the cross-section* bring the
  viewer's sets along, drawn as the viewer draws them. A layer keeps the rule that chose
  its set and chooses the parcels again when drawn, so saved figures, templates,
  animations, `cm1view-render` and exported scripts all carry them.
- **Parcels in 3D scene figures** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): a 3D scene
  draws parcel sets as lines with balls at the scene's time, inside its region, in the
  set's colour or coloured by a parcel variable (with a colorbar). *Copy the 3D view*
  brings the sets the 3D view shows. Restyling the parcels or changing the sets does not
  recompute the isosurfaces.
- **Parcel series** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): time-series figures
  draw a parcel set's variable over the parcel times (**+ Parcels**): mean or median,
  a band over the parcels (min–max, percentiles or ± 1 sd) and, if you like, some
  parcels' own lines; *d/dt along the parcel* gives e.g. Dw/Dt. They share panels and
  y axes with computed series and your own data.
- **3D fields at the parcels** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)):
  parcels can be coloured and plotted by any 3D field of the run, native or derived,
  sampled at their positions (trilinear in space, linear in time between the 3D outputs
  around each parcel time), in the viewer and in figures (parcel layers, 3D scenes and
  parcel series). Sampled once per set and field, then cached; in specs and scripts
  `@<field>`, e.g. `@thpert`.
- **Export a parcel set** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): *Export set*
  writes a set's trajectories (any parcel variables and 3D fields at the parcels; all
  parcel times, up to the shown time or the last minutes) to netCDF (`(time, parcel)`
  arrays) or CSV (one row per parcel and time), in the background with Stop.
  `cm1view export RUN --parcels SET` does it for a saved set without the viewer.
- **Parcels relative to the storm** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/#relative-to-the-storm)):
  *Seen from* draws the tails in a frame moving with the tracked storm or at a set
  motion, the same as the grid at the shown time (heads stay where they are), on the
  map, the cross-section and in the 3D view; figures' parcel layers and 3D scenes have
  it too. Exports can add storm-relative `x_sr`, `y_sr` (`--relative MIN` on the
  command line).
- **Lagrangian w budget** ([Parcels](https://bobbysaba.com/docs/atmo3d/guides/parcels/)): with *w*, *b* and
  *vpg* in the parcel output, two parcel variables computed along the trajectories,
  *Dw/Dt* (`dwdt`, from the parcel's own w) and *Dw/Dt − b − vpg* (`wres`, mixing and
  the rest), wherever parcel variables go (colour, plots, figures, export). The
  Parcels plot has a *w budget* view of the picked set, rates or integrated since the
  set's time (Δw = ∫b + ∫vpg + ∫rest). Parcel series cards plot a variable's change or
  time integral since the set's time; **+ w budget** adds the four terms as a panel.
  The demo's parcels have *vpg* now.

### Figures

- **More figures animate**: soundings (skew-T and hodograph), distributions, profiles,
  joint distributions and azimuthal means can be saved as animated GIFs (*Export →
  Animation*, `cm1view render --gif`) on their own, not only as a part of a figure with
  a plan view or section. Their axes and shading, and a hodograph centred on *fit*, use
  one range for all frames unless you set limits. In every animation, the frames now
  stop while a profile's every run has output and a time window is still whole.
- **Publication 3D scenes**: a new figure kind, *3D scene (one picture)*, renders the 3D
  workspace's isosurfaces, floor, vectors and streamlines off-screen with PyVista at the
  export's DPI (smooth shading, lighting, translucent surfaces in the right order,
  transparent background possible), with matplotlib's title, legend, colorbars and axis
  ticks around it. Start one from the 3D box's photo icon in the items tray (the camera
  as you left the 3D view) or *Copy the 3D view*; camera, look and region are in
  *Layers*. Scenes animate (*Export → Animation*), the box optionally following the
  storm track and the camera orbiting. The saved script redraws it with PyVista
  ([3D scenes](https://bobbysaba.com/docs/atmo3d/figures/panels/#3d-scenes)). **New dependency: pyvista** (with
  vtk-base); run `conda env update -f environment.yml --prune` after pulling.
- **Derivatives of any field**: a **Derivative** select beside the Field (the map's
  fill; a figure's fill, contour and shading layers on plan views and cross-sections)
  plots ∂/∂z, ∂/∂x, ∂/∂y or |∇h| of it, per km (∂w/∂z in 10⁻³ s⁻¹), on the stretched
  grid ([Derivatives of any field](https://bobbysaba.com/docs/atmo3d/ref/fields/#derivatives-of-any-field)).
  Series (the Series tab, and a figure's series and profile cards) have it too: the
  derivative is taken before the reduction, e.g. the maximum ∂w/∂z at 2 km.
- **Profiles of several runs**: a profile card's *Run* can be **All runs** or
  **Several runs…** (a line per run), with an optional ensemble band (min–max,
  percentiles or ± 1 sd) and mean or median line, and the cards have **Duplicate** and
  **One per run**. *Plot* **d/dz** draws a profile's vertical derivative
  ([Vertical profiles](https://bobbysaba.com/docs/atmo3d/figures/panels/#vertical-profiles)).
- **Edit a profile's values and draw your own**: a profile card's *Values (edit
  points)* edits or blanks levels by hand and downloads CSV; **+ Your data** draws a
  profile pasted or loaded from a file (height in km, value)
  ([Profiles: edits and your own data](https://bobbysaba.com/docs/atmo3d/figures/layers/#profiles-edits-and-your-own-data)).
  Saved profile figures open as before.
- **Edit a time series' values**: a series card's *Values (edit points)* replaces or
  blanks points by hand, per run, and downloads the line as CSV. Edits are kept in the
  figure and the edited line's legend label ends in "(edited)" (*Panels → Time and value
  axes → Mark edited lines*) ([Editing a series' values](https://bobbysaba.com/docs/atmo3d/figures/layers/)).
- **Your own data in a time series**: *Layers → + Your data* draws a series pasted or
  loaded from a CSV file (time in minutes, value), kept in the figure
  ([Your own data](https://bobbysaba.com/docs/atmo3d/figures/layers/#your-own-data)).
- **Legend entries of your own**: *Annotate → Add: Legend entry* puts a line, marker,
  line and marker or filled box with your text in the panels' legends.
- **A blank label leaves a line out of the legend**: it showed as `_child1` before.
- **A quicker figure editor**: the browser gets far fewer widgets. Hidden settings are
  not sent until shown, nor a folded card's or section's settings until it is opened; the Layers and
  Panels tabs hold only what the figure kind uses; a tab is sent the first time it is
  opened (the panel tree is built then). A new figure keeps the layer and section cards
  it can and fills them in, so making one sends about 20–30 new widgets instead of
  about 300 (a plan view after the quick start: about 75 widgets until other tabs and
  sections are opened, 980 before).
- **Time zero per series**: each time series and time–height card has a **Time zero
  (min)**, so runs line up on a common stage (e.g. initiation at 0 min in one run and
  30 min in another) ([Time series](https://bobbysaba.com/docs/atmo3d/figures/panels/#time-series)).
- **A time series' look is on its card**: the card's **Line** style (new) and colour
  apply to its line, also in a figure of several runs (before, a panel's only series
  took its run's colour, and a run's line style came from *Runs used*). *Runs used*
  no longer has a line style. A card of several runs draws a line per run in the runs'
  colours when alone in its panel, else in its colour with a line style per run. Saved
  figures open looking as before (a one-run series takes the colour and line style it
  was drawn in).
- **No *Runs used* in time series and time–height figures**: the series cards hold all
  of it. A card around the tracked storm shows its runs' storm tracks; runs are added
  from a card's **Run** list. The legend shows a card's **Label** as it is (no run
  labels; a card of several runs adds each run's folder name, an ensemble band no
  longer adds "(mean, min–max, n runs)"), and a time–height panel's run name is the
  run's folder name. Older figures' legends change accordingly.
- Settings that don't apply are hidden again: a time-series card no longer shows the
  time–height colormap and colorbar settings (and the reverse). The same fix applies to
  *Style → Colorbar* with *Colorbars: none* and to the combine dialog's size row.
- Time–height series cards no longer offer *Vertical: At a height*, which can't make a
  time–height panel: a card there is always a layer. *Style → Colorbar* is hidden for
  time series, soundings, distributions and profiles.
- **A series you change stops computing**: changing a series (e.g. its region from
  around the storm to the whole domain) or leaving the figure stops the old series'
  computation at its next output time, so the new one starts at once (its times so far
  are kept for when it is wanted again). Joint distributions and azimuthal means over a
  time window stop the same way for a newer preview.
- **Series cards like sounding and section cards**: each card in *Layers → Series*
  starts with its **Run** and **Panel**, with **Duplicate** (a copy in a new panel) and
  **One per run**. A time-series card can also draw *All runs* or *Several runs…* (for
  an ensemble band); *One per run* splits it into a card per run in the run's colour.
  **Time–height figures** have one card per panel, like cross-sections: *One per run*
  copies a card down its column, and *Grid and size → Runs are* is gone. Older
  time–height figures open as the same panels, a card each; switching between time
  series and time–height splits or merges the cards
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#timeheight-series)).
- **Hatching and stippling**: a shading layer's *Pattern* hatches, cross-hatches or
  stipples its area ([Layers](https://bobbysaba.com/docs/atmo3d/figures/layers/)).
- **Wind barbs** on plan views, in knots or m/s, as a vector layer's *Draw as*.
- **Strip-averaged cross-sections**: *Average across* (km) averages the sections within
  a strip along the line; a *Section line* layer shows the strip.
- Reopening a saved figure says when a run's `namelist.input` changed since it was saved.
- **+ script & data** saves the script in a `scripts/` folder next to `_src/` (no longer
  beside the image); a script's path still opens the figure.
- **Vertical profile panels**: a field's maximum, minimum, mean or percentile over the
  domain, a box or around the storm, against height, one line per run and time (or the
  mean over a time window); computed like a layer series and cached with them
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#vertical-profiles)).
- **Joint distribution panels**: one field against another at the same points (at a
  height, over a layer or the whole depth, in the domain, a box or around the storm, at
  one time or over a time window), as a 2D histogram, a scatter or density contours
  enclosing chosen percentages, with a fit line and n, r, r², fit and means in a box
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#joint-distributions)).
- **Azimuthal mean panels**: a field's mean, maximum or minimum in radius bins against
  height around the tracked storm or a fixed point, within a sector of azimuths
  (clockwise from the storm's motion or from north), at one time or as a
  storm-following composite over a time window; the first in a panel shaded, the others
  as contour lines ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#azimuthal-means)). A **Sector**
  layer outlines the sector on plan views.
- **Ensemble bands** on time-series panels: a series over several runs as its mean or
  median and a shaded min–max, 10–90 %, 25–75 % or ±1 sd range, the runs faint or hidden
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#time-series)).
- **Ensemble fills**: a fill layer as the mean, median, spread, min, max, range or
  probability of exceeding a threshold over several runs
  ([Layers](https://bobbysaba.com/docs/atmo3d/figures/layers/#ensembles)).
- **Several cross-sections in a figure**: *Panels → Sections* lists named sections,
  each x–z, y–z, angled (clockwise from north) or A–B, through the storm or fixed
  (fixed x–z / y–z default to the domain's centre and full length), and a section panel
  picks its own in the panel tree. Older figures' one section opens as the list's first
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/)).
- **Rows × columns**: *Rows are* and *Columns are* each step through runs, sections,
  times, fields or heights (e.g. 3 runs × an x–z and a y–z section), replacing *Panels
  differ in* and *Fill a grid*; older figures open as the same panels
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#rows-and-columns)).
- **Sections labelled and drawn as they run**: an x–z or y–z section panel's x axis is
  x or y (from the storm's, or the model's), an angled or A–B one's the distance along
  it, each labelled so unless an x label is typed; a grid of rows and columns is
  labelled with column titles on the top row and a label left of each row (*Titles →
  Row … label*); a *Section line* layer draws every section, A–A′, B–B′ …; figure parts
  share their sections.
- **Sections along and across the storm motion**: they turn with the tracked motion
  at each time (or its mean over a few minutes), centred on the storm or ahead of / right
  of it ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/)).
- **Section cards, one per panel**: cross-section figures now work like soundings.
  *Layers → Sections* has a card per panel with its run, time, section and panel number
  (*Duplicate*, *One per run*: runs × sections in a few clicks); the Panels tab keeps only
  what the figure shares, and drops the sections list and *Rows are* / *Columns are* for
  sections. A card's label is its panel's title. Older section figures open as the same
  panels, a card each; a *Section line* layer draws each section once
  ([Panels](https://bobbysaba.com/docs/atmo3d/figures/panels/#vertical-cross-sections)).

- **`cm1view render`**: draws a saved figure or a template from the command line, with
  no viewer: as saved, or for each of several runs (`--run`, as a template of it), at
  another time (`--time`), as an image, a bundle (`--bundle`) or an animated GIF
  (`--gif`), with `{run}` / `{name}` in `--out`. For batch jobs after the runs finish;
  Slurm and PBS examples in [Running on a cluster](https://bobbysaba.com/docs/atmo3d/cluster/)
  ([Drawing figures without the viewer](https://bobbysaba.com/docs/atmo3d/figures/export/)).

### The viewer

- **Live differences**: the map's fill and the cross-section's fill can be a difference
  (*Style → Difference: minus another time or run*): minus the output before, a fixed
  time, or another run at the same time (interpolated if its grid differs), drawn in
  `RdBu_r` symmetric about zero. A figure made from the map or section keeps it
  ([The map](https://bobbysaba.com/docs/atmo3d/guides/map/)).
- **Sessions**: the bookmark button in the top bar saves what the viewer shows (time,
  map view, fill with its level, style and difference, more fills, contours, vectors,
  storm motion, storm track, soundings, cross-section, 3D setup, series, distributions,
  tool and workspace) to a JSON file, and loads it back (series from their cache,
  distributions computed again);
  `?session=/path/to/file.json` opens a session (and its run) from the address.
  Saved under `<exports_dir>/<parent>_<run>/sessions` by default
  ([Sessions](https://bobbysaba.com/docs/atmo3d/interface/)).
- **netCDF export**: the new *Export data* button in the top bar writes fields (native,
  derived, derivatives, column fields and sounding parameters) of the whole domain, the
  map's view or a box, at chosen times, on the model levels or at heights (the map's
  values there), to a CF-style netCDF file, one time after another, with progress and
  Stop (the file keeps the times done). `cm1view export RUN --fields ...` does the same
  from the command line or a batch job ([Exporting data](https://bobbysaba.com/docs/atmo3d/interface/)).
- **Vorticity tendencies**: a new field group with ζ stretching (ζ ∂w/∂z), tilting
  (ξ ∂w/∂x + η ∂w/∂y), their sum, and the Okubo–Weiss parameter, in 10⁻⁴ s⁻², on the
  map, sections, 3D, series and figures
  ([Vorticity tendencies](https://bobbysaba.com/docs/atmo3d/ref/fields/#vorticity-tendencies)).
- **Column fields**: a new 2D field group made from a layer of each column: updraft
  helicity 2–5 km and 0–1 km (∫ w ζ dz), maximum ζ 0–1 km and column maximum w, on the
  map, series, distributions and figures
  ([Column fields](https://bobbysaba.com/docs/atmo3d/ref/fields/#column-fields)).
- **Sounding parameters**: bulk shear 0–1 and 0–6 km and storm-relative helicity 0–1
  and 0–3 km of every column (helicity relative to the tracked storm motion, else the
  domain motion), as 2D fields on the map, series, distributions and figures; and the
  CAPE, CIN and LCL height of surface-based, mixed-layer and most-unstable parcels, and
  fixed-layer STP and SCP, as the soundings compute them. Parcels are lifted in parallel
  on every n-th column (the new `column_stride` setting; auto keeps to about 250 000
  columns) ([Sounding parameters](https://bobbysaba.com/docs/atmo3d/ref/fields/#sounding-parameters)).
- Series of horizontal divergence and baroclinic generation over a box or a disc now
  match the map at the region's edge (they were taken with one-sided differences there).
- **Linked clicks**: clicking the track's time series shows that time; clicking the
  time–height plot also moves the map to the clicked height.
- **CF-style output**: runs whose files use the CF-style names of newer CM1 versions
  (dimensions `xh`/`xf`, `yh`/`yf`, `zh`/`zf`, heights in `zh`) now open; before, they
  failed for want of `z`. `python -m cm1view.demo --cf` writes the demo that way.

### Under the hood

- A figure's data (opening its runs, reading their tracks, the panel arrays and the
  series, soundings, distributions, profiles and 3D scenes behind them, and their
  caches) is now `FigureData` in `cm1view/figures/render.py`, which needs no viewer or
  Panel: `figdraw.draw(spec, FigureData().panel_data(spec))` draws a saved spec from a
  script. The figure editor uses it. `cm1view/figures/batch.py` (`cm1view render`)
  builds on it; filling a saved figure's missing settings is `spec.with_defaults`.
- What differs between the kinds of panel is one table, `cm1view/figures/kinds.py`. The
  cards build their region, heights, look, colours, ensemble and buttons from shared parts
  in `cards/base.py`, and the widgets that redraw the preview register as they are made.
  The editor looks and works as before.

## 0.4.0 (2026-10-26)

Per-layer runs, more map and section layers, 3D streamlines and a much larger figure
workspace (differences, swaths, legends, statistics, a quick start).

### The map

- **More fills** (up to three) over the first fill, each with its own field, level,
  colormap, range, opacity and colorbar, and *Clear outside range* so the fill
  underneath shows ([The map](https://bobbysaba.com/docs/atmo3d/guides/map/#more-fills)).
- **Contours** are now a list of up to six rows, each with its own field, level, levels,
  colour and line width, in place of the two fixed contour sets.
- **Vectors** are a list of up to three rows: the wind (ground-, grid- or storm-relative),
  **horizontal vorticity** and **baroclinic generation**, each drawn as arrows or as
  **streamlines**, with a reference arrow in the vector's units.
- A **diverging colormap stays white at zero** when the range crosses zero unevenly, on
  the map, sections, time–height plots and figures.
- The fill's **Style** now sits in the fill's own pill in the toolbar.
- Numeric boxes keep what you type and tidy values to 7 significant digits.

### Cross-sections

- The section has the **same layers as the map**: a fill with its Style, more fills,
  contours and vectors. Vectors are the in-plane components (along the section and
  vertical) ([Cross-sections](https://bobbysaba.com/docs/atmo3d/guides/cross-sections/)).

### 3D

- **Seed box on map**: start the streamlines inside a box you drag on the map.
- While a streamline is selected or pinned, the others turn grey and faint, and the
  pointer on the card's plot shows its position on each line in the scene. Streamlines
  are traced again only when something they depend on changes, so selecting, pinning and
  restyling are quick.
- The tracer takes smaller steps in strong updrafts, stops at stagnation points and ends
  exactly at the maximum length or the region's edge.
- **Vectors** at a height in the scene, a list of up to three with the same vectors as
  the map (this replaces *Surface winds*), and **Re-render when time changes** can be
  turned off ([3D](https://bobbysaba.com/docs/atmo3d/guides/3d/)).

### Storm tracking

- New things to track: the **pressure low** (minimum p′) and **any field** (maximum or
  minimum) at a height.
- **Fix at: Centroid** puts each fix at the field-weighted centre of the area around the
  peak, for a smoother track.
- A **From / To** window replaces the direction setting: track backward by choosing an
  earlier *From* ([Storm tracking](https://bobbysaba.com/docs/atmo3d/guides/track-a-storm/)).

### Figures

- **Quick start** dialog the first time the Figure workspace opens, and a new-figure
  button ([Figures](https://bobbysaba.com/docs/atmo3d/figures/)).
- **Open a saved figure from a list**: the quick start and *Export → Open a saved
  figure* list the figures saved in the *Figures* folder (⚙ Settings), this run's first
  ([Export](https://bobbysaba.com/docs/atmo3d/figures/export/)). A reopened figure's
  *Save as* is where it was saved.
- **Difference fills**: a fill layer minus another run or time, with a choice for runs
  on different grids.
- **Time windows**: swaths (maximum, minimum, mean or sum over a window of outputs) and
  storm-following composites.
- **Templates**: save a figure's layout and look without its runs, and apply it to
  another run. **Copy a layer's look** onto others. (Style presets are now for scripts
  only.)
- **Runs are picked per layer**, sounding, distribution and series; the Panels-tab run
  list is gone. *Layers → Runs used* holds each run's label, colour, line style and
  track, and **Fill a grid** makes panels of runs × times. A run keeps its colour in every
  panel.
- **Distributions**: bar labels (counts, percentages or values) and statistics in the
  legend or in a box. **Time series**: mark each line's maximum or minimum. **Maximum and
  minimum** of a layer in a corner of plan views, sections and time–height panels.
- **Soundings**: the hodograph inset can sit in any corner or at a chosen place, the
  hodograph view can be centred on the data, each storm-motion marker is a separate
  option, the table lists more parameters, and the layer options are split into
  Sounding panels, Skew-T and Hodograph.
- Colorbar **label and ticks can be set on the layer** that the colours belong to, and the
  thickness setting works beyond matplotlib's usual limit. The contour key and the
  matplotlib style moved to the Style tab. Settings that switch things on and off are one
  *Show* list at the foot of their section. Sections open collapsed.
- **Animations**: choose the end time and the step between outputs, with a live frame
  count; editing the figure no longer hangs while a GIF is saving.
- **Exported scripts** are short (about 55 lines plus the spec) and import their drawing
  code from `_src/<name>_draw.py`; a `my_changes()` hook takes your own matplotlib.
- Figures are drawn and saved one at a time (matplotlib's style settings are
  process-wide).
- A fix for a figure preview that drew a second, stale image under the first.
- **Legends**: a hodograph's key now joins a legend on the figure (*Style → Legend*),
  so panels with the same entries share one legend; the key has its own place, columns
  and frame (*Hodograph*); and the **Tree** tab sets one panel's legend alone (shown or
  not, where, columns, frame) for time-series, distribution and sounding panels.
  A legend on the figure now turns off every panel's own legend, also those of panels
  it does not list; *Panels' own legends* (off) does the same for a legend on a panel,
  and a panel whose Tree *Legend* is *Yes* keeps its own either way. *Anchor x, y*
  (Style and Tree) places a legend at any point, inside or outside the panel or figure.
- **Axis labels for one panel**: the **Tree** tab's *x label* and *y label* set a
  panel's own labels (blank: Style's; a space: none).
- **Tick labels on: outer panels** decides x and y apart: a range the panels share
  loses its inner tick labels even when the other differs, and inner panels drop a
  repeated axis label always (before, panels of different ranges kept everything).
- **Hodograph heights**: *Heights marked (km)* sets the heights marked along the trace
  (e.g. `0.5, 1, 3, 6`); labels read `0.5` rather than being whole kilometres only. The
  Sounding tab's *Plot style* has the same, as *Hodograph heights (km)*: its marks are
  now labelled and drawn in the height-coloured hodograph too.
- **New figure**: *Rows* and *Columns* are offered for every kind of panel but
  time–height (its grid is series × runs). Soundings and distributions go one per panel
  (more than panels: they wrap and share panels; panels left over start as a copy of
  the last). Adding or renumbering a series, sounding or distribution now only grows
  the grid, never shrinking the rows and columns you set.

### Under the hood

- The package is split into `core`, `viewer`, `figures` and `pdecomp`; the large modules
  are split into mixins and subpackages. The layout is in [Developing](DEVELOPING.md).
  Figures saved by earlier versions open as before, and exported scripts do not import
  cm1view.
- Image tests compare typical figures with baselines in `tests/baseline/`
  ([Developing](DEVELOPING.md#tests)).
- A new documentation site: one page per area of the viewer, a troubleshooting page, a
  page of shortcuts and a glossary.

## 0.3.0

The first tagged release: the map, soundings, storm tracking, cross-sections, 3D
isosurfaces, series, and the figure workspace with stand-alone scripts, for CM1
`output_format = 2`.
