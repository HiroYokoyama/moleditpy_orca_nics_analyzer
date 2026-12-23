# Changelog

Compiled from the GitHub release notes, pull requests and git history. Dates
are those of the GitHub releases.

Bugs that produced wrong results without any visible error are marked
**Wrong results**, with the versions they affected and what to redo. Several
of them looked plausible on screen, so files and figures made with an affected
version are worth checking.

## 0.8.5 — 2026-12-24

- **Wrong results, 0.8.4 and earlier: the ring of a metal pi-complex was not found.** In ferrocene, half-sandwich complexes and lithium cyclopentadienyl only triangles of the metal and two ligand atoms were listed, so ring size, height and offset were wrong, and "Nearest ring normal" projected NICS_zz on the normal of such a triangle. The rings of the ligands are now searched without the metals. In fused ring systems all equally small rings are found, whatever the order of the atoms, and S2N2 is one ring of four. Open such outputs again if you used the ring normal or the height; the ORCA calculation does not need to be repeated.
- **Wrong results, 0.8.4 and earlier: a scan through two stacked rings had a folded x axis.** Each point was plotted at the height above its own nearest ring, so the points of both rings were mixed in the 1D plot, in the scan CSV and in the extremum. The height above one ring, the one closest to the scan, is now used for the whole scan. Affected are scans through cyclophanes, stacked dimers and sandwich complexes.
- The summary warns when the grid normal is tilted by more than 14 degrees against the ring normal, because NICS_zz then contains an in-plane part.
- When loading is cancelled at the question about unsaved changes, the spheres and surfaces of the new file are no longer drawn over the old molecule.

## 0.8.4 — 2026-12-23

- **Wrong results, 0.8.3 and earlier: with the default axis "Grid normal", NICS_zz could be projected on a direction inside the ring plane.** The axis of the probe layout was used without comparing it with the ring normal. Affected are outputs whose probes form a line or a plane that does not follow the ring: one probe per ring on a molecule with two rings or a linear acene (naphthalene, indole, biphenyl), NICS(0) and NICS(1) probes on both rings, a scan parallel to the ring plane, and a 2D map standing on the ring or tilted against it by more than about 26 degrees. The table, the "Character" column, the CSV files, the plots and the cubes showed the in-plane component as NICS_zz. Such probes now use the normal of the ring nearest to each probe, and the summary says so. NICS(iso), scans along the ring normal, maps parallel to the ring and 3D grids are unchanged. To check old results, open the output again; the ORCA calculation does not need to be repeated.

## 0.8.3 — 2026-12-13

- **Wrong results, 0.8.2 and earlier: ORCA 5/6/7 multi-job (`$new_job`) banners with repeated delimiters (`*** JOB NUMBER n ***`, `$$$$$$$ JOB NUMBER n $$$$$$$`) were not recognised as job boundaries**, allowing geometry or shielding data from an earlier job to bleed into the last job.
- **Cube grid step accuracy**: `NicsField.grid()` now computes the mean step `(coords[-1] - coords[0]) / (n - 1)` across the full grid span instead of using only the first interval `coords[1] - coords[0]`, preventing small rounding offsets in the first spacing from drifting across the cube.

## 0.8.1 — 2026-12-05

- Probes tab: the table and the spheres in the 3D view now share one colour scale, so a probe's colour means the same value in both.

## 0.8.0 — 2026-12-05

- The probes are shown as coloured spheres in the 3D view.

## 0.7.3 — 2026-11-14

- Declare PySide6-Essentials instead of PySide6 as the dependency.

## 0.7.2 — 2026-11-05

- A file dropped on the window is taken as a copy and opened after the drop returns, instead of being opened in place while the drop is still in progress.
- Zenodo archiving: native drafts are preserved as they are, and a failed or interrupted archive can be resumed, including a draft that has no version assigned yet.

## 0.7.1 — 2026-10-23

- **Wrong results, 0.7.0 and earlier: in a multi-job (compound) output, the geometry could be read from a different job than the shielding data.** The parse did not start at the last job, and the A.U. coordinate block was searched across the whole file instead of after the last Ångström block, so a compound output could pair one job's structure with another job's shieldings. A multi-job output is now read from its last job throughout. Re-check compound outputs read with an earlier version.
- Output files saved as UTF-16 or in another non-UTF-8 encoding are now decoded properly (UTF-16 only for a byte-order-marked file, with cp1252 and latin-1 fallbacks). Before, they were read as UTF-8 with replacement characters. Outputs over 256 MiB are refused.

## 0.7.0 — 2026-10-19

- Migrated to PySide6 for MoleditPy 5; the plugin declares support for MoleditPy 5.0.0 through 5.x.
- First-party code is licensed under LGPL-3.0-or-later.

## 0.6.0 — 2026-10-12

- **Wrong results, 0.5.3 and earlier: an incomplete or nonfinite NICS field was rendered as zeros**, so a map could show 0 ppm where the data was actually missing or invalid. Such fields are now rejected instead of rendered.
- Cube integrity: cube caches and geometry are validated before a cached field is reused, the NICS calculation is scoped to the data it belongs to, and reloading an invalid file leaves the current viewer untouched instead of replacing it.

## 0.5.3 — 2026-09-24

- Layout, reload and cube fixes, and the tab wiring refactored.
- Zenodo archiving no longer invents an "updated" date, and resumes leftover drafts.

## 0.5.2 — 2026-08-23

- The colour bar is positioned on the right side, close to the 2D graph, with unified centering.

## 0.5.1 — 2026-08-23

- The colour bar's padding is reduced so it sits closer to the graph.

## 0.5.0 — 2026-08-23

- 2D map axes fit to the data and centre on resize; all colormaps are available.
- The warning about ghost centres now refers to H: centres without Bq.

## 0.4.3 — 2026-08-05

- One colour scale for the whole field: the 2D map's auto range is computed from the whole volume rather than the visible slice, so the same colour means the same value on every slice. A range the user typed in is remembered; a computed one is never stored as if it had been chosen.
- The 3D plane is given the colour range the 2D map actually used. Before, unticking Auto left the plane on a stale 10 ppm default while the map switched to its own range, a fivefold mismatch on identical data.

## 0.4.2 — 2026-08-05

- **Wrong results, 0.4.0 and 0.4.1: choosing a different cut axis in the Slice → 2D box also swung the axis NICS_zz is projected onto**, so the same field reported different NICS_zz values depending on how it was being viewed. The projection now always follows the layout's own axis (the ICSS convention); the cut axis only steers the view.
- Molecule-specific choices are no longer stored in the global preferences: the axis vector and mode, the ICSS isovalue and the 2D map's ppm range all start fresh for each structure, instead of being silently applied to the next molecule (a stored 5.0 ppm isovalue, for example, left a molecule peaking at 6400 ppm drawing nothing useful).

## 0.4.1 — 2026-08-05

- The menu entry moved to its own Extensions menu.

## 0.4.0 — 2026-08-05

- **Wrong results, 0.3.0 to 0.3.23: changing the cut axis in the 3D ICSS tab left every probe's NICS_zz projected onto the old axis.** The Probes tab, the 2D map, the isosurfaces, the exported CSV and the cubes kept the old values while the summary already reported the new axis beside them — on the benzene fixture, one probe kept −0.216 ppm where the new axis gives −0.414 ppm. The projection is now re-run when the cut axis changes. Re-export CSVs and cubes made after a cut-axis change with those versions.
- A 1D slice sent from the 2D map now marks the extremum of the component the slice actually holds. Before, with NICS_zz ticked, the marker searched the empty zz column of an isotropic slice, so the star never appeared and the info line dropped the peak.
- The 2D→1D index controls are re-clamped to the plane actually drawn, so the slider can no longer point outside the visible plane and the map crosshair no longer vanishes for an out-of-range index.
- Redraws driven by controls no longer pop up modal dialogs: Qt signal arguments were landing in the draw and refresh flags, so picking a colormap on a plane-layout dataset could raise the "isosurfaces need a volume" box. The Refresh button still reports, and other failures leave their reason in the status line.

## 0.3.23 — 2026-08-01

- The NICS_zz vector can be viewed with a two-line header layout; its state is reported in the summary, and the 3D tab's vector checkbox was removed.

## 0.3.22 — 2026-08-01

- A manual NICS axis can be set, with a vector overlay.

## 0.3.21 — 2026-08-01

- 2D map planes are displayed automatically.

## 0.3.20 — 2026-08-01

- Analyzer preferences persist between sessions.
- A leftover 3D preview rectangle is cleared.

## 0.3.19 — 2026-08-01

- The 2D map overlay controls are restored.

## 0.3.18 — 2026-08-01

- Tab-specific visualizations are isolated, so one tab's display state no longer leaks into another tab.

## 0.3.17 — 2026-08-01

- The visible graph tabs are kept in sync with each other.

## 0.3.16 — 2026-08-01

- The map is centred, and the range's Auto control is separate from the range itself.

## 0.3.15 — 2026-08-01

- The 3D controls refresh properly, and a guard stops a 3D redraw during initialization from failing.

## 0.3.14 — 2026-08-01

- Rendered fields persist as cubes and can be reused, with the reuse hardened: cube headers are validated before parsing, cached cubes are invalidated when the source output or the axis changes and are reported when stale, isosurfaces are restricted to volume grids, and invalid analysis selectors are rejected.
- NICS shielding data is validated while loading.
- Cubes the plugin generates identify MoleditPy in their header stamp.

## 0.3.13 — 2026-08-01

- The 3D slice controls are grouped into a "Slice → 2D" box with a cut-axis preview checkbox.

## 0.3.12 — 2026-08-01

- Tabs refresh on switch, the 3D view draws on launch, the slice slider refreshes, and the 2D plot is no longer shifted.

## 0.3.11 — 2026-08-01

- Spinbox handling and the launch refresh are fixed.

## 0.3.10 — 2026-08-01

- The 3D view refreshes unconditionally when settings change; the 3D slice settings moved, and 2D map centring is fixed.

## 0.3.9 — 2026-08-01

- Map tab layout fixed; the 3D cut axis is shown as a plane instead of an arrow.

## 0.3.8 — 2026-08-01

- Cut axis selection with a preview, for 3D slicing in the 2D Map tab.

## 0.3.7 — 2026-08-01

- **Wrong results, 0.1.0 to 0.3.6: for a 1D line scan, the axis NICS_zz is evaluated against was the grid's stack direction instead of the line's own direction**, so the zz component reported for a line scan was the projection onto the wrong axis. The line's own axis is now used. Re-check 1D line scans made with those versions.

## 0.3.6 — 2026-08-01

- The 1D slice crosshair was drawn in the wrong orientation; fixed.

## 0.3.5 — 2026-08-01

- XYZ loading: ghost atoms are mapped to the dummy element X, so ghost centres in an XYZ file are no longer treated as real atoms.

## 0.3.4 — 2026-08-01

- A reset_camera action, and the ICSS colours and ranges sync with the 2D Map tab in the fully standalone UI as well.

## 0.3.3 — 2026-08-01

- The 3D ICSS colours and ranges are synced with the 2D Map tab.

## 0.3.2 — 2026-08-01

- Chemistry perception is skipped only while probe atoms are shown, instead of on every load.

## 0.3.1 — 2026-08-01

- Loading a structure no longer closes the dialog: a document reset on load was tearing it down.

## 0.3.0 — 2026-08-01

- The molecule can be viewed in 3D alongside the field, probes can be hidden, files can be dropped onto the window, and the analyzer opens without a file.
- A 3D field can be sliced down through 2D to a 1D scan.

## 0.2.0 — 2026-08-01

- Relicensed to GPL-3.0-or-later, and Zenodo archiving of releases wired up.

## 0.1.0 — 2026-08-01

- First release. Parses ORCA outputs containing ghost-atom (Bq) probes, computes NICS (isotropic and zz components) and ICSS fields, reads and writes cube files, and shows 1D scans in a GUI.
