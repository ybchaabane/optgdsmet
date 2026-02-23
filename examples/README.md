# Examples

This folder holds local example data used by `optgdsmet run`.

Required files for a full example run:
- `examples/image/sample_microscope.png` (or `.tif`): microscope image.
- `examples/gds/sample_layout.gds`: source GDS layout.
- `examples/fiducials/sample_fiducials.csv`: fiducial mapping CSV.

Included synthetic assets:
- `examples/img_001.tif`: synthetic microscope-like image with cross-in-box fiducials.
- `examples/design.gds`: synthetic design layout for rasterization examples.
- `examples/fiducials_gds.csv`: nominal fiducial centers in GDS microns for registration demo.

Typical workflow:
1. `detect-fiducials` on `img_001.tif`
2. `register` using output CSV + `fiducials_gds.csv`
3. `qc-report` to render a 4-panel HTML quality-control summary.
4. `extract-printed-gds` to prototype printed-mask polygon export.
5. `measure-cd` for design-guided width/gap metrology on warped images.

Expected fiducials CSV columns:
- `id`
- `image_x_px`
- `image_y_px`
- `layout_x_um`
- `layout_y_um`

You can start from `examples/fiducials/fiducials_template.csv`.
