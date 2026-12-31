# Examples

This folder holds the local demo assets used by `optgdsmet run`.

Included lab assets:
- `examples/img_001.tif`: SEM image of a fabricated structure with three cross-in-box fiducials. The instrument banner and embedded microscope metadata were cropped out.
- `examples/img_002.bmp`: optical image of the same structure, with no instrument footer.
- `examples/design.gds`: corresponding design layout.
- `examples/config.yaml`: detection and raster settings for the demo.
- `examples/fiducials_gds.csv`: nominal fiducial centers in GDS microns.

Typical workflow:
1. `detect-fiducials` on `img_001.tif`
2. `register` using output CSV + `fiducials_gds.csv`
3. `qc-report` to render a quality-control summary
4. `extract-printed-gds` to export printed polygons
5. `measure-cd` for design-guided width/gap metrology on warped images

End-to-end:

```bash
uv run python -m optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/run1 \
  --enable-cd
```

A successful run writes `loop_handoff.json` for the next stage of a design → fab → image → compare loop.

Expected fiducials CSV columns:
- `id`
- `image_x_px`
- `image_y_px`
- `layout_x_um`
- `layout_y_um`
