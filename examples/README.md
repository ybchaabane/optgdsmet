# Examples

Lab demo assets for `optgdsmet run`. The images are a fabricated integrated-optics structure; the instrument banner and microscope metadata were cropped from the SEM file.

- `img_001.tif`: cropped SEM image of a fabricated structure with three cross-in-box fiducials. The instrument banner and embedded microscope metadata were removed.
- `img_002.bmp`: optical image of the same structure, with no instrument footer.
- `design.gds`: corresponding design layout.
- `config.yaml`: detection and raster settings for the demo.
- `fiducials_gds.csv`: nominal fiducial centers in GDS microns, in the same frame as `design.gds`.

SEM demo:

```bash
uv run optgdsmet run \
  --image examples/img_001.tif \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/sem_demo \
  --enable-cd
```

Optical demo:

```bash
uv run optgdsmet run \
  --image examples/img_002.bmp \
  --gds examples/design.gds \
  --config examples/config.yaml \
  --out out/optical_demo \
  --enable-cd
```

A successful run writes `loop_handoff.json` for the next loop stage.

Fiducial CSV columns, when you supply marks yourself:

- `id`
- `image_x_px`
- `image_y_px`
- `layout_x_um`
- `layout_y_um`
