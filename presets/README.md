# External JSON Presets (`filmlab_look@1.0`)

Drop custom `.json` look files into `presets/user/` and click **Reload JSON** inside the **Film Stock Library** gallery in FilmLab Studio (no ComfyUI restart needed for live previews; restart to refresh the ComfyUI node dropdown combo).

Built-in Cinema Looks live in `presets/looks/` and cannot overwrite any of the 24 built-in physical film stocks.

## Schema Example

```json
{
  "schema": "filmlab_look@1.0",
  "name": "My Custom Look",
  "extends": "Kodak Vision3 500T",
  "category": "Cinema Looks",
  "subtitle": "500T · Warm Highlights",
  "description": "Short tooltip description shown on hover in the FilmLab Studio gallery.",
  "overrides": {
    "tone_contrast": 0.10,
    "subtractive_sat": 0.08,
    "shadow_tint_rgb": [-0.04, 0.01, 0.04],
    "highlight_tint_rgb": [0.05, 0.02, -0.04],
    "hue_shift_luma": [
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.12, 0.06, 0.0],
      [-0.04, -0.02, 0.0],
      [-0.08, -0.04, 0.0],
      [0.0, 0.0, 0.0]
    ],
    "sat_shift_luma": [
      [0.05, 0.10, 0.02],
      [0.04, 0.08, 0.04],
      [-0.12, -0.08, -0.10],
      [0.12, 0.06, -0.04],
      [0.10, 0.04, -0.06],
      [-0.10, -0.08, -0.08]
    ],
    "lum_shift_luma": [
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0],
      [0.0, 0.0, 0.0]
    ]
  }
}
```

### 2D `Hue × Luma` Table Layout
- **Rows (6 hue sectors):** `Red`, `Yellow`, `Green`, `Cyan`, `Blue`, `Magenta`.
- **Columns (`L >= 2` lightness nodes):** evenly spaced across perceptual lightness `[0.0 .. 1.0]` (for example 3 columns = `[Shadows, Midtones, Highlights]`, or 5 columns = `[0, 0.25, 0.5, 0.75, 1.0]`).
- All shifts are smoothly gated near neutral gray (`chroma = 0`) so achromatic tones remain invariant.
- Safe clamping bounds: `hue_shift_luma ∈ [-0.80, 0.80]`, `sat_shift_luma ∈ [-0.85, 0.85]`, `lum_shift_luma ∈ [-0.65, 0.65]`, `default_radius ∈ [0.04, 0.18]`, `default_strength ∈ [0.15, 0.45]`.
