# COMP0241 Vision Lens

A phone-first page that shows the camera full-screen and applies the COMP0241 image-processing
techniques live with WebGL2 shaders. The slower CPU "still" methods also run on live video, at the
rate the device manages (at most about 10 Hz), and once at full size on a frozen frame or a loaded
photo. SIFT matching works on two captured photos, or on a captured photo A and the live camera as
B, and the ICP entry (8A) opens a separate point-cloud page, `icp.html`.

Served by GitHub Pages at <https://dkaka.github.io/comp0241-vision-lens/>. Every URL in the page is
relative, so it works from that sub-path and from any local server.

No build step, no npm, no runtime libraries, no CDN requests: plain ES modules and WebGL2.

## Run locally

```sh
python3 -m http.server 8761 --bind 127.0.0.1
# open http://127.0.0.1:8761/            (camera; localhost counts as a secure context)
# open http://127.0.0.1:8761/?src=test   (procedural test image, no camera prompt)
```

A phone on the same Wi-Fi needs **https** for the camera (plain `http://192.168…` is not a secure
context); use the Pages URL, or the test image / Load photo.

URL switches:

| Switch | Effect |
| --- | --- |
| `?src=test` | Start on the procedural test image, no camera prompt. |
| `?fmt=8` | Force RGBA8 render targets (the fallback when half-float targets are unavailable). |
| `#t=canny&sigma=1.5&…` | Technique id and any non-default parameters; written back as you change things. Values are sanitised on load. A `point` param is written as `seed=0.383,0.534`. `#t=icp` (a page entry) is ignored. |
| `#…&q=720&hist=1&hm=rgb&cmp=0&fit=contain&sr=1` | Page options: quality (480/720/960/1280), histogram panel, histogram of grey/rgb, compare wipe, fill/whole image, rate cap of still techniques on live video (`auto` = 10 Hz, `2`, `1`, `0.5` Hz). |

## Files

```
index.html             shell, start screen, messages (<template data-msg>) and extra About text (<template data-about>)
lens.css               styles (tokens from the COMP0241 lab tutorials)
js/main.js             state, URL hash, wiring, render loop, still/pair job dispatch (incl. slow-live), taps, window.__lens
js/camera.js           getUserMedia, front/rear switch, photo import, error mapping
js/gl.js               WebGL2 wrapper used by every technique (API below)
js/ui.js               picker, controls generated from params, view options, wipe, histogram panel, pair bar
js/params.js           pure: defaults, sanitise, hash parse/build
js/hist.js             pure: histograms, CDF, equalisation / stretch / auto-contrast LUTs
js/stillhelpers.js     pure: helpers passed to runStill (also seeded RNG)
js/slowlive.js         pure: slow-live rate cap and rate record, job image size, pair jobs that keep photo A's features
js/worker.js           module worker that runs still and pair techniques
js/testimage.js        deterministic 640 × 480 test image
js/techniques/index.js registry, ordered by lecture (also the 8A ICP page entry)
js/techniques/common.js shared GPU blocks: grey, separable Gaussian/box, Sobel GLSL
js/techniques/l2a.js … l6a.js  one file per lecture (default export)
js/techniques/l3a_region.js, l4a_hough.js, l4b_sift.js  CPU techniques (named export `techniques`)
js/cpu/                pure CPU cores: region.js (region growing, components), hough.js, sift.js, twoview.js
icp.html, icp.css      ICP page; links back to the lens (?from= carries the lens query and hash)
js/icp/                ICP maths (icp.js), its worker, data loader and the WebGL2 view (view.js)
data/icp/              bundled depth pair used by icp.html
tools/check.sh         node syntax check of js/, js/techniques, js/cpu, js/icp, tools + all four test files
tools/test.mjs         unit tests (histogram/LUT, k-means, params incl. point, hash, registry, slow-live, test image)
tools/test_stills.mjs  region growing, connected components, Hough
tools/test_sift.mjs    SIFT and two-view geometry
tools/test_icp.mjs     ICP
```

Run the checks with `sh tools/check.sh` (Node 18+).

## Adding a technique

A technique is a plain object exported in the default array of a lecture file
(`js/techniques/lXX.js`), or in a named `techniques` array. New files must be imported in
`js/techniques/index.js`; the registry
sorts by the `LECTURES` order there (add a lecture entry for a new lecture). Technique modules must
not touch the DOM or `window` at import time: the worker imports the same registry.

```js
{
  id: 'canny',                 // unique; letters, digits, - or _. Used in the URL hash.
  lecture: '4A',               // lecture code; the chip shows `${lecture} ${group}`
  group: 'Edges',
  title: 'Canny',
  blurb: '…',                  // one or two sentences + the formula, HTML allowed. Shown under "About".
  kind: 'live' | 'still' | 'pair' | 'page',
  params: [ /* see below */ ],

  // optional
  wantsHist: true,             // picking it in the UI switches the histogram panel on
  maxSize: 640,                // still only: long side of the image given to runStill (default 640)
  liveMaxSize: 320,            // still / pair: long side on live video (default maxSize; pair: 480)

  // kind 'live'
  run(g, src, p, ctx) -> target,
  overlay(ctx2d, info, p),     // optional 2-D drawing above the image

  // kind 'still'
  async runStill(imageData, p, helpers) -> { image?, text?, overlay?, overlayData? },
  drawOverlay(ctx2d, w, h, overlayData, p),   // optional, main thread, draws overlayData

  // kind 'pair' (two photos)
  photos: ['A', 'B'],
  async runPair(imageA, imageB, p, helpers) -> { overlayData, text? },   // worker-safe
  drawPair(ctx2d, w, h, overlayData, p),      // main thread: draws both photos and the result
  pairText(overlayData, ratio, short?) -> string,  // main thread: the status line, recomputed on redraw;
                                                   // short: compact form used with live video
  pairFeatures(image, p) -> f, pairMatch(fA, fB, p) -> {overlayData, text?},  // optional split of
                                                   // runPair so photo A's features are kept (worker-safe)

  // kind 'page' (a separate page, e.g. ICP)
  href: 'icp.html',            // relative; opened as href?from=<lens query + hash>, camera stopped first
}
```

Kinds `pair` and `page` are new; the WebXR mode and anything else that only handles `live`
techniques should skip other kinds.

Extra About text can go in `index.html` as `<template data-about="<id>">…</template>`; it is shown
after the blurb. Everything is optional except the blurb.

### Parameters

| type | fields | value |
| --- | --- | --- |
| `range` | `min, max, step, value, unit?` | number, snapped to `step` from `min` and clamped |
| `select` | `options: [{value, label}]` (label may be HTML), `value` | string; ≤ 5 options → segmented control, else `<select>` |
| `toggle` | `value` | boolean |
| `kernel3` | `value` (9 numbers, row-major, top row first), `presets?: [{label, value}]` | number[9], each clamped to ±32 |
| `point` | `value: {x, y}`, `hint?` | `{x, y}` in 0–1 image coordinates (x right, y down), 3 decimals. Not a control: the row shows the hint (default "Tap the image to set the seed") and the value. A tap on the image (not a drag, not on a panel or the wipe handle) sets it and re-runs; on live video it applies from the next slow-live job. At most one per technique. |

Select options may be `[{value, label}]` or plain values. Any param may set `redrawOnly: true`
(pair techniques): changing it calls `drawPair` again without recomputing, and it is left out of
the recompute key. Other param changes recompute, debounced by 300 ms.

Every param has `id` and `label` (label may be HTML). Param ids must not be one of the page's hash
keys `t, q, hist, hm, cmp, fit` (`tools/test.mjs` checks this). Defaults must survive
`sanitise` unchanged (also checked). `p` passed to `run`/`runStill` is `{[id]: value}`, already
sanitised.

### Live techniques: `run(g, src, p, ctx)`

* `g` is a `js/gl.js` wrapper bound to **some** WebGL2 context: the page canvas now, a WebXR
  context later. Do not assume which, do not keep GL objects in module scope, and do not call
  `getContext`. Get everything through `g`; programs compile lazily and are cached per wrapper.
* `src` is `{tex, width, height}` — the frame at the working resolution (long side ≤ the Quality
  setting), RGB in [0, 1], alpha 1. Do not assume what produced it.
* `ctx` is `{still: boolean, frame: number}`; `still` is true for a frozen frame or photo (Canny uses
  it to run more hysteresis passes). It may be absent.
* Return a texture-like (`{tex, width, height}`) holding displayable RGB in [0, 1]. It is normally
  the same size as `src`; a different size is stretched to the same frame. Returning one of `g`'s
  pooled targets is fine: it stays valid until the next `g.beginFrame()`.
* Never draw into a texture you are reading in the same pass (use `g.pingpong`).

### `overlay(ctx2d, info, p)`

Called after each live frame on a transparent canvas in device pixels. When compare is on, it is
clipped to the processed side. `info`:

```
{ canvasWidth, canvasHeight, dpr,            // overlay canvas size (device px), device-pixel ratio
  width, height,                             // working image size (image px)
  scale, offsetX, offsetY, toCanvas(x, y),   // image px -> canvas px: [offsetX + x*scale, offsetY + y*scale]
  wipe }                                     // compare position 0..1, or null
```

### Still techniques: `runStill(imageData, p, helpers)`

Runs in `js/worker.js` (a module worker; if module workers fail it runs on the main thread with the
same arguments). `imageData` is ImageData-like `{width, height, data: Uint8ClampedArray RGBA}`,
reduced so the long side is ≤ `maxSize` (default 640). Re-run happens automatically (debounced)
when params change. Return (or resolve to):

* `image` — ImageData-like result; shown as the processed image (stretched to the frame).
* `text` — one short line shown above the controls (e.g. iteration count).
* `overlay` — **serialisable** shapes in result-image pixel coordinates (functions cannot leave a
  worker): `{type: 'line', x1, y1, x2, y2}`, `{type: 'circle', x, y, r, fill?}`,
  `{type: 'cross', x, y, size?}`, `{type: 'polyline', points: [x0, y0, x1, y1, …], closed?}`,
  `{type: 'text', x, y, text}`; each may have `color` (CSS, default the accent red) and `width`
  (CSS px, default 1.5).
* `overlayData` — alternatively, any structured-cloneable data (typed arrays are fine). The shell
  calls the entry's own `drawOverlay(ctx, w, h, overlayData, p)` on the main thread, with the
  context translated and scaled so that a `w × h` box in CSS px is exactly the displayed image
  (the whole image, stretched). Only data crosses the worker boundary; the function is looked up
  on the registry entry.

Without `image`, the original is shown under the overlay.

**Slow-live.** On live video a still technique runs continuously: the shell grabs the current
frame (long side ≤ `liveMaxSize`, else `maxSize`), runs `runStill` in the worker and, when the
result is in, grabs the next frame, no sooner than the rate cap (View › Slow techniques: Auto =
100 ms, or 2 / 1 / 0.5 Hz). At most one job is in flight and a running job is never cancelled for
a newer frame; parameter changes and taps apply from the next job. A technique switch, or a freeze,
replaces the running job. The processed side of the wipe shows the result with the frame it was
computed from (the result `image`, or a copy of that frame under the overlay), so result and
picture always match; the original side stays live. The top bar shows the result rate, the job
image size and the display frame rate (`2.4 Hz · 320×240 · 30 fps`); there is no busy bar for
these jobs. Freeze runs the technique once at `maxSize`, as on a photo. Keep `liveMaxSize` at
320–480 for techniques that take more than ~20 ms at 640 px on a laptop, so phones keep up.

### Pair techniques: `runPair(imageA, imageB, p, helpers)`

The sheet shows **Capture A** and **Capture B** (with thumbnails) and a **Matches / Recapture**
button. A capture grabs the current camera frame, frozen frame or photo as ImageData with the long
side ≤ 480 px. With the test image (`?src=test`), Capture B gives a fixed rotated (12°), scaled
(0.8) and shifted copy, so the flow can be checked without a camera. With both photos the shell
runs `runPair` in the worker (main-thread fallback as for stills), then shows a full-view 2-D
canvas, sized to the part of the screen not covered by the bar and the sheet, and calls
`drawPair` on it. `ImageData`-like objects in `overlayData.A.image` / `.B.image` are turned into
real `ImageData` first. Recapture hides the canvas and returns to the camera.

With live video, capturing A starts live matching: the B slot reads **B: live** and every cycle
grabs the current frame as B (long side ≤ `liveMaxSize`, default 480), matches it with A and
redraws the matches view, at the same rate cap as the still techniques. If the technique has
`pairFeatures` and `pairMatch`, the worker keeps A's features (keyed by A's capture and the
non-`redrawOnly` params), so a cycle costs B's features and the matching only; A is computed
again only after a new capture or a parameter change. Tapping the slot switches to **B: hold**,
which keeps the B on screen, so `redrawOnly` params (the ratio test) can be explored on a fixed
pair; tapping again goes back to live. Recapture stops the cycles until Matches is tapped again.
The text line shows the rate and `pairText(data, ratio, true)`. On a frozen frame, a photo or the
test image, Capture B works as described above.

`helpers`: `progress(fraction)` (drives the busy bar), `makeImage(w, h, data?)`,
`toGrey(img) -> Float32Array` (0–255, BT.601), `rng(seed) -> () => [0, 1)` (mulberry32).

## `js/gl.js` API

`createGL(canvas, {forceRGBA8})` gets a WebGL2 context and returns `wrapGL(gl, opts)`.
`wrapGL(gl, opts)` wraps any existing WebGL2 context (use this for WebXR's context).

Texel convention: **row 0 is the top image row** everywhere (no `UNPACK_FLIP_Y`). In a pass,
`v_uv = (0, 0)` is texel (0, 0), so `+y` in uv and in texel offsets points *down* the image, as in
OpenCV. Only the page's display pass flips for the canvas. `texture()` and `texelFetch()` agree.

| Member | Description |
| --- | --- |
| `g.gl` | the WebGL2 context |
| `g.float` | true when targets are RGBA16F (`EXT_color_buffer_float` or `EXT_color_buffer_half_float` and a complete test FBO); false → RGBA8 |
| `g.program(fragSrc)` | compile + link once (cache key: the source string). `fragSrc` is the body only; the header below is prepended. Throws with the log and numbered source on error. |
| `g.draw(progOrSrc, uniforms, target)` | draw the fullscreen triangle into `target` (`{fbo, width, height, x?, y?}`; `null` = default framebuffer at drawing-buffer size). Returns `target`. |
| `g.pass(fragSrc, uniforms, {width, height, filter?, format?})` | program + new pooled target + draw; returns the target |
| `g.target(w, h, {filter: 'linear'\|'nearest', format: 'auto'\|'rgba8'})` | pooled target `{tex, fbo, width, height}`, valid until the next `g.beginFrame()` |
| `g.pingpong(w, h, opts)` | `{read, write, swap()}` from the pool for iterative passes |
| `g.persistent(key, w, h, opts)` | named target that survives frames (re-created on size/format change) |
| `g.copy(src, dst)` / `g.copy(src, w, h)` | resample a texture into a target / a new pooled target |
| `g.upload(key, source, {mipmap?, filter?})` | upload a video, image, canvas, ImageBitmap, ImageData or `{width, height, data}` into a named RGBA8 texture; returns `{tex, width, height}` |
| `g.dataTexture(key, w, h, data, {filter?})` | named data texture: `Uint8Array` → RGBA8, `Float32Array` → RGBA32F (nearest) |
| `g.named(key)` | look up a named texture/target |
| `g.read(tex, w?, h?)` | resample to w × h in an RGBA8 target and `readPixels`; returns `{width, height, data: Uint8Array}`, rows top-first |
| `g.beginFrame()` | start a frame: recycles the pool, frees targets unused for ~120 frames |
| `g.reset()` | drop every GL object (after `webglcontextrestored`); programs recompile lazily |
| `g.isLost()` | `gl.isContextLost()` |
| `g.header` | the GLSL header prepended to every fragment shader |

Uniforms are set by name from the program's active uniforms, with the setter chosen from the GLSL
type: `float`/`int`/`bool` take a number or boolean, `vecN`/`ivec2` an array, `float x[N]` a
`Float32Array`, `mat3`/`mat4` an array, `sampler2D` a texture-like or `WebGLTexture` (texture units
are assigned automatically). Names missing from `uniforms` are left unset; `uniform vec2 u_outSize`
is filled with the target size if you do not pass it.

The header gives every fragment shader:

```glsl
#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
#define LENS_FLOAT 1            // or 0 with RGBA8 targets
in vec2 v_uv; out vec4 fragColor;
const vec3 LUMA;  const vec3 ACCENT;   // BT.601 weights; #e30613
float luma(vec3 c);  vec3 hsv2rgb(vec3 hsv);
vec4 packS(vec4 v, float range);  vec4 unpackS(vec4 c, float range);  // signed values in a target
vec4 packU(vec4 v, float range);  vec4 unpackU(vec4 c, float range);  // non-negative values up to range
```

With float targets the pack functions are the identity; with RGBA8 they store `0.5 + 0.5 v/range`
(signed) or `v/range`. Write intermediate signed values with `packS`, read them with `unpackS`, and
the shader does not need to know the format. The encodings are affine, so normalised filters (e.g.
`gaussian` in `common.js`) work on packed data directly. Loops need constant bounds: use a `MAX`
constant and `continue`/`break` against a uniform.

`js/techniques/common.js` exports `size(t, opts)`, `texel(t)`, `grey(g, src)`,
`gaussian(g, src, σ)` (separable, radius ⌈3σ⌉ ≤ 24), `box(g, src, n)`, the `SEP`/`GREY` shader
sources and `SOBEL_GLSL` (needs `uniform sampler2D u_src; uniform vec2 u_t;` declared first; gives
`I_(offset)` and `sobel(offset) -> (gx, gy)`, OpenCV weights, y down).

## Scripted checks: `window.__lens`

```js
__lens.state                  // live state object (techId, params, globals, work size, lastError, still …)
__lens.techniques             // ids in order
__lens.setTechnique(id)       // -> boolean
__lens.setParam(id, value)    // sanitised; returns the stored value
__lens.setGlobal(key, value)  // q, hist, hm, cmp, fit
__lens.renderOnce()           // -> {ok, error}
__lens.readProcessed()        // -> {width, height, data: Uint8Array RGBA}, the processed image
__lens.readOriginal()         // same for the working-resolution source
__lens.waitStill()            // after renderOnce: Promise of the still- or pair-job result
__lens.useTestImage()
__lens.capture('A' | 'B')     // pair techniques: capture from the current source -> boolean
                              // (live video: A starts live matching, B holds the grabbed frame)
__lens.setBMode('live' | 'hold')  // live video with photo A: B follows the camera or is held -> boolean
__lens.slowRate()             // -> {hz, ms, width, height, count, featA, live}: slow-live result rate,
                              //    ms from grab to result, job image size, photo A feature runs
__lens.liveStep()             // one slow-live cycle now (ignores the cap): Promise of slowRate(), or
                              //    null when no still technique / live photo B is running on live video
__lens.showPair(on)           // show / hide the matches view
__lens.tapImage(clientX, clientY)  // as a tap on the image: sets a point param -> boolean
```

## Layout notes

The image is fitted (Fill or Whole image) into the part of the screen between the top bar and the
controls sheet (left of the sheet on wide screens), so the sheet does not hide its lower part.
The sheet is 34 % of the height by default; tapping its handle row folds it down to that row.
The camera `<video>` stays in the layout at full size behind the opaque WebGL canvas (not 2 px,
not transparent, not `display: none`), because some iOS versions stop delivering frames from a
video they consider invisible.

Example (all techniques compile and run): load `?src=test`, then

```js
for (const id of __lens.techniques) { __lens.setTechnique(id); console.log(id, __lens.renderOnce()); }
```
