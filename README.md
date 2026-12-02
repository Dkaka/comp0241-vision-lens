# COMP0241 Vision Lens

A phone-first page that shows the camera full-screen and applies the COMP0241 image-processing
techniques live with WebGL2 shaders. A frame can be frozen, or a photo loaded, and the same
techniques (plus CPU "still" methods) run on the still image.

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
| `#t=canny&sigma=1.5&…` | Technique id and any non-default parameters; written back as you change things. Values are sanitised on load. |
| `#…&q=720&hist=1&hm=rgb&cmp=0&fit=contain` | Page options: quality (480/720/960/1280), histogram panel, histogram of grey/rgb, compare wipe, fill/whole image. |

## Files

```
index.html             shell, start screen, messages (<template data-msg>) and extra About text (<template data-about>)
lens.css               styles (tokens from the COMP0241 lab tutorials)
js/main.js             state, URL hash, wiring, render loop, still-job dispatch, window.__lens
js/camera.js           getUserMedia, front/rear switch, photo import, error mapping
js/gl.js               WebGL2 wrapper used by every technique (API below)
js/ui.js               picker, controls generated from params, view options, wipe, histogram panel
js/params.js           pure: defaults, sanitise, hash parse/build
js/hist.js             pure: histograms, CDF, equalisation / stretch / auto-contrast LUTs
js/stillhelpers.js     pure: helpers passed to runStill (also seeded RNG)
js/worker.js           module worker that runs still techniques
js/testimage.js        deterministic 640 × 480 test image
js/techniques/index.js registry, ordered by lecture
js/techniques/common.js shared GPU blocks: grey, separable Gaussian/box, Sobel GLSL
js/techniques/l2a.js … l6a.js  one file per lecture
tools/check.sh         node syntax check of every module + unit tests
tools/test.mjs         unit tests (histogram/LUT, k-means, hash sanitising, registry, test image)
```

Run the checks with `sh tools/check.sh` (Node 18+).

## Adding a technique

A technique is a plain object exported in the default array of a lecture file
(`js/techniques/lXX.js`). New files must be imported in `js/techniques/index.js`; the registry
sorts by the `LECTURES` order there (add a lecture entry for a new lecture). Technique modules must
not touch the DOM or `window` at import time: the worker imports the same registry.

```js
{
  id: 'canny',                 // unique; letters, digits, - or _. Used in the URL hash.
  lecture: '4A',               // lecture code; the chip shows `${lecture} ${group}`
  group: 'Edges',
  title: 'Canny',
  blurb: '…',                  // one or two sentences + the formula, HTML allowed. Shown under "About".
  kind: 'live' | 'still',
  params: [ /* see below */ ],

  // optional
  wantsHist: true,             // picking it in the UI switches the histogram panel on
  maxSize: 640,                // still only: long side of the image given to runStill (default 640)

  // kind 'live'
  run(g, src, p, ctx) -> target,
  overlay(ctx2d, info, p),     // optional 2-D drawing above the image

  // kind 'still'
  async runStill(imageData, p, helpers) -> { image?, text?, overlay? },
}
```

Extra About text can go in `index.html` as `<template data-about="<id>">…</template>`; it is shown
after the blurb. Everything is optional except the blurb.

### Parameters

| type | fields | value |
| --- | --- | --- |
| `range` | `min, max, step, value, unit?` | number, snapped to `step` from `min` and clamped |
| `select` | `options: [{value, label}]` (label may be HTML), `value` | string; ≤ 5 options → segmented control, else `<select>` |
| `toggle` | `value` | boolean |
| `kernel3` | `value` (9 numbers, row-major, top row first), `presets?: [{label, value}]` | number[9], each clamped to ±32 |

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
__lens.waitStill()            // after renderOnce: Promise of the still-job result
__lens.useTestImage()
```

Example (all techniques compile and run): load `?src=test`, then

```js
for (const id of __lens.techniques) { __lens.setTechnique(id); console.log(id, __lens.renderOnce()); }
```
