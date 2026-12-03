# AR mode (WebXR) notes

Android Chrome on an ARCore phone only. Code in `js/xr/`, styles in `xr.css`, Node tests in
`tools/test_xr.mjs`, a desktop harness in `xr_test.html`. Nothing here has run on a phone yet:
the sections below separate what the specs and samples say from what is a guess, and the
debug panel is built to settle the guesses on the first run.

## Files

```
js/xr/index.js      initXR(api): support check, Enter AR button, session, per-frame loop, AR panel,
                    debug panel, captures, lens windows, ?demo=epipolar
js/xr/render.js     separate xrCompatible WebGL2 context + wrapGL; camera copy, depth upload,
                    AR-only passes (depth view, threshold, gated filter, edges), final composite
js/xr/xrmath.js     pure: projection to view UV / pixels, window corners, depth decoding,
                    normDepthBufferFromNormView, intrinsics from the projection matrix
js/xr/epimodel.js   pure: K_A, K_B, (R, t), F from two captures; SIFT matches classified by F
js/xr/epipolar.js   viewer: both images, matches green/red by a pixel threshold, tap -> epipolar line
js/xr/results.js    sheet after AR: ICP tab (mountIcpView) and SIFT + epipolar tab; Save pair (.json)
js/xr/synthetic.js  pure: procedural textured scene rendered from two known poses, packed as captures
xr.css              AR panel, debug panel, results sheet, epipolar viewer
tools/test_xr.mjs   node tools/test_xr.mjs
xr_test.html        harness: initXR on a page without AR, GPU self-test, fake session, demo
```

## Design choices

**Separate GL context.** `render.js` makes its own canvas with `getContext('webgl2', {xrCompatible: true})`
and wraps it with `wrapGL`. The shell's context was not created XR-compatible, and
`makeXRCompatible()` on it may lose and restore the context (the spec allows it when the XR
device needs a different GPU), which would drop every shell program and target mid-session.
Techniques keep no GL objects of their own and cache programs per wrapper, so a second wrapper
costs only a recompile on first use. The shell keeps running behind the overlay with its canvas
hidden.

**Shell state is read every frame** (`state.techId`, `state.params[techId]`, `globals.q`,
`globals.cmp`, `wipeX`), so the shell's picker, sliders and compare wipe work inside AR with no
change subscription.

**All features are optional** (`camera-access`, `dom-overlay`, `depth-sensing`, `hit-test`,
`anchors`, `local`), so a phone that refuses one still starts a session; each AR mode checks what
was granted. If `requestSession` itself rejects, smaller sets are tried (each attempt is listed in
the debug report). `requestSession` is the first `await` after the tap, so it stays inside the
user activation; `onEnter()` (release the getUserMedia camera) runs synchronously just before.

**Camera image to working image.** `getCameraImage()` returns an opaque texture valid for that
frame only. It is copied every frame into a normal target (`xr.work`) at the shell's Quality
(long side ≤ q), in the shell convention (row 0 = image top). Two copy routes, switchable in the
debug panel: *sample* (draw with a WebGL2 sampler object, so the opaque texture's own parameters
are never touched; three.js samples the texture directly) and *blit* (attach it to a read
framebuffer and `blitFramebuffer`, as PlayCanvas does). Default: sample, with a vertical flip
(see the uncertainties below).

**View / image alignment.** The raw-camera-access spec guarantees the camera image is aligned
with its XRView (same pose, same frustum shape), so the working image covers the view exactly
and its texture coordinate equals the normalised view coordinate. The composite pass draws into
`baseLayer.framebuffer` at `getViewport(view)` and samples at view UV `(v_uv.x, 1 - v_uv.y)`.

**Depth** is read on the CPU (`usagePreference: ['cpu-optimized']`,
`dataFormatPreference: ['luminance-alpha', 'float32']`), decoded to metres
(`uint16 × rawValueToMeters` or `float32 × rawValueToMeters`) and uploaded as an RGBA32F texture
with buffer row 0 at texture row 0. Shaders look depth up at
`normDepthBufferFromNormView.matrix × (u, v, 0, 1)` with (u, v) the view UV (top-left origin).
It is then resampled to the working size (`xr.dwork`, metres in a float target or `packU` up to
10 m in RGBA8) for the depth modes.

**Intrinsics of a capture.** With the image aligned to the view, K follows from the projection
matrix P (column-major) and the *captured image* size W × H, not the viewport:
`fx = P0·W/2, fy = P5·H/2, skew = P4·W/2, cx = (1 − P8)·W/2 − 0.5, cy = (1 + P9)·H/2 − 0.5`
(pixel-index convention, y down; the explainer's `v0 = (1 − P9)·H/2` is measured from the bottom).
This matches `intrinsicsFromProjection` in `js/icp/icp.js`. Note that
`intrinsicsFromGLProjection` in `js/cpu/twoview.js` omits the −0.5 (its centre is half a pixel
off); `js/xr` uses its own `intrinsicsForImage` and only takes `fundamentalFromPose`,
`relativePoseFromGL` and `classifyMatches` from twoview.js. The capture is read back from the
working image at ≤ 480 px on the long side, so SIFT (which works at ≤ 480) keeps the same pixel
coordinates.

**Lens windows.** A viewer-space hit-test source gives a reticle (white ring). A tap on the image
(`select`) or *Pin here* stores the hit pose; `createAnchor()` is called on the hit result inside
the next frame (the anchors spec rejects outside an active frame). Corners are built in the
anchor's local frame (`makeWindowAxes`: on the surface, using the hit pose's Y axis as the normal,
or upright facing the camera), mapped by the anchor pose each frame (the fixed hit pose if
anchors are missing), projected with the view's projection and inverse view matrices, and passed
to the composite shader, which shows the processed image inside each convex quad and the raw
camera elsewhere. Up to 4 windows.

Lens windows is the default AR mode (first in the selector); if the session has no hit-test
source it starts in Filter instead and says why (toast, Filter hint, `modeFallback` in the
report). At most one window is *selected* (accent outline ~3 CSS px; others thin white). The
selected window is live-bound to the shell: every frame it renders with `state.techId` and
`state.params[techId]`, so chips and sliders change it directly. The others render their own
snapshot. Pinning selects the new window (it starts with the current technique). A `select`
first tries to pick a window: the tap ray is `frame.getPose(inputSource.targetRaySpace,
refSpace)` (screen taps are transient 'screen' sources; `event.frame` is only valid inside the
handler), turned into origin + −Z direction (`rayFromPose`) and intersected with each window's
plane and rectangle (`rayWindowHit`, `pickWindow`, nearest wins). A hit snapshots the old
selection, then loads the tapped window into the shell with `__lens.setTechnique` / `setParam`.
A miss, or no ray pose, pins a new window at the reticle (the hit test is the viewer's centre,
not the tap point). Previous / Next cycle the selection without tapping; Remove selected and
the width slider act on the selected window (width is stored per window). Still/pair
techniques leave the selected window unprocessed, with a note. Debug shows per-window technique
ids, the selected index and the last tap's outcome (`window 2`, `missed windows → pin`,
`no ray pose → pin`).

**DOM overlay.** The root is `#app`; the UA forces it transparent, fixed and full-screen. While
the session runs `#app.xr-active` hides the shell canvas, start screen, histogram and the shell's
action row (Freeze, Photo… act on getUserMedia, which ARCore owns). `beforexrselect` is cancelled
for taps on buttons, inputs and panels, so only taps on the bare image create `select` events.

## Confirmed from documentation

- Raw camera access: feature `camera-access`; `XRView.camera` (`XRCamera` with `width`, `height`,
  null when not granted or no aligned image); `XRWebGLBinding.getCameraImage(camera)` returns an
  opaque `WebGLTexture`, valid for the frame, to be treated as read-only; the image is aligned
  with the view (same pose and frustum shape; cropping allowed if the shape still matches).
  Intrinsics from the projection matrix and viewport as in the explainer.
  <https://immersive-web.github.io/raw-camera-access/>,
  <https://github.com/immersive-web/raw-camera-access/blob/main/explainer.md>
- Depth sensing: feature `depth-sensing`; `depthSensing: {usagePreference, dataFormatPreference}`
  (both required sequences; also `depthTypeRequest`, `matchDepthView`); usages `cpu-optimized`,
  `gpu-optimized`; formats `luminance-alpha`, `float32`, `unsigned-short`; `session.depthUsage` /
  `depthDataFormat` throw `InvalidStateError` without depth; `frame.getDepthInformation(view)`
  (throws unless CPU usage; null while depth is inactive); `XRCPUDepthInformation.data` is an
  ArrayBuffer, row-major, no padding, raw × `rawValueToMeters` = metres, 0 = invalid;
  `getDepthInMeters(x, y)` takes normalised view coordinates; normalised view coordinates have
  their origin at the top-left, x right, y down; `normDepthBufferFromNormView` is an
  `XRRigidTransform` (use `.matrix`).
  <https://immersive-web.github.io/depth-sensing/>
- Google's xrblocks library (recent) applies the matrix exactly so: top-origin view UV ->
  matrix -> buffer coordinates with row 0 first.
  <https://github.com/google/xrblocks/blob/main/src/depth/Depth.ts>
- The immersive-web samples (older) still use the pre-rename names `normTextureFromNormView` and
  `getDepth()`; index.js falls back to them.
  <https://github.com/immersive-web/webxr-samples/blob/main/proposals/phone-ar-depth.html>,
  <https://github.com/immersive-web/webxr-samples/blob/main/proposals/phone-ar-depth-gpu.html>
- DOM overlays: feature `dom-overlay`, `domOverlay: {root}` (required when the feature is used),
  `session.domOverlayState.type` (`screen` on handheld AR), the root matches `:xr-overlay` and is
  forced transparent / fixed / full-size; `beforexrselect` bubbles, cancelling it suppresses the
  XR select events but not DOM events. <https://immersive-web.github.io/dom-overlays/>
- Hit test: `requestHitTestSource({space})`, `frame.getHitTestResults(source)`,
  `result.getPose(baseSpace)`; the hit pose's Y axis is the surface normal.
  <https://immersive-web.github.io/hit-test/>
- Anchors: `hitTestResult.createAnchor()` / `frame.createAnchor(pose, space)` must be called in an
  active frame and resolve during a later frame update; `anchor.anchorSpace`, `anchor.delete()`,
  `frame.trackedAnchors`. <https://immersive-web.github.io/anchors/>,
  <https://github.com/immersive-web/webxr-samples/blob/main/hit-test-anchors.html>
- `session.enabledFeatures`: array of granted features (limited availability).
  <https://developer.mozilla.org/en-US/docs/Web/API/XRSession/enabledFeatures>
- Framework practice for the opaque camera texture: PlayCanvas blits it with a vertical flip into
  its own texture; three.js wraps it as an ExternalTexture and samples it.
  <https://github.com/playcanvas/engine/blob/main/src/platform/graphics/webgl/webgl-xr-bridge.js>,
  <https://github.com/mrdoob/three.js/blob/dev/src/renderers/webxr/WebXRManager.js>

## Uncertain (settled with the debug panel on the phone)

1. **Camera texture orientation.** The spec says nothing about it. The default assumes GL
   convention (row 0 = bottom of the picture, as a rendered texture), hence *flip camera image* on.
   If the picture is upside down, untick it.
2. **Can the opaque texture be sampled?** Not specified. *sample* is the default; if the image is
   black, switch the debug panel's *camera copy* to *blit*.
3. **Depth UV convention on Chrome.** The spec and xrblocks say top-left view UV; the old Chrome
   samples feed a bottom-left UV. The debug panel prints the matrix and compares
   `getDepthInMeters()` with this page's own decode + matrix at four points ("UA / ours"); if they
   disagree, try *depth: flip view v* and *flip buffer rows* until they agree and the depth view
   lines up with the camera image. (The UA / ours check covers the CPU path used by captures and
   ICP; the toggles only affect the GPU lookups.)
4. **Camera image aspect vs. viewport.** Alignment means the frustum shapes match, so the camera
   image aspect should equal the viewport's. The panel prints both; the epipolar viewer warns if
   the capture's aspect disagrees with its projection matrix.
5. **`session.enabledFeatures`** may be missing on some Chrome versions; then each feature is
   tried and the first failure is reported instead.
6. **Depth formats.** `unsigned-short` is not requested, because an enum value the browser does
   not know makes `requestSession` throw.
7. **Performance.** All passes run at the shell's Quality; techniques such as Canny at 1280 may be
   slow on a phone. Lower Quality in View if fps in the debug panel is low.

## Desktop checks

- `node tools/test_xr.mjs`: projection of window corners to NDC / pixels against hand-computed
  cases, window orientation, depth decoding (both formats, byte offsets, invalid values), the UV
  transform (identity, 90° rotation, y flip) and depth lookup, intrinsics from the projection
  matrix (and at a downscaled capture size), line clipping, and on the synthetic pair: true
  correspondences on their epipolar lines (max 2e-13 px), ICP reference = inverse two-view pose,
  depth clouds consistent under the reference, and SIFT ratio-test matches mostly consistent with F
  (225 of 233 within 2 px).
- `xr_test.html` (any local server): `initXR` on a browser without AR (the button turns into a
  greyed "AR" whose tap shows the reason), `xrSelfTest()` (every AR GPU pass and every live
  technique on a plain WebGL2 context; flip, wipe, window and orientation checks),
  `xrMockSession()` (a fake immersive-ar session driving all six modes, a pinned window with an
  anchor, Capture A/B and the results sheet), and the epipolar demo (`?demo=epipolar`).
