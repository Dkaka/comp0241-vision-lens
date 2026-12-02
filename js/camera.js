// Camera and photo sources. Nothing here touches WebGL.

/** Start the camera on `video` (must be called from a user gesture on iOS). */
export async function startCamera(video, facing = 'environment') {
  if (!window.isSecureContext) throw named('InsecureError');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw named('UnsupportedError');
  stopCamera(video);
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } },
  });
  video.setAttribute('playsinline', '');
  video.setAttribute('muted', '');
  video.muted = true;
  video.srcObject = stream;
  try { await video.play(); } catch { /* autoplay attribute retries; iOS may need the gesture */ }
  await waitForFrame(video, 4000);
  const track = stream.getVideoTracks()[0];
  const s = (track && track.getSettings && track.getSettings()) || {};
  return { stream, facing: s.facingMode || facing };
}

export function stopCamera(video) {
  const s = video.srcObject;
  if (s && s.getTracks) s.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
}

export function frameReady(video) {
  return video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0;
}

function waitForFrame(video, ms) {
  return new Promise((resolve) => {
    if (frameReady(video)) return resolve();
    const t0 = performance.now();
    const tick = () => {
      if (frameReady(video) || performance.now() - t0 > ms) resolve();
      else setTimeout(tick, 50);
    };
    tick();
  });
}

function named(name) { const e = new Error(name); e.name = name; return e; }

/** Map a getUserMedia error to a message key used by index.html (data-msg="cam-…"). */
export function errorKey(err) {
  const n = err && err.name;
  if (n === 'NotAllowedError' || n === 'SecurityError' || n === 'PermissionDeniedError') return 'cam-denied';
  if (n === 'NotFoundError' || n === 'DevicesNotFoundError' || n === 'OverconstrainedError') return 'cam-none';
  if (n === 'NotReadableError' || n === 'TrackStartError' || n === 'AbortError') return 'cam-busy';
  if (n === 'InsecureError') return 'cam-insecure';
  if (n === 'UnsupportedError') return 'cam-unsupported';
  return 'cam-other';
}

/** True when more than one camera is listed (labels may be hidden before permission). */
export async function hasSeveralCameras() {
  try {
    const list = await navigator.mediaDevices.enumerateDevices();
    return list.filter((d) => d.kind === 'videoinput').length > 1;
  } catch { return false; }
}

/**
 * Decode a photo File into a canvas whose long side is at most maxSide, with EXIF orientation applied.
 */
export async function loadPhoto(file, maxSide = 2048) {
  let src = null, w = 0, h = 0, close = () => {};
  if (window.createImageBitmap) {
    try {
      src = await createImageBitmap(file, { imageOrientation: 'from-image' });
      w = src.width; h = src.height; close = () => src.close && src.close();
    } catch { src = null; }
  }
  if (!src) {
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.decoding = 'async';
      img.src = url;
      await img.decode();
      src = img; w = img.naturalWidth; h = img.naturalHeight;
    } finally {
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
  }
  if (!w || !h) throw new Error('decode');
  const k = Math.min(1, maxSide / Math.max(w, h));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(w * k));
  canvas.height = Math.max(1, Math.round(h * k));
  const ctx = canvas.getContext('2d');
  ctx.drawImage(src, 0, 0, canvas.width, canvas.height);
  close();
  return canvas;
}
