import { assessRidges, enhanceRidges, paintImpression } from './fingerprint.js';

const MAX_SIDE = 1200;
const MAX_UPLOAD_BYTES = 3 * 1024 * 1024;
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function fitCanvas(source, crop, probeSize = 0) {
  const { x, y, width, height } = crop;
  const scale = probeSize
    ? Math.min(1, probeSize / Math.min(width, height), (probeSize * 1.4) / Math.max(width, height))
    : Math.min(1, MAX_SIDE / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, x, y, width, height, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function pixels(canvas) {
  return canvas.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, canvas.width, canvas.height);
}

function checkSource(source, crop) {
  let best, previousSize;
  // The spacing of the photographed lines changes with lens, distance and
  // framing. Assess more than one sampling scale without enlarging the image.
  for (const size of [360, 230, 500]) {
    const canvas = fitCanvas(source, crop, size);
    if (previousSize === canvas.width) continue;
    previousSize = canvas.width;
    const quality = assessRidges(pixels(canvas));
    if (quality.ok) return quality;
    if (!best || quality.score > best.score) best = quality;
  }
  return best;
}

function checkCanvas(canvas) {
  return checkSource(canvas, { x: 0, y: 0, width: canvas.width, height: canvas.height });
}

function candidate(source, crop) {
  const canvas = fitCanvas(source, crop);
  return { canvas, quality: checkCanvas(canvas) };
}

// Map the actual guide through CSS object-fit: cover, including the cropped-off
// parts of a wide camera stream. The same coordinates are used on capture.
export function guideCrop(video, oval) {
  const view = video.getBoundingClientRect();
  const guide = oval?.getBoundingClientRect();
  const vw = video.videoWidth, vh = video.videoHeight;
  if (!vw || !vh || !view.width || !view.height || !guide?.width || !guide.height) return null;
  const scale = Math.max(view.width / vw, view.height / vh);
  const hiddenX = (vw - view.width / scale) / 2;
  const hiddenY = (vh - view.height / scale) / 2;
  return {
    x: hiddenX + (guide.left - view.left) / scale,
    y: hiddenY + (guide.top - view.top) / scale,
    width: guide.width / scale,
    height: guide.height / scale,
  };
}

export function checkLiveFrame(video, oval) {
  const crop = guideCrop(video, oval);
  if (!crop || video.readyState < 2) return null;
  return checkSource(video, crop);
}

function centeredCrop(width, height, aspect, fraction = 1) {
  const cropWidth = Math.min(width, height * aspect) * fraction;
  const cropHeight = cropWidth / aspect;
  return { x: (width - cropWidth) / 2, y: (height - cropHeight) / 2, width: cropWidth, height: cropHeight };
}

async function readPhoto(blob, read) {
  const url = URL.createObjectURL(blob);
  try {
    const image = new Image();
    await new Promise((resolve, reject) => {
      image.onload = resolve;
      image.onerror = () => reject(new Error('This photo could not be opened. Try a JPEG photo.'));
      image.src = url;
    });
    return read(image);
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function withTimeout(promise, ms) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => { timer = setTimeout(() => reject(new Error('Still capture timed out.')), ms); }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

function better(a, b) {
  if (!a) return b;
  if (a.quality.ok !== b.quality.ok) return b.quality.ok ? b : a;
  return b.quality.score > a.quality.score ? b : a;
}

export async function bestCameraFrame(video, oval, track, current) {
  let best;
  for (let i = 0; i < 3; i++) {
    if (i) await delay(100);
    if (!current()) return null;
    const crop = guideCrop(video, oval);
    if (!crop || video.readyState < 2) continue;
    best = better(best, candidate(video, crop));
  }

  // takePhoto can offer more detail than the video stream. Keep the best
  // actual video frame for cameras without still support or with slow shutters.
  if (track?.readyState === 'live' && typeof window.ImageCapture === 'function') {
    const vw = video.videoWidth, vh = video.videoHeight;
    const crop = guideCrop(video, oval);
    try {
      const photo = await withTimeout(new window.ImageCapture(track).takePhoto(), 2000);
      if (!current()) return null;
      const still = await readPhoto(photo, (image) => {
        const w = image.naturalWidth, h = image.naturalHeight;
        if (!crop || (w > h) !== (vw > vh)) return null;
        const visible = centeredCrop(w, h, vw / vh);
        const scale = visible.width / vw;
        return candidate(image, {
          x: visible.x + crop.x * scale, y: visible.y + crop.y * scale,
          width: crop.width * scale, height: crop.height * scale,
        });
      });
      if (still) best = better(best, still);
    } catch {
      // Some browsers expose the interface even when this track cannot take stills.
    }
  }
  if (!best) throw new Error('Camera frame unavailable. Try the close-up photo option.');
  return best;
}

export function fromCloseUp(file) {
  return readPhoto(file, (image) => {
    const w = image.naturalWidth, h = image.naturalHeight;
    // Start wide enough to retain a pad photographed sideways. If the finger
    // occupied only the centre of a landscape photo, also try an upright crop.
    const aspect = Math.max(0.78, Math.min(1.28, w / h));
    let best = candidate(image, centeredCrop(w, h, aspect, 0.96));
    if (best.quality.ok) return best;
    if (aspect > 1) {
      best = better(best, candidate(image, centeredCrop(w, h, 0.8, 0.95)));
      if (best.quality.ok) return best;
    }
    return better(best, candidate(image, centeredCrop(w, h, aspect, 0.70)));
  });
}

function impressionCanvas(impression, inverted) {
  const { data, width, height } = paintImpression(impression, inverted);
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d', { willReadFrequently: true }).putImageData(new ImageData(data, width, height), 0, 0);
  return canvas;
}

async function encode(canvas) {
  const blobOf = (type, quality) => new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('Could not save the impression.')), type, quality);
  });
  const png = await blobOf('image/png');
  if (png.size <= MAX_UPLOAD_BYTES) return png;
  const jpeg = await blobOf('image/jpeg', 0.95);
  if (jpeg.size > MAX_UPLOAD_BYTES) throw new Error('The impression exceeds the 3 MB attachment limit.');
  return jpeg;
}

export async function finishImpression(frame) {
  if (!frame.quality.ok) return { quality: frame.quality };
  const impression = enhanceRidges(pixels(frame.canvas), frame.quality);
  const canvas = impressionCanvas(impression, false);
  const quality = checkCanvas(canvas);
  if (!quality.ok) return { quality };
  return { quality, impression, blob: await encode(canvas) };
}

export function changePolarity(impression, inverted) {
  return encode(impressionCanvas(impression, inverted));
}
