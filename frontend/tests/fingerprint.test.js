import test from 'node:test';
import assert from 'node:assert/strict';
import { assessRidges, enhanceRidges, paintImpression } from '../src/lib/fingerprint.js';
import { guideCrop } from '../src/lib/fingerprintCapture.js';

function photo(paint, width = 264, height = 330) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const k = 4 * (y * width + x);
      const value = paint(x, y);
      data[k] = value + 18;
      data[k + 1] = value;
      data[k + 2] = value - 12;
      data[k + 3] = 255;
    }
  }
  return { width, height, data };
}

const distance = (x, y) => ((x - 132) / 113) ** 2 + ((y - 165) / 152) ** 2;
const surface = (x, y) => 79 + x / 3 + y / 15;
const lines = (x, y) => Math.cos(2 * Math.PI * (y + 0.0014 * (x - 132) ** 2) / 8);

test('rejects a sharp silhouette with speckles and no internal lines', () => {
  const outline = photo((x, y) => {
    const d = distance(x, y);
    if ((d > 0.96 && d < 1.02) || (x * 47 + y * 103) % 257 === 0) return 32;
    return surface(x, y);
  });
  const result = assessRidges(outline);
  assert.equal(result.ok, false);
  assert.throws(() => enhanceRidges(outline, result));
});

test('smooth lighting gradients, sensor noise and one small patch cannot be accepted', () => {
  let state = 61;
  const noise = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  for (const pattern of [
    (x, y) => surface(x, y),
    (x, y) => surface(x, y) + 65 * (noise() - 0.5),
    (x, y) => surface(x, y) + (x < 110 && y < 90 ? 20 * lines(x, y) : 0),
    (x, y) => surface(x, y) + 0.45 * lines(x, y),
    (x, y) => surface(x, y) + 25 * Math.cos(y * Math.PI / 4),
  ]) assert.equal(assessRidges(photo(pattern)).ok, false);
});

test('preserves low-contrast curved lines under uneven lighting and keeps the background white in both polarities', () => {
  const input = photo((x, y) => surface(x, y) + (distance(x, y) < 1 ? 7 * lines(x, y) : 0));
  const quality = assessRidges(input);
  assert.equal(quality.ok, true);
  const impression = enhanceRidges(input, quality);
  const normal = paintImpression(impression), inverse = paintImpression(impression, true);
  const row = Math.floor(normal.height / 2), col = Math.floor(normal.width / 2);
  const at = (img, y) => img.data[(y * img.width + col) * 4];
  const centreLine = Array.from({ length: 32 }, (_, i) => at(normal, row + i - 16));
  assert.ok(Math.max(...centreLine) - Math.min(...centreLine) > 170);
  for (let y = row - 16; y < row + 16; y++) assert.equal(at(normal, y) + at(inverse, y), 255);
  assert.equal(normal.data[0], 255);
  assert.equal(inverse.data[0], 255);
  assert.equal(assessRidges(normal).ok, true);
});

test('requires adequate capture resolution', () => {
  assert.equal(assessRidges(photo(lines, 84, 100)).reason, 'resolution');
});

test('maps a portrait guide to exactly the visible area of a landscape video', () => {
  const video = {
    videoWidth: 1920, videoHeight: 1080,
    getBoundingClientRect: () => ({ left: 40, top: 20, width: 400, height: 500 }),
  };
  const oval = { getBoundingClientRect: () => ({ left: 140, top: 150, width: 200, height: 250 }) };
  const crop = guideCrop(video, oval);
  for (const [key, value] of Object.entries({ x: 744, y: 280.8, width: 432, height: 540 })) {
    assert.ok(Math.abs(crop[key] - value) < 1e-6, key);
  }
});
