// Assess the photograph before enhancing it. Only measured image intensities are
// rendered. A sharp outline alone contains no repeated ridge/valley structure.
const STEP = 18;
const PROFILE_RADIUS = 24;
const MIN_PERIOD = 4;
const MAX_PERIOD = 16;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

function smoothLuminance({ data, width, height }) {
  const gray = new Float32Array(width * height);
  for (let i = 0; i < gray.length; i++) {
    const k = 4 * i;
    gray[i] = 0.25 * data[k] + 0.62 * data[k + 1] + 0.13 * data[k + 2];
  }
  // Separable 3x3 binomial filter suppresses sensor noise before measuring gradients.
  const row = new Float32Array(gray.length);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      row[i] = (gray[x ? i - 1 : i] + 2 * gray[i] + gray[x + 1 < width ? i + 1 : i]) / 4;
    }
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      gray[i] = (row[y ? i - width : i] + 2 * row[i] + row[y + 1 < height ? i + width : i]) / 4;
    }
  }
  return gray;
}

function summedArea(values, width, height, squared = false) {
  const stride = width + 1;
  const table = new Float64Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let sum = 0;
    for (let x = 0; x < width; x++) {
      const v = values[y * width + x];
      sum += squared ? v * v : v;
      const i = (y + 1) * stride + x + 1;
      table[i] = table[i - stride] + sum;
    }
  }
  return table;
}

function rectangleSum(table, stride, left, top, right, bottom) {
  return table[bottom * stride + right] - table[top * stride + right]
    - table[bottom * stride + left] + table[top * stride + left];
}

function sample(grid, width, height, x, y) {
  x = clamp(x, 0, width - 1);
  y = clamp(y, 0, height - 1);
  const left = Math.floor(x);
  const top = Math.floor(y);
  const right = Math.min(left + 1, width - 1);
  const bottom = Math.min(top + 1, height - 1);
  const dx = x - left;
  const dy = y - top;
  return (1 - dy) * ((1 - dx) * grid[top * width + left] + dx * grid[top * width + right])
    + dy * ((1 - dx) * grid[bottom * width + left] + dx * grid[bottom * width + right]);
}

function ridgeTile(detail, width, height, x, y) {
  let xx = 0, xy = 0, yy = 0;
  for (let py = Math.max(1, y - 10); py <= Math.min(height - 2, y + 10); py += 2) {
    for (let px = Math.max(1, x - 10); px <= Math.min(width - 2, x + 10); px += 2) {
      const i = py * width + px;
      const gx = detail[i + 1] - detail[i - 1];
      const gy = detail[i + width] - detail[i - width];
      xx += gx * gx;
      yy += gy * gy;
      xy += gx * gy;
    }
  }
  const energy = xx + yy;
  if (energy < 140 || Math.hypot(xx - yy, 2 * xy) < 0.38 * energy) return null;

  // Sample across the local ridge direction. An isolated edge may be strongly
  // oriented, but it cannot alternate several times at a consistent spacing.
  const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
  const nx = Math.cos(angle), ny = Math.sin(angle);
  const profile = new Float32Array(2 * PROFILE_RADIUS + 1);
  let mean = 0;
  for (let k = -PROFILE_RADIUS; k <= PROFILE_RADIUS; k++) {
    let line = 0;
    for (let along = -4; along <= 4; along += 2) {
      line += sample(detail, width, height, x + k * nx - along * ny, y + k * ny + along * nx);
    }
    profile[k + PROFILE_RADIUS] = line / 5;
    mean += line / 5;
  }
  mean /= profile.length;
  let power = 0;
  for (let k = 0; k < profile.length; k++) {
    profile[k] -= mean;
    power += profile[k] ** 2;
  }
  const amplitude = Math.sqrt(power / profile.length);
  if (amplitude < 1.8) return null;

  let last = 0, changes = 0;
  for (const v of profile) {
    const sign = Math.abs(v) > 0.38 * amplitude ? Math.sign(v) : 0;
    if (sign && last && sign !== last) changes++;
    if (sign) last = sign;
  }
  if (changes < 5) return null;

  const corr = new Float32Array(MAX_PERIOD + 2);
  for (let lag = 1; lag < corr.length; lag++) {
    let ab = 0, aa = 0, bb = 0;
    for (let k = lag; k < profile.length; k++) {
      const a = profile[k - lag], b = profile[k];
      ab += a * b;
      aa += a * a;
      bb += b * b;
    }
    corr[lag] = ab / (Math.sqrt(aa * bb) || 1);
  }
  for (let p = MIN_PERIOD; p <= MAX_PERIOD; p++) {
    const peak = corr[p];
    const trough = Math.min(corr[Math.floor(p / 2)], corr[Math.ceil(p / 2)]);
    if (peak >= corr[p - 1] && peak >= corr[p + 1] && peak >= 0.34 && trough <= -0.32) {
      return { angle, period: p, strength: (peak - trough) / 2 };
    }
  }
  return null;
}

// Isolated matches (e.g. speckles and text strokes) must not add up to a print.
function largestRidgeRegion(tiles, columns, rows) {
  const seen = new Uint8Array(tiles.length);
  let largest = [];
  for (let seed = 0; seed < tiles.length; seed++) {
    if (seen[seed] || !tiles[seed]) continue;
    const group = [seed];
    seen[seed] = 1;
    for (let k = 0; k < group.length; k++) {
      const i = group[k], x = i % columns, y = Math.floor(i / columns);
      const tile = tiles[i];
      for (let py = Math.max(0, y - 1); py <= Math.min(rows - 1, y + 1); py++) {
        for (let px = Math.max(0, x - 1); px <= Math.min(columns - 1, x + 1); px++) {
          const next = py * columns + px;
          const other = tiles[next];
          if (seen[next] || !other) continue;
          if (Math.abs(Math.cos(tile.angle - other.angle)) < 0.58) continue;
          if (Math.max(tile.period, other.period) > 1.65 * Math.min(tile.period, other.period)) continue;
          seen[next] = 1;
          group.push(next);
        }
      }
    }
    if (group.length > largest.length) largest = group;
  }
  return largest;
}

// At the edge of a good print, worn or curved ridges can lose periodicity.
// Keep photographed detail there if several neighbouring transects still
// alternate. A single contour or smooth patch stays outside the rendering.
function hasLocalTexture(detail, width, height, x, y) {
  if (x < 16 || y < 16 || x >= width - 16 || y >= height - 16) return false;
  let amplitude = 0;
  for (let dy = -8; dy <= 8; dy += 4) {
    for (let dx = -8; dx <= 8; dx += 4) amplitude += Math.abs(detail[(y + dy) * width + x + dx]);
  }
  const threshold = Math.max(1.5, 0.5 * amplitude / 25);
  for (const stride of [1, width]) {
    const across = stride === 1 ? width : 1;
    let passing = 0;
    for (let offset = -4; offset <= 4; offset += 4) {
      const origin = y * width + x + offset * across;
      let previous = 0, changes = 0;
      for (let k = -15; k <= 15; k++) {
        const v = detail[origin + k * stride];
        if (Math.abs(v) <= threshold) continue;
        const sign = Math.sign(v);
        if (previous && previous !== sign) changes++;
        previous = sign;
      }
      if (changes >= 4) passing++;
    }
    if (passing >= 2) return true;
  }
  return false;
}

export function assessRidges(image) {
  const { width, height } = image;
  if (Math.min(width, height) < 110) return { ok: false, reason: 'resolution', score: 0 };
  const gray = smoothLuminance(image);
  const integral = summedArea(gray, width, height);
  const detail = new Float32Array(gray.length);
  let light = 0, lightCount = 0;
  for (let y = 0; y < height; y++) {
    const top = Math.max(0, y - 9), bottom = Math.min(height, y + 10);
    for (let x = 0; x < width; x++) {
      const left = Math.max(0, x - 9), right = Math.min(width, x + 10);
      const mean = rectangleSum(integral, width + 1, left, top, right, bottom) / ((right - left) * (bottom - top));
      const i = y * width + x;
      detail[i] = gray[i] - mean;
      if (x > width * 0.25 && x < width * 0.75 && y > height * 0.25 && y < height * 0.75) {
        light += gray[i];
        lightCount++;
      }
    }
  }

  const columns = Math.ceil(width / STEP), rows = Math.ceil(height / STEP);
  const tiles = new Array(columns * rows);
  const centre = new Uint8Array(tiles.length);
  let eligible = 0, centralCount = 0;
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < columns; col++) {
      const x = (col + 0.5) * STEP, y = (row + 0.5) * STEP;
      const distance = ((x - width / 2) / (width * 0.48)) ** 2
        + ((y - height / 2) / (height * 0.48)) ** 2;
      if (distance > 1) continue;
      const i = row * columns + col;
      eligible++;
      if (distance < 0.36) {
        centre[i] = 1;
        centralCount++;
      }
      tiles[i] = ridgeTile(detail, width, height, x, y);
    }
  }
  const region = largestRidgeRegion(tiles, columns, rows);
  const mask = new Uint8Array(tiles.length);
  let centralHits = 0, strength = 0, axisX = 0, axisY = 0;
  const periods = [];
  const bounds = { left: columns, right: -1, top: rows, bottom: -1 };
  for (const i of region) {
    mask[i] = 1;
    centralHits += centre[i];
    strength += tiles[i].strength;
    periods.push(tiles[i].period);
    axisX += Math.cos(2 * tiles[i].angle);
    axisY += Math.sin(2 * tiles[i].angle);
    const x = i % columns, y = Math.floor(i / columns);
    bounds.left = Math.min(bounds.left, x);
    bounds.right = Math.max(bounds.right, x);
    bounds.top = Math.min(bounds.top, y);
    bounds.bottom = Math.max(bounds.bottom, y);
  }
  const coverage = region.length / Math.max(1, eligible);
  const centralCoverage = centralHits / Math.max(1, centralCount);
  const score = 0.5 * coverage + 0.35 * centralCoverage + 0.15 * strength / Math.max(1, region.length);
  // A sharply resolved centre can occupy less of the guide on a narrow thumb.
  // Straight bands across the frame have strong periodicity but no ridge flow.
  const enoughSurface = (coverage >= 0.34 && centralCoverage >= 0.45)
    || (coverage >= 0.27 && centralCoverage >= 0.57);
  const flowSpread = 1 - Math.hypot(axisX, axisY) / Math.max(1, region.length);
  const ok = region.length >= 10 && enoughSurface && flowSpread >= 0.018
    && (bounds.right - bounds.left + 1) * STEP >= width * 0.38
    && (bounds.bottom - bounds.top + 1) * STEP >= height * 0.38;
  if (!ok) {
    const brightness = light / Math.max(1, lightCount);
    let reason = coverage >= 0.1 ? 'partial' : 'detail';
    if (brightness < 30) reason = 'dark';
    if (brightness > 237) reason = 'glare';
    return { ok, reason, score };
  }
  // Clarity is decided using the connected, periodic core above. Surrounding
  // real texture may be less regular and should still appear in the image.
  const nearby = new Uint8Array(mask.length);
  for (const i of region) {
    const col = i % columns, row = Math.floor(i / columns);
    for (let y = Math.max(0, row - 3); y <= Math.min(rows - 1, row + 3); y++) {
      for (let x = Math.max(0, col - 3); x <= Math.min(columns - 1, col + 3); x++) {
        if ((x - col) ** 2 + (y - row) ** 2 <= 10) nearby[y * columns + x] = 1;
      }
    }
  }
  for (let i = 0; i < mask.length; i++) {
    if (!nearby[i] || mask[i]) continue;
    const col = i % columns, row = Math.floor(i / columns);
    const x = (col + 0.5) * STEP, y = (row + 0.5) * STEP;
    if (((x - width / 2) / (width * 0.5)) ** 2 + ((y - height / 2) / (height * 0.5)) ** 2 > 1) continue;
    if (!tiles[i] && !hasLocalTexture(detail, width, height, x, y)) continue;
    mask[i] = 1;
    bounds.left = Math.min(bounds.left, col);
    bounds.right = Math.max(bounds.right, col);
    bounds.top = Math.min(bounds.top, row);
    bounds.bottom = Math.max(bounds.bottom, row);
  }
  const support = mask.slice();
  for (let y = 1; y < rows - 1; y++) {
    for (let x = 1; x < columns - 1; x++) {
      const i = y * columns + x;
      if (mask[i]) continue;
      let neighbours = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) neighbours += mask[i + dy * columns + dx];
      }
      if (neighbours >= 5) support[i] = 1;
    }
  }
  periods.sort((a, b) => a - b);
  return { ok, reason: 'ready', score, width, height, columns, rows, support, bounds,
    period: periods[Math.floor(periods.length / 2)] };
}

export function enhanceRidges(image, assessment) {
  if (!assessment.ok) throw new Error('A detailed fingerprint photograph is required.');
  const { width, height } = image;
  const { bounds, columns, rows, support } = assessment;
  const scaleX = width / assessment.width, scaleY = height / assessment.height;
  const radius = Math.max(4, Math.round(assessment.period * (scaleX + scaleY) / 2));
  const gray = smoothLuminance(image);
  const sum = summedArea(gray, width, height);
  const squares = summedArea(gray, width, height, true);
  const left = Math.max(0, Math.floor((bounds.left - 1) * STEP * scaleX));
  const top = Math.max(0, Math.floor((bounds.top - 1) * STEP * scaleY));
  const right = Math.min(width, Math.ceil((bounds.right + 2) * STEP * scaleX));
  const bottom = Math.min(height, Math.ceil((bounds.bottom + 2) * STEP * scaleY));
  const outWidth = right - left, outHeight = bottom - top;
  const tone = new Uint8ClampedArray(outWidth * outHeight);
  const opacity = new Uint8ClampedArray(tone.length);
  for (let y = top; y < bottom; y++) {
    const y0 = Math.max(0, y - radius), y1 = Math.min(height, y + radius + 1);
    for (let x = left; x < right; x++) {
      const gx = (x + 0.5) / (scaleX * STEP) - 0.5, gy = (y + 0.5) / (scaleY * STEP) - 0.5;
      const weight = sample(support, columns, rows, gx, gy);
      if (weight === 0) continue;
      const x0 = Math.max(0, x - radius), x1 = Math.min(width, x + radius + 1);
      const area = (y1 - y0) * (x1 - x0);
      const mean = rectangleSum(sum, width + 1, x0, y0, x1, y1) / area;
      const meanSquare = rectangleSum(squares, width + 1, x0, y0, x1, y1) / area;
      const deviation = Math.sqrt(Math.max(0, meanSquare - mean * mean));
      const dest = (y - top) * outWidth + x - left;
      tone[dest] = 137 + (gray[y * width + x] - mean) * 121 / Math.max(2.4, deviation);
      opacity[dest] = 255 * weight * clamp((deviation - 0.9) / 2.6, 0, 1);
    }
  }
  return { width: outWidth, height: outHeight, tone, opacity };
}

export function paintImpression(impression, inverted = false) {
  const { width, height, tone, opacity } = impression;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < tone.length; i++) {
    const ink = inverted ? tone[i] : 255 - tone[i];
    const value = 255 - ink * opacity[i] / 255;
    data[4 * i] = data[4 * i + 1] = data[4 * i + 2] = value;
    data[4 * i + 3] = 255;
  }
  return { width, height, data };
}
