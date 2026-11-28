export function clamp(value, lower, upper) {
  return Math.min(upper, Math.max(lower, Number.isFinite(value) ? value : lower));
}

export function sampleAt(position, fs, count) {
  return Math.min(count - 1, Math.max(0, Math.floor(position * fs)));
}

export function viewBounds(position, span, duration) {
  const width = clamp(span, 0.2, duration);
  const left = clamp(position - width / 2, 0, duration - width);
  return [left, left + width];
}

export class ReplayClock {
  constructor(duration = 10) {
    this.duration = duration;
    this.position = 0;
    this.speed = 1;
    this.playing = false;
    this.anchorPosition = 0;
    this.anchorTime = 0;
  }
  tick(now) {
    if (this.playing) {
      this.position = Math.max(this.position, clamp(this.anchorPosition + Math.max(0, now - this.anchorTime) * this.speed / 1000, 0, this.duration));
      if (this.position >= this.duration) this.playing = false;
    }
    return this.position;
  }
  seek(value, now) {
    this.position = clamp(value, 0, this.duration);
    this.anchorPosition = this.position;
    this.anchorTime = now;
    return this.position;
  }
  pause(now) {
    this.tick(now);
    this.playing = false;
  }
  play(now) {
    if (this.position >= this.duration) this.position = 0;
    this.anchorPosition = this.position;
    this.anchorTime = now;
    this.playing = true;
  }
  rate(value, now) {
    this.tick(now);
    this.speed = clamp(value, 0.25, 4);
    this.anchorPosition = this.position;
    this.anchorTime = now;
  }
}
