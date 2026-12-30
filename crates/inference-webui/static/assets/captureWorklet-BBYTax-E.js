const CHUNK_SECONDS = 0.1;

// mixes its input to mono and posts it in chunks; "stop" posts what is left, then null
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunk = new Float32Array(Math.round(sampleRate * CHUNK_SECONDS));
    this.filled = 0;
    this.live = true;
    this.port.onmessage = () => {
      if (this.filled) this.port.postMessage(this.chunk.slice(0, this.filled));
      this.port.postMessage(null);
      this.live = false;
    };
  }

  process([channels]) {
    if (!this.live) return false;
    const frames = channels[0]?.length ?? 0;
    for (let i = 0; i < frames; i++) {
      let sum = 0;
      for (const channel of channels) sum += channel[i];
      this.chunk[this.filled++] = sum / channels.length;
      if (this.filled === this.chunk.length) {
        this.port.postMessage(this.chunk.slice());
        this.filled = 0;
      }
    }
    return true;
  }
}

registerProcessor("capture", Capture);
