import { pcmWav } from "./wav";

/** Samples a second of a spoken reply's audio. */
const REPLY_RATE = 24_000;
// what the first part waits, so that one arriving a little late leaves no gap
const LEAD_SECONDS = 0.15;
const SAMPLE_SCALE = 1 / 0x8000;

/** Plays a spoken reply while its audio streams in, and holds it to be kept. */
export class ReplyPlayer {
  /** Whether audio is sounding or waiting to. */
  playing = $state(false);
  private parts: Int16Array<ArrayBuffer>[] = [];
  private context: AudioContext | null = null;
  private last: AudioBufferSourceNode | null = null;
  // when the audio scheduled so far ends, on the context's clock
  private end = 0;
  private silenced = false;

  /** Adds base64 of headerless 16-bit samples. */
  push(data: string) {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const pcm = new Int16Array(bytes.buffer);
    this.parts.push(pcm);
    if (!this.silenced && pcm.length) this.schedule(pcm);
  }

  private schedule(pcm: Int16Array<ArrayBuffer>) {
    const context = (this.context ??= new AudioContext({ sampleRate: REPLY_RATE }));
    const buffer = context.createBuffer(1, pcm.length, REPLY_RATE);
    buffer.copyToChannel(
      Float32Array.from(pcm, (sample) => sample * SAMPLE_SCALE),
      0,
    );
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    source.onended = () => {
      if (source === this.last) this.playing = false;
    };
    if (this.end <= context.currentTime) this.end = context.currentTime + LEAD_SECONDS;
    source.start(this.end);
    this.end += buffer.duration;
    this.last = source;
    this.playing = true;
  }

  /** Falls silent for good; the audio is still collected. */
  silence() {
    this.silenced = true;
    this.playing = false;
    this.last = null;
    void this.context?.close();
    this.context = null;
  }

  /** The audio so far as a WAV; null when there is none. */
  recording(): Blob | null {
    return this.parts.length ? pcmWav(this.parts, REPLY_RATE) : null;
  }
}
