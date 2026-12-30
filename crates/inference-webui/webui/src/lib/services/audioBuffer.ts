import { apiRoot, authedFetch } from "./auth";

const BUFFERS = "v1/audio/buffers";
// the encoder that takes these hears a second at a time, so finer pieces only make more requests
const PIECE_SECONDS = 0.5;
const UNSUPPORTED = "audio_buffers_unsupported";

async function call(path: string, init?: RequestInit): Promise<{ id: string; url: string; duration: number }> {
  const response = await authedFetch(`${apiRoot()}${BUFFERS}${path}`, init);
  const body = await response.json();
  if (!response.ok) throw Object.assign(new Error(body?.error?.message ?? response.statusText), { code: body?.error?.code });
  return body;
}

/** A recording the model hears while it is made. It only saves time: most models want a clip whole, and get it so. */
export class AudioBuffer {
  private id = "";
  private waiting: Int16Array<ArrayBuffer>[] = [];
  private samples = 0;
  private sent = 0;
  private over = false;
  private sending: Promise<void>;

  constructor(
    private model: string,
    private rate: number,
  ) {
    this.sending = this.attempt(() => this.open());
  }

  private async open() {
    const body = JSON.stringify({ model: this.model, sample_rate: this.rate });
    this.id = (await call("", { method: "POST", headers: { "Content-Type": "application/json" }, body })).id;
  }

  private async attempt(step: () => Promise<void>) {
    try {
      await step();
    } catch (e) {
      if ((e as { code?: string }).code !== UNSUPPORTED) console.warn("The recording will be sent whole:", e);
      this.drop();
    }
  }

  push(pcm: Int16Array<ArrayBuffer>) {
    if (this.over) return;
    this.samples += pcm.length;
    this.waiting.push(pcm);
    if (this.samples - this.sent >= PIECE_SECONDS * this.rate) this.send();
  }

  private send() {
    this.sent = this.samples;
    this.sending = this.sending.then(() => this.attempt(() => this.append()));
  }

  private async append() {
    // a slow request leaves what came meanwhile to the one after it
    if (this.over || !this.waiting.length) return;
    const body = new Blob(this.waiting);
    this.waiting = [];
    await call(`/${this.id}/append`, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body });
  }

  /** What a request names the whole recording by, or null when the server does not have all of it. */
  async url(): Promise<string | null> {
    this.send();
    await this.sending;
    if (this.over || !this.samples) return null;
    try {
      const held = await call(`/${this.id}`);
      return Math.round(held.duration * this.rate) === this.samples ? held.url : null;
    } catch {
      // expired, or the server started again
      return null;
    }
  }

  drop() {
    if (!this.over) void this.sending.then(() => this.forget());
    this.over = true;
    this.waiting = [];
  }

  private async forget() {
    if (this.id) await call(`/${this.id}`, { method: "DELETE" }).catch(() => {});
  }
}
