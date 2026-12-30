import { apiRoot } from "./auth";

// how long the last words may take once the recording has stopped; the whole recording is transcribed after anyway
const FINISH_TIMEOUT_MS = 15_000;

interface ServerEvent {
  type: string;
  delta?: string;
  transcript?: string;
  error?: { message?: string };
}

export interface LiveOptions {
  model: string;
  /** Samples a second of what `push` is given. */
  rate: number;
  language?: string;
  /** All the text so far. */
  onText: (text: string) => void;
  /** Why no more text will come; what came before it stands. */
  onFailure: (reason: string) => void;
}

function base64(pcm: Int16Array<ArrayBuffer>): string {
  return btoa(String.fromCharCode(...new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)));
}

/** Speech transcribed as it arrives, over the server's Realtime WebSocket. */
export class LiveTranscription {
  private socket: WebSocket;
  // what to send once the socket opens
  private waiting: string[] | null = [];
  private text = "";
  private over = false;
  private finished: () => void = () => {};

  constructor(private options: LiveOptions) {
    const url = new URL(`${apiRoot()}v1/realtime`, location.href);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    url.search = new URLSearchParams({ intent: "transcription", model: options.model }).toString();
    this.socket = new WebSocket(url);
    this.socket.onopen = () => {
      for (const event of this.waiting ?? []) this.socket.send(event);
      this.waiting = null;
    };
    this.socket.onmessage = ({ data }) => this.hear(JSON.parse(data));
    this.socket.onclose = () => this.fail("the server closed the connection");
    this.send({
      type: "session.update",
      session: {
        type: "transcription",
        audio: {
          input: {
            format: { type: "audio/pcm", rate: options.rate },
            transcription: { model: options.model, language: options.language },
            turn_detection: null,
          },
        },
      },
    });
  }

  private send(event: object) {
    const text = JSON.stringify(event);
    if (this.waiting) this.waiting.push(text);
    else this.socket.send(text);
  }

  private hear(event: ServerEvent) {
    if (this.over) return;
    if (event.type.endsWith("input_audio_transcription.delta")) {
      // a space may end one delta and begin the next
      this.text = (this.text + (event.delta ?? "")).replace(/ {2,}/g, " ");
      this.options.onText(this.text);
    } else if (event.type.endsWith("input_audio_transcription.completed")) {
      this.text = event.transcript?.replace(/ {2,}/g, " ") || this.text;
      this.options.onText(this.text);
      this.close();
    } else if (event.type === "error" || event.type.endsWith("input_audio_transcription.failed")) {
      this.fail(event.error?.message ?? "the server gave no reason");
    }
  }

  private fail(reason: string) {
    if (this.over) return;
    this.close();
    this.options.onFailure(reason);
  }

  push(pcm: Int16Array<ArrayBuffer>) {
    if (!this.over) this.send({ type: "input_audio_buffer.append", audio: base64(pcm) });
  }

  /** Ends the speech and gives its text, the last words included when they come in time. */
  async finish(): Promise<string> {
    if (!this.over) {
      this.send({ type: "input_audio_buffer.commit" });
      const timer = setTimeout(() => this.close(), FINISH_TIMEOUT_MS);
      await new Promise<void>((resolve) => (this.finished = resolve));
      clearTimeout(timer);
    }
    return this.text.trim();
  }

  close() {
    this.over = true;
    this.socket.close();
    this.finished();
  }
}
