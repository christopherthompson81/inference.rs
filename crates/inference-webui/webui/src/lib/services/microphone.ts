import workletUrl from "./captureWorklet.js?url&no-inline";
import { pcm16, pcmWav } from "./wav";

// the worklet answers within one audio block; a context the browser has shut down never does
const STOP_TIMEOUT_MS = 500;

export interface CaptureOptions {
  /** Samples a second to ask for; `Microphone.rate` is what the browser gives. */
  rate: number;
  /** Leaves out the browser's echo cancelling, noise suppression and gain, which change how a voice sounds. */
  unprocessed?: boolean;
  onChunk?: (pcm: Int16Array<ArrayBuffer>) => void;
  /** The microphone went away by itself, as when it is unplugged or its permission is taken back. */
  onLost?: () => void;
}

/** Why this page can never have the microphone; empty when it can ask for it. */
export function microphoneBlocked(): string {
  if (!window.isSecureContext)
    return `Browsers allow the microphone only on https pages and at localhost, and this page is ${location.origin}. Open it at localhost, or put https in front of the server.`;
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) return "This browser cannot record from a microphone.";
  return "";
}

function refusal(error: unknown): Error {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError")
    return new Error("The browser refused the microphone. Allow it in this site's permissions, then record again.");
  if (name === "NotFoundError") return new Error("No microphone was found.");
  if (name === "NotReadableError") return new Error("The microphone could not be opened; another program may be using it.");
  return error instanceof Error ? error : new Error(String(error));
}

/** A recording being made from the microphone, as 16-bit mono samples. */
export class Microphone {
  /** Of the last chunk's loudest sample, 0 to 1. */
  level = 0;
  /** Samples recorded so far. */
  samples = 0;
  private chunks: Int16Array<ArrayBuffer>[] = [];
  private ended: () => void = () => {};

  private constructor(
    private stream: MediaStream,
    private context: AudioContext,
    private node: AudioWorkletNode,
    private options: CaptureOptions,
  ) {
    node.port.onmessage = ({ data }: MessageEvent<Float32Array | null>) => {
      if (data) this.take(data);
      else this.ended();
    };
    stream.getAudioTracks()[0].onended = () => options.onLost?.();
  }

  static async open(options: CaptureOptions): Promise<Microphone> {
    const blocked = microphoneBlocked();
    if (blocked) throw new Error(blocked);
    const processing = !options.unprocessed;
    const audio = { channelCount: 1, echoCancellation: processing, noiseSuppression: processing, autoGainControl: processing };
    const stream = await navigator.mediaDevices.getUserMedia({ audio }).catch((e) => Promise.reject(refusal(e)));
    let context = new AudioContext({ sampleRate: options.rate });
    try {
      let source: MediaStreamAudioSourceNode;
      try {
        source = context.createMediaStreamSource(stream);
      } catch {
        // Firefox takes a microphone only at its own rate
        void context.close();
        context = new AudioContext();
        source = context.createMediaStreamSource(stream);
      }
      await context.audioWorklet.addModule(workletUrl);
      const node = new AudioWorkletNode(context, "capture", { numberOfOutputs: 0 });
      const microphone = new Microphone(stream, context, node, options);
      source.connect(node);
      await context.resume();
      return microphone;
    } catch (e) {
      stream.getTracks().forEach((track) => track.stop());
      void context.close();
      throw e;
    }
  }

  get rate(): number {
    return this.context.sampleRate;
  }

  private take(samples: Float32Array) {
    const pcm = pcm16(samples);
    this.level = samples.reduce((peak, sample) => Math.max(peak, Math.abs(sample)), 0);
    this.samples += pcm.length;
    this.chunks.push(pcm);
    this.options.onChunk?.(pcm);
  }

  /** Lets go of the microphone; the recording as a WAV, or null when it holds no sound. */
  async stop(): Promise<Blob | null> {
    await new Promise<void>((resolve) => {
      this.ended = resolve;
      setTimeout(resolve, STOP_TIMEOUT_MS);
      this.node.port.postMessage("stop");
    });
    this.close();
    return this.samples ? pcmWav(this.chunks, this.rate) : null;
  }

  /** Lets go of the microphone and drops the recording. */
  close() {
    this.node.port.onmessage = null;
    this.stream.getTracks().forEach((track) => ((track.onended = null), track.stop()));
    if (this.context.state !== "closed") void this.context.close();
  }
}
