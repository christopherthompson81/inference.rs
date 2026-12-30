import type { SpeechCapabilities, SpeechRequest } from "./manager";

/** A clip of a voice to clone. */
export interface VoiceClip {
  /** What tells it from any other clip. */
  id: string;
  /** The file it came from, as it is shown. */
  name: string;
  /** Its name among a job's files. */
  file: string;
  /** Base64, as a request takes it; null until a kept clip is read back. */
  data: string | null;
  url: string;
}

/** How a whole reading is spoken. */
export interface SpeechSettings {
  /** "" for the model's own choice. */
  voice: string;
  speed: number;
  /** "" for the model's own choice. */
  language: string;
  instructions: string;
  /** Negative for another one each time. */
  seed: number;
  clip: VoiceClip | null;
  clipText: string;
}

export const RANDOM_SEED = -1;
const VOICE_SEPARATOR = ",";

export const defaultSettings = (): SpeechSettings => ({
  voice: "",
  speed: 1,
  language: "",
  instructions: "",
  seed: RANDOM_SEED,
  clip: null,
  clipText: "",
});

export const seedOf = (settings: SpeechSettings): number | undefined =>
  Number.isInteger(settings.seed) && settings.seed >= 0 ? settings.seed : undefined;

/** What a paragraph's audio depends on; for a voice and a speed alone, as readings kept before the rest have it. */
export function settingsKey(speech: string, settings: SpeechSettings): string {
  const { voice, speed, language, instructions, clip, clipText } = settings;
  const more = {
    language: language || undefined,
    instructions: instructions.trim() || undefined,
    seed: seedOf(settings),
    clip: clip?.id,
    clipText: (clip && clipText.trim()) || undefined,
  };
  const plain = [speech, voice.trim(), speed];
  return JSON.stringify(Object.values(more).some((value) => value !== undefined) ? [...plain, more] : plain);
}

const voicesOf = (voice: string) => voice.split(VOICE_SEPARATOR).map((name) => name.trim()).filter(Boolean);

/** Why the loaded model can't speak with these settings, or "" when it can. */
export function problem(settings: SpeechSettings, takes: SpeechCapabilities): string {
  const clip = takes.reference_audio !== "unused" && settings.clip !== null;
  const words = takes.reference_text !== "unused" && settings.clipText.trim() !== "";
  const instructions = settings.instructions.trim() !== "";
  if (takes.reference_audio === "required" && !clip) return "This model needs a clip of the voice to speak in";
  if (clip && takes.reference_text === "required" && !words) return "This model needs the words of the clip";
  if (takes.instructions === "required" && !instructions) return "This model needs instructions that describe the voice";
  if (!clip && takes.voice !== "unused") {
    if (takes.voice === "required" && !settings.voice.trim()) return "This model needs a voice";
    const unknown = voicesOf(settings.voice).find((name) => !takes.voices.includes(name));
    if (unknown) return `This model has no voice ${unknown}`;
  }
  if (settings.language && takes.languages.length > 1 && !takes.languages.includes(settings.language)) {
    return `This model does not speak ${settings.language}`;
  }
  return "";
}

/** The settings the model takes, as a request has them. */
export function requestOptions(
  settings: SpeechSettings,
  takes: SpeechCapabilities,
): Omit<SpeechRequest, "model" | "input"> {
  const clip = takes.reference_audio !== "unused" ? settings.clip : null;
  return {
    voice: (takes.voice !== "unused" && !clip && settings.voice.trim()) || undefined,
    speed: takes.speed ? settings.speed : undefined,
    language: (takes.languages.length > 1 && settings.language) || undefined,
    instructions: (takes.instructions !== "unused" && settings.instructions.trim()) || undefined,
    seed: takes.seed ? seedOf(settings) : undefined,
    reference_audio: clip?.data ?? undefined,
    reference_text: (clip && takes.reference_text !== "unused" && settings.clipText.trim()) || undefined,
  };
}

/** A name as it is shown: `beijing_dialect` as "Beijing dialect". */
export function label(name: string): string {
  const plain = name.replaceAll("_", " ");
  return plain.charAt(0).toUpperCase() + plain.slice(1);
}
