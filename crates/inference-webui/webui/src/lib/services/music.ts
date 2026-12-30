import type { MusicCapabilities, MusicRequest, ScoreMode } from "./manager";

/** What a song is asked for with; a null number is the model's own. */
export interface MusicForm {
  style: string;
  lyrics: string;
  maxDuration: number | null;
  /** Null for another song each time. */
  seed: number | null;
  guidance: number | null;
  steps: number | null;
  /** Null for the model's own. */
  scoreMode: ScoreMode | null;
  /** The score last written, or the user's own. */
  score: string;
  /** Whether `score` is sung in place of one the model writes. */
  singScore: boolean;
}

export const emptyMusicForm = (): MusicForm => ({
  style: "",
  lyrics: "",
  maxDuration: null,
  seed: null,
  guidance: null,
  steps: null,
  scoreMode: null,
  score: "",
  singScore: false,
});

/** The score mode a request follows: the one chosen where the model has it, else the model's own. */
export const modeOf = (form: MusicForm, takes: MusicCapabilities): ScoreMode | undefined =>
  form.scoreMode && takes.score_modes.includes(form.scoreMode) ? form.scoreMode : takes.score_modes[0];

/** Whether the request sends the form's own score. */
export function singsOwn(form: MusicForm, takes: MusicCapabilities): boolean {
  const mode = modeOf(form, takes);
  return mode !== undefined && mode !== "off" && form.singScore;
}

/** Why a song can't be asked for yet; empty when it can. */
export function musicProblem(form: MusicForm, takes: MusicCapabilities): string {
  if (form.style.trim() === "") return "Describe a style first";
  if (!takes.empty_lyrics && form.lyrics.trim() === "") return `${takes.name} needs lyrics`;
  if (form.maxDuration != null && !(form.maxDuration > 0 && form.maxDuration <= takes.max_duration)) {
    return `The longest length is over 0 and at most ${takes.max_duration} seconds`;
  }
  if (form.seed != null && !(Number.isSafeInteger(form.seed) && form.seed >= 0)) return "The seed is a whole number from 0";
  if (form.steps != null && !(Number.isInteger(form.steps) && form.steps > 0)) return "The steps are a whole number from 1";
  if (singsOwn(form, takes) && form.score.trim() === "") return "There is no score to sing yet";
  return "";
}

/** The request without its model and seed: only what the model takes and the form sets. */
export function musicOptions(form: MusicForm, takes: MusicCapabilities): Omit<MusicRequest, "model" | "seed"> {
  const options: Omit<MusicRequest, "model" | "seed"> = { prompt: form.style.trim(), lyrics: form.lyrics };
  if (form.maxDuration != null) options.max_duration = form.maxDuration;
  if (form.guidance != null) options.guidance_scale = form.guidance;
  if (form.steps != null) options.steps = form.steps;
  const mode = modeOf(form, takes);
  if (mode && mode !== takes.score_modes[0]) options.score_mode = mode;
  if (singsOwn(form, takes)) options.score = form.score;
  return options;
}

/** A seed the page picks, since the server does not say which one it used. */
export const randomSeed = (): number => crypto.getRandomValues(new Uint32Array(1))[0];

export interface MusicLicense {
  text: string;
  links: { label: string; url: string }[];
}

/** What the weights' licenses ask of those who make songs with them, by the name a model's card gives. */
export const MUSIC_LICENSES: Record<string, MusicLicense> = {
  YuE2: {
    text:
      "The weights are CC BY-NC 4.0: no commercial use. The publisher adds a permission for individuals: personal users, " +
      "content creators and musicians acting for themselves may generate songs, and publish and sell them. Companies need " +
      "a license from the publisher, for a hosted service too.",
    links: [
      { label: "License", url: "https://huggingface.co/m-a-p/YuE2-3B/blob/main/LICENSE" },
      {
        label: "Permission for individuals",
        url: "https://github.com/multimodal-art-projection/YuE/blob/main/MODEL_LICENSE",
      },
    ],
  },
  "MiniMax-Music3": {
    text:
      "Songs put before the public must be clearly disclosed as machine-generated, and imitating a person needs that " +
      'person\'s consent. A commercial product or service that uses the model must display "MiniMax-Music3" prominently ' +
      "in its user interface, and one that lets others generate songs needs safeguards against misuse.",
    links: [
      { label: "License", url: "https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE" },
    ],
  },
};
