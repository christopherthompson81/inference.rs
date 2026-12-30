import * as api from "../services/api";
import type { AudioBuffer } from "../services/audioBuffer";

interface AttachedAudio {
  name: string;
  /** Its `uploads/...` URL, so chat history keeps no copy. */
  url: string;
  /** The same recording as the model heard it. */
  buffer?: AudioBuffer;
}

/** The audio of the message being written, which outlives the chat tab: a recording has no other copy. */
class ChatAudio {
  attached = $state.raw<AttachedAudio[]>([]);
  saving = $state(false);
  /** A recording that could not be uploaded. */
  unsaved = $state.raw<{ file: File; buffer?: AudioBuffer; why: string } | null>(null);

  async attach(file: File) {
    const { url } = await api.uploadAudio(file);
    this.attached = [...this.attached, { name: file.name, url }];
  }

  /** Whether the recording is kept and attached. */
  async keep(file: File, buffer?: AudioBuffer): Promise<boolean> {
    this.saving = true;
    this.unsaved = null;
    try {
      const { url } = await api.uploadAudio(file);
      this.attached = [...this.attached, { name: file.name, url, buffer }];
      return true;
    } catch (e) {
      this.unsaved = { file, buffer, why: e instanceof Error ? e.message : String(e) };
      return false;
    } finally {
      this.saving = false;
    }
  }

  discard() {
    this.unsaved?.buffer?.drop();
    this.unsaved = null;
  }

  remove(index: number) {
    this.attached[index].buffer?.drop();
    this.attached = this.attached.filter((_, i) => i !== index);
  }

  take(): AttachedAudio[] {
    const taken = this.attached;
    this.attached = [];
    return taken;
  }
}

export const chatAudio = new ChatAudio();
