import type { UiModelInfo, Capabilities } from "../types";

class ModelStore {
  models = $state<UiModelInfo[]>([]);
  selectedModel = $state<string | null>(null);
  capabilities = $state<Capabilities>({
    search_enabled: false,
    code_execution_enabled: false,
    shell_enabled: false,
    tool_dispatch_url: null,
  });

  selectModel(name: string) {
    this.selectedModel = name;
  }

  // looked up each time: another model loaded into a slot takes the same name
  private get selected(): UiModelInfo | undefined {
    return this.models.find((m) => m.name === this.selectedModel);
  }

  get selectedInputModalities(): string[] {
    return this.selected?.input_modalities ?? [];
  }

  get isMultimodal(): boolean {
    return this.selected?.kind === "multimodal";
  }

  /** Whether the model can speak its replies. */
  get speaks(): boolean {
    return this.selected?.output_modalities?.includes("audio") ?? false;
  }
}

export const modelStore = new ModelStore();
