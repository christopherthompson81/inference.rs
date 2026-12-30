"""The engine with typed requests and responses, over the JSON engine (`Engine.json`)."""

import array
import json
from collections.abc import Sequence

from . import types
from ._callbacks import HostCallbacks, HostRegistration, HostTool
from ._codec import from_data, from_json, to_json
from ._engine import DeviceLease, JsonEngine, MediaAttachment, SkillFile, Stream, TranscriptionSession
from ._owned import Blob


def _named(schema: dict):
    """Reads a stream event's data by its name; events the schema does not describe stay as parsed JSON."""
    return lambda name, data: from_data(schema[name], data) if name in schema else data


CHAT_EVENTS = _named({"chunk": types.ChatCompletionChunkResponse})
COMPLETION_EVENTS = _named({"chunk": types.CompletionChunkResponse})
MUSIC_EVENTS = _named({"done": types.MusicWithDetails})


def _parsed(stream: Stream, parse) -> Stream:
    stream.parse = parse
    return stream


class Engine:
    """A loaded model serving typed requests; each takes a class from `inference_rs.types` or its JSON string.

    Responses come back as those classes, with anything the schema leaves open as parsed JSON. Failures raise
    InferenceError with the protocol's error JSON. Calls block and release the GIL, so several threads may share an
    engine. Close it, or use `with`. `json` serves the same operations as JSON strings.
    """

    def __init__(self, spec: types.EngineSpec | dict | str, callbacks: HostCallbacks | None = None):
        """`spec` is what to load and how to run it: an EngineSpec, or its JSON as a dict or string."""
        self.json = JsonEngine(to_json(spec), callbacks)

    abi_version = staticmethod(JsonEngine.abi_version)
    build_version = staticmethod(JsonEngine.build_version)
    init_logging = staticmethod(JsonEngine.init_logging)

    def close(self):
        self.json.close()

    def for_owner(self, owner: str) -> "Engine":
        """The same engine acting for `owner`; see `JsonEngine.for_owner`."""
        scoped = Engine.__new__(Engine)
        scoped.json = self.json.for_owner(owner)
        return scoped

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def chat(
        self,
        request: types.ChatCompletionRequest | str,
        media: Sequence[MediaAttachment] = (),
    ) -> types.ChatCompletionResponse:
        return from_json(types.ChatCompletionResponse, self.json.chat(to_json(request), media))

    def chat_stream(
        self,
        request: types.ChatCompletionRequest | str,
        media: Sequence[MediaAttachment] = (),
    ) -> Stream:
        """Events named `chunk` carry a ChatCompletionChunkResponse."""
        return _parsed(self.json.chat_stream(to_json(request), media), CHAT_EVENTS)

    def completion(self, request: types.CompletionRequest | str) -> types.CompletionResponse:
        return from_json(types.CompletionResponse, self.json.completion(to_json(request)))

    def completion_stream(self, request: types.CompletionRequest | str) -> Stream:
        """Events named `chunk` carry a CompletionChunkResponse."""
        return _parsed(self.json.completion_stream(to_json(request)), COMPLETION_EVENTS)

    def embeddings(self, request: types.EmbeddingRequest | str) -> types.EmbeddingResponse:
        return from_json(types.EmbeddingResponse, self.json.embeddings(to_json(request)))

    def rerank(self, request: types.RerankRequest | str) -> types.RerankResponse:
        return from_json(types.RerankResponse, self.json.rerank(to_json(request)))

    def decide(self, request: types.DecisionRequest | str) -> types.DecisionResponse:
        return from_json(types.DecisionResponse, self.json.decide(to_json(request)))

    def re_isq(self, ggml_type: str, model: str | None = None) -> types.ReIsqResponse:
        """Requantizes a model that loaded with ISQ; answers once it is requantized."""
        request = json.dumps({"ggml_type": ggml_type, "model": model})
        return from_json(types.ReIsqResponse, self.json.re_isq(request))

    def calibration_start(self, model: str | None = None) -> types.CalibrationStatus:
        """Starts collecting activation statistics from the requests the engine serves."""
        request = json.dumps({"model": model})
        return from_json(types.CalibrationStatus, self.json.calibration_start(request))

    def calibration_status(self, model: str | None = None) -> types.CalibrationStatus:
        request = json.dumps({"model": model})
        return from_json(types.CalibrationStatus, self.json.calibration_status(request))

    def cache_stats(self) -> types.CacheStats:
        return from_json(types.CacheStats, self.json.cache_stats())

    def speculative_stats(self) -> types.SpeculativeStats:
        return from_json(types.SpeculativeStats, self.json.speculative_stats())

    def calibration_apply(self, save_cimatrix: str | None = None, model: str | None = None) -> types.CalibrationStatus:
        """Requantizes from the collected statistics; returns the status as it stood before."""
        request = {"model": model, "save_cimatrix": None if save_cimatrix is None else str(save_cimatrix)}
        return from_json(types.CalibrationStatus, self.json.calibration_apply(json.dumps(request)))

    def list_sessions(self) -> types.SessionList:
        return from_json(types.SessionList, self.json.list_sessions())

    def get_session(self, session_id: str) -> types.SerializedSession:
        return from_json(types.SerializedSession, self.json.get_session(session_id))

    def put_session(self, session_id: str, session: types.SerializedSession | str) -> types.SessionStored:
        """Imports a session under `session_id`, replacing any session there."""
        return from_json(types.SessionStored, self.json.put_session(session_id, to_json(session)))

    def fork_session(self, session_id: str, num_turns: int) -> types.SessionStored:
        """Branches a session into a new one, named by the engine, holding its first `num_turns` turns."""
        request = types.SessionForkRequest(num_turns=num_turns)
        return from_json(types.SessionStored, self.json.fork_session(session_id, to_json(request)))

    def delete_session(self, session_id: str) -> types.SessionDeleted:
        return from_json(types.SessionDeleted, self.json.delete_session(session_id))

    def prompt_logits(
        self,
        prompt: str | list[int],
        output: str = "logprobs",
        model: str | None = None,
        audio: Sequence[str] = (),
    ) -> tuple[types.PromptLogits, array.array | None]:
        """Each prompt token's log-probability, and with ``output="logits"`` the row-major logits. ``audio`` holds
        the clips (``data:`` URLs) for the prompt's audio placeholders, in order."""
        request = {"prompt": prompt, "output": output, "model": model, "audio": list(audio)}
        scores, logits = self.json.prompt_logits(json.dumps(request))
        return from_json(types.PromptLogits, scores), logits

    def register_logits_processor(self, name: str, processor) -> HostRegistration:
        """See `JsonEngine.register_logits_processor`."""
        return self.json.register_logits_processor(name, processor)

    def register_tool(self, tool: HostTool) -> HostRegistration:
        """See `JsonEngine.register_tool`."""
        return self.json.register_tool(tool)

    def tokenize(self, text: str, add_special_tokens: bool = True, model: str | None = None) -> list[int]:
        request = {"text": text, "add_special_tokens": add_special_tokens, "model": model}
        return from_json(types.TokenizeResponse, self.json.tokenize(json.dumps(request))).tokens

    def tokenize_chat(self, request: types.ChatCompletionRequest | str) -> list[int]:
        """The prompt tokens a chat request renders to, with its tools, reasoning controls and the chat template."""
        return from_json(types.TokenizeResponse, self.json.tokenize_chat(to_json(request))).tokens

    def detokenize(self, tokens: Sequence[int], skip_special_tokens: bool = True, model: str | None = None) -> str:
        request = {"tokens": list(tokens), "skip_special_tokens": skip_special_tokens, "model": model}
        return from_json(types.DetokenizeResponse, self.json.detokenize(json.dumps(request))).text

    def list_models(self) -> types.ModelObjects:
        return from_json(types.ModelObjects, self.json.list_models())

    def add_model(self, spec: types.ModelSpec | str) -> types.ModelStatusResponse:
        """Loads another model into the running engine with the runtime settings it was loaded with."""
        return from_json(types.ModelStatusResponse, self.json.add_model(to_json(spec)))

    def remove_model(self, model_id: str) -> types.ModelRemoved:
        return from_json(types.ModelRemoved, self.json.remove_model(_model(model_id)))

    def set_default_model(self, model_id: str) -> types.DefaultModel:
        return from_json(types.DefaultModel, self.json.set_default_model(_model(model_id)))

    def add_model_alias(self, alias: str, model_id: str) -> types.ModelAlias:
        request = types.ModelAlias(alias=alias, model_id=model_id)
        return from_json(types.ModelAlias, self.json.add_model_alias(to_json(request)))

    def model_served(self, model_id: str) -> bool:
        """Whether a request naming `model_id` would be routed, adapter aliases included."""
        return from_json(types.ModelServed, self.json.model_served(_model(model_id))).served

    def list_mcp_tools(self) -> types.McpToolList:
        return from_json(types.McpToolList, self.json.list_mcp_tools())

    def unload_model(self, model_id: str) -> types.ModelStatusResponse:
        return from_json(types.ModelStatusResponse, self.json.unload_model(_model(model_id)))

    def reload_model(self, model_id: str) -> types.ModelStatusResponse:
        return from_json(types.ModelStatusResponse, self.json.reload_model(_model(model_id)))

    def model_status(self, model_id: str) -> types.ModelStatusResponse:
        return from_json(types.ModelStatusResponse, self.json.model_status(_model(model_id)))

    def list_lora_adapters(self, model: str | None = None) -> types.LoraAdapterListResponse:
        request = json.dumps({} if model is None else {"model": model})
        return from_json(types.LoraAdapterListResponse, self.json.list_lora_adapters(request))

    def load_lora_adapter(self, request: types.LoadLoraAdapterRequest | str) -> types.LoraAdapterObject:
        return from_json(types.LoraAdapterObject, self.json.load_lora_adapter(to_json(request)))

    def unload_lora_adapter(self, request: types.UnloadLoraAdapterRequest | str) -> types.LoraAdapterObject:
        return from_json(types.LoraAdapterObject, self.json.unload_lora_adapter(to_json(request)))

    def control_vectors(self, model: str | None = None) -> types.ControlVectorsResponse:
        request = json.dumps({} if model is None else {"model": model})
        return from_json(types.ControlVectorsResponse, self.json.control_vectors(request))

    def set_control_vectors(self, request: types.SetControlVectorsRequest | str) -> types.ControlVectorsResponse:
        return from_json(types.ControlVectorsResponse, self.json.set_control_vectors(to_json(request)))

    def image_generation(self, request: types.ImageGenerationRequest | str) -> types.ImageGenerationResponse:
        return from_json(types.ImageGenerationResponse, self.json.image_generation(to_json(request)))

    def image_edit(
        self,
        request: types.ImageEditRequest | str,
        media: Sequence[MediaAttachment] = (),
    ) -> types.ImageGenerationResponse:
        return from_json(types.ImageGenerationResponse, self.json.image_edit(to_json(request), media))

    def speech_generation(self, request: types.SpeechGenerationRequest | str) -> Blob:
        """The audio; its MIME type carries the sample rate and channel count."""
        return self.json.speech_generation(to_json(request))

    def music_generation(self, request: types.MusicGenerationRequest | str) -> Blob:
        """A song; its MIME type carries the sample rate and channel count, or names JSON (`details`)."""
        return self.json.music_generation(to_json(request))

    def music_generation_stream(self, request: types.MusicGenerationRequest | str) -> Stream:
        """A song as a stream, which `cancel` stops part way.

        Events are `progress` (a dict: `stage` `writing` with `seconds_written`, then `rendering` with `done` and `total`)
        and last `done` (a MusicWithDetails), `canceled` or `error`.
        """
        return _parsed(self.json.music_generation_stream(to_json(request)), MUSIC_EVENTS)

    def transcription(self, audio: bytes, request: types.TranscriptionRequest | str = "{}") -> Blob:
        """The transcript of encoded audio, in the request's response_format (the blob's MIME type names it)."""
        return self.json.transcription(to_json(request), audio)

    def device_snapshots(self, devices: list[int] | None = None) -> dict:
        """What each CUDA device (every visible one by default) holds now, as parsed JSON."""
        return json.loads(self.json.device_snapshots(json.dumps({"devices": devices})))

    def device_place(self, need, devices: list[int] | None = None, displace: str = "busy") -> dict:
        """Where work needing `need` ("device", or {"bytes": n}) would go now, as parsed JSON."""
        request = {"devices": devices, "need": need, "displace": displace}
        return json.loads(self.json.device_place(json.dumps(request)))

    def device_lease(
        self,
        device: int,
        holder: str,
        unload: list[str] | None = None,
        drain_timeout_secs: int | None = None,
    ) -> DeviceLease:
        """Holds CUDA device `device` for `holder`, unloading its models (or `unload`) as they go quiet."""
        request = {"device": device, "holder": holder, "unload": unload, "drain_timeout_secs": drain_timeout_secs}
        return self.json.device_lease(json.dumps(request))

    def transcription_session(
        self, request: types.TranscriptionSessionRequest | str = "{}"
    ) -> TranscriptionSession:
        """A streamed transcription of 16-bit mono PCM pushed as it arrives, on a cache-aware streaming model."""
        return self.json.transcription_session(to_json(request))

    def open_audio_buffer(self, request: types.AudioBufferRequest | str = "{}") -> types.AudioBufferObject:
        """A clip to push while it is recorded; a chat request names its url in an audio_url part."""
        return from_json(types.AudioBufferObject, self.json.open_audio_buffer(to_json(request)))

    def push_audio_buffer(self, buffer_id: str, audio: bytes) -> types.AudioBufferObject:
        """Little-endian 16-bit mono PCM at the buffer's sample_rate; the buffer, once it is encoded."""
        return from_json(types.AudioBufferObject, self.json.push_audio_buffer(buffer_id, audio))

    def get_audio_buffer(self, buffer_id: str) -> types.AudioBufferObject:
        return from_json(types.AudioBufferObject, self.json.get_audio_buffer(buffer_id))

    def delete_audio_buffer(self, buffer_id: str) -> types.AudioBufferDeleted:
        return from_json(types.AudioBufferDeleted, self.json.delete_audio_buffer(buffer_id))

    def diarization(self, audio: bytes, request: types.DiarizationRequest | str = "{}") -> Blob:
        """Who speaks when in encoded audio, in the request's response_format (the blob's MIME type names it)."""
        return self.json.diarization(to_json(request), audio)

    def voice_activity(
        self, audio: bytes, request: types.VoiceActivityRequest | str = "{}"
    ) -> types.VoiceActivityResponse:
        """The speech segments of encoded audio; unset request fields keep the reference defaults."""
        return from_json(types.VoiceActivityResponse, self.json.voice_activity(to_json(request), audio))

    def language_id(self, audio: bytes, request: types.LanguageIdRequest | str = "{}") -> types.LanguageIdResponse:
        """The likeliest spoken languages of encoded audio (five unless the request's top_k says otherwise)."""
        return from_json(types.LanguageIdResponse, self.json.language_id(to_json(request), audio))

    def resolve_approval(
        self, approval_id: str, decision: types.ApprovalDecisionRequest | str
    ) -> types.ApprovalDecisionResponse:
        return from_json(
            types.ApprovalDecisionResponse,
            self.json.resolve_approval(approval_id, to_json(decision)),
        )

    def upload_file(self, data: bytes, filename: str, purpose: str, mime_type: str | None = None) -> types.FileMetadata:
        return from_json(
            types.FileMetadata,
            self.json.upload_file(data, filename, purpose, mime_type),
        )

    def list_files(self) -> types.FileListObject:
        return from_json(types.FileListObject, self.json.list_files())

    def get_file(self, file_id: str) -> types.FileMetadata:
        return from_json(types.FileMetadata, self.json.get_file(file_id))

    def delete_file(self, file_id: str) -> types.FileDeleted:
        return from_json(types.FileDeleted, self.json.delete_file(file_id))

    def file_content(self, file_id: str) -> Blob:
        return self.json.file_content(file_id)

    def list_container_files(self, container_id: str) -> types.ContainerFileListObject:
        return from_json(types.ContainerFileListObject, self.json.list_container_files(container_id))

    def get_container_file(self, container_id: str, file_id: str) -> types.ContainerFileMetadata:
        return from_json(types.ContainerFileMetadata, self.json.get_container_file(container_id, file_id))

    def container_file_content(self, container_id: str, file_id: str) -> Blob:
        return self.json.container_file_content(container_id, file_id)

    def upload_skill(self, files: Sequence[SkillFile]) -> types.SkillObject:
        return from_json(types.SkillObject, self.json.upload_skill(files))

    def upload_skill_version(self, skill_id: str, files: Sequence[SkillFile]) -> types.SkillVersionObject:
        return from_json(types.SkillVersionObject, self.json.upload_skill_version(skill_id, files))

    def list_skills(self) -> types.SkillListObject:
        return from_json(types.SkillListObject, self.json.list_skills())

    def list_skill_versions(self, skill_id: str) -> types.AnthropicSkillVersionListObject:
        return from_json(
            types.AnthropicSkillVersionListObject,
            self.json.list_skill_versions(skill_id),
        )


def _model(model_id: str) -> str:
    return to_json(types.ModelOperationRequest(model_id=model_id))
