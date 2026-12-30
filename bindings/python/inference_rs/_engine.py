import array
import ctypes
import json
import threading
import weakref
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from . import _callbacks, _native
from ._errors import check
from ._handle import Handle, Lease, bytes_arg, c_string_arg, text_arg, timeout_ms
from ._native import lib
from ._owned import Blob, take_blob, take_string


@dataclass(frozen=True)
class MediaAttachment:
    """A buffer a request names by position: an image, audio or video URL of media://0 is the first."""

    data: bytes
    mime_type: str | None = None


@dataclass(frozen=True)
class SkillFile:
    """One file of a skill upload: its path within the skill (SKILL.md, scripts/run.py) and bytes."""

    path: str
    data: bytes


@dataclass(frozen=True)
class StreamEvent:
    """A stream event by protocol name; a failed request ends with an `error` event holding the error JSON."""

    name: str
    data: object


class Stream:
    """A streaming request's events; close it, or use `with`, to abandon it. An open stream keeps its engine."""

    def __init__(self, engine: Handle | None, pointer):
        def free(stream):
            lib.inference_stream_free(stream)
            if engine is not None:
                engine.release()

        self._stream = Handle(pointer, free)
        self._finalizer = weakref.finalize(self, self._stream.close)
        self.done = False
        # Reads an event's data; the typed engine sets it to parse into the protocol's classes.
        self.parse = lambda name, data: data

    def next(self, timeout: float | None = None) -> StreamEvent | None:
        """The next event within `timeout` seconds; None on a timeout, or at the end (then `done` is True)."""
        if self.done:
            return None
        wait = timeout_ms(timeout)
        event = ctypes.c_void_p()
        done = ctypes.c_int32()
        with Lease(self._stream) as stream:
            check(
                lib.inference_stream_next(stream, wait, ctypes.byref(event), ctypes.byref(done)),
                "inference_stream_next",
            )
        if done.value:
            self.done = True
            return None
        if not event.value:
            return None
        envelope = json.loads(take_string(event))
        return StreamEvent(envelope["event"], self.parse(envelope["event"], envelope["data"]))

    def cancel(self):
        """Asks the request to stop; keep reading for its final event, which carries usage. Safe from any thread."""
        with Lease(self._stream) as stream:
            check(lib.inference_stream_cancel(stream), "inference_stream_cancel")

    def __iter__(self) -> Iterator[StreamEvent]:
        while (event := self.next()) is not None:
            yield event

    def close(self):
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TranscriptionSession:
    """A streamed transcription: push 16-bit mono PCM as it arrives, then finish; close (or `with`) abandons it."""

    def __init__(self, engine: Handle, pointer):
        def free(session):
            lib.inference_transcription_session_free(session)
            engine.release()

        self._session = Handle(pointer, free)
        self._finalizer = weakref.finalize(self, self._session.close)
        # the native session takes one call at a time; an audio thread and a caller may share it
        self._lock = threading.Lock()

    def push(self, audio: bytes) -> str:
        """Little-endian 16-bit mono PCM at the session's rate; the text it adds, often none for a short piece."""
        data = bytes_arg(audio)
        response = ctypes.c_void_p()
        with self._lock, Lease(self._session) as session:
            check(
                lib.inference_transcription_session_push(session, data, len(data), ctypes.byref(response)),
                "inference_transcription_session_push",
            )
        return json.loads(take_string(response))["delta"]

    def finish(self) -> tuple[str, Blob]:
        """The text the last audio adds, and the whole transcript in the session's response_format."""
        delta = ctypes.c_void_p()
        blob = ctypes.c_void_p()
        with self._lock, Lease(self._session) as session:
            check(
                lib.inference_transcription_session_finish(session, ctypes.byref(delta), ctypes.byref(blob)),
                "inference_transcription_session_finish",
            )
        return json.loads(take_string(delta))["delta"], take_blob(blob)

    def close(self):
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class DeviceLease:
    """A CUDA device held for GPU work of the caller's own; close (or `with`) releases it."""

    def __init__(self, pointer):
        self._lease = Handle(pointer, lib.inference_device_lease_free)
        self._finalizer = weakref.finalize(self, self._lease.close)

    def close(self):
        self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Buffers:
    """Keeps the bytes and strings an array of native structs points at alive for one call."""

    def __init__(self):
        self._keep = []

    def bytes(self, data):
        # The bytes object itself stays alive here, so its buffer is passed without a copy.
        data = bytes_arg(data)
        pointer = ctypes.c_char_p(data)
        self._keep.append((data, pointer))
        return ctypes.cast(pointer, ctypes.c_void_p)

    def text(self, value, name: str):
        encoded = c_string_arg(value, name)
        self._keep.append(encoded)
        return encoded


class JsonEngine:
    """A loaded model serving JSON strings, as the HTTP server takes and returns them; see `Engine` for classes.

    Calls block and release the GIL, so several threads may share an engine. Close it, or use `with`. A host
    callback must not hold the last reference to its engine, which would then be freed on the engine's own thread.
    """

    def __init__(self, spec_json: str, callbacks: _callbacks.HostCallbacks | None = None):
        spec = text_arg(spec_json)
        engine = ctypes.c_void_p()
        if callbacks is None:
            check(
                lib.inference_engine_load(spec, len(spec), ctypes.byref(engine)),
                "inference_engine_load",
            )
            self._handle = Handle(engine.value, lib.inference_engine_free)
            self._finalizer = weakref.finalize(self, self._handle.close)
            return
        registration = _callbacks.Registration(callbacks)
        try:
            check(
                lib.inference_engine_load_with_callbacks(
                    spec,
                    len(spec),
                    ctypes.byref(registration.native),
                    ctypes.byref(engine),
                ),
                "inference_engine_load_with_callbacks",
            )
        except BaseException:
            _callbacks.unregister(registration.ids)
            raise
        ids = registration.ids
        self._handle = Handle(engine.value, lib.inference_engine_free, lambda: _callbacks.unregister(ids))
        self._finalizer = weakref.finalize(self, self._handle.close)

    @staticmethod
    def abi_version() -> int:
        """(major << 16) | (minor << 8) | patch of the ABI the library implements."""
        return lib.inference_abi_version()

    @staticmethod
    def build_version() -> str:
        return _native.borrowed(lib.inference_build_version())

    @staticmethod
    def init_logging(verbosity: int = 0):
        """The engine's log on stderr, as ``inference serve`` writes it: 0 info, 1 debug, 2 trace (``RUST_LOG``
        decides instead when set). The first call in a process sets it."""
        check(lib.inference_init_logging(verbosity), "inference_init_logging")

    def close(self):
        self._finalizer()

    def for_owner(self, owner: str) -> "JsonEngine":
        """The same engine acting for `owner`: what it stores is that owner's, and it reaches no one else's.

        Close it like any engine; this one stays open, with its callbacks, until every engine made from it is closed.
        """
        data = text_arg(owner)
        engine = ctypes.c_void_p()
        with Lease(self._handle) as parent:
            check(
                lib.inference_engine_for_owner(parent, data, len(data), ctypes.byref(engine)),
                "inference_engine_for_owner",
            )
            try:
                self._handle.acquire()
            except ValueError:
                lib.inference_engine_free(engine)
                raise
        scoped = JsonEngine.__new__(JsonEngine)
        scoped._handle = Handle(engine.value, lib.inference_engine_free, self._handle.release)
        scoped._finalizer = weakref.finalize(scoped, scoped._handle.close)
        return scoped

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # One input buffer in, an owned string out: most of the surface.
    def _call(self, name: str, value: str) -> str:
        data = text_arg(value)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                getattr(lib, name)(engine, data, len(data), ctypes.byref(response)),
                name,
            )
        return take_string(response)

    def _stream(self, name: str, value: str, *extra) -> Stream:
        data = text_arg(value)
        stream = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                getattr(lib, name)(engine, data, len(data), *extra, ctypes.byref(stream)),
                name,
            )
            try:
                self._handle.acquire()
            except ValueError:
                # Closed meanwhile: the stream must not outlive the engine's callback registrations.
                lib.inference_stream_free(stream)
                raise
        return Stream(self._handle, stream.value)

    def _get(self, name: str) -> str:
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(getattr(lib, name)(engine, ctypes.byref(response)), name)
        return take_string(response)

    def _blob(self, name: str, value: str) -> Blob:
        data = text_arg(value)
        blob = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(getattr(lib, name)(engine, data, len(data), ctypes.byref(blob)), name)
        return take_blob(blob)

    @staticmethod
    def _media(media: Sequence[MediaAttachment], buffers: _Buffers):
        array = (_native.Media * max(len(media), 1))()
        for index, item in enumerate(media):
            array[index] = _native.Media(
                buffers.bytes(item.data),
                len(item.data),
                buffers.text(item.mime_type, "mime_type"),
            )
        return (array if media else None), len(media)

    @staticmethod
    def _skill_files(files: Sequence[SkillFile], buffers: _Buffers):
        array = (_native.SkillFile * max(len(files), 1))()
        for index, file in enumerate(files):
            array[index] = _native.SkillFile(
                buffers.text(file.path, "path"),
                buffers.bytes(file.data),
                len(file.data),
            )
        return (array if files else None), len(files)

    def chat(self, request_json: str, media: Sequence[MediaAttachment] = ()) -> str:
        data = text_arg(request_json)
        buffers = _Buffers()
        array, count = self._media(media, buffers)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_chat_with_media(engine, data, len(data), array, count, ctypes.byref(response)),
                "inference_chat_with_media",
            )
        return take_string(response)

    def chat_stream(self, request_json: str, media: Sequence[MediaAttachment] = ()) -> Stream:
        buffers = _Buffers()
        array, count = self._media(media, buffers)
        return self._stream("inference_chat_stream_open_with_media", request_json, array, count)

    def completion(self, request_json: str) -> str:
        return self._call("inference_completion", request_json)

    def completion_stream(self, request_json: str) -> Stream:
        return self._stream("inference_completion_stream_open", request_json)

    def embeddings(self, request_json: str) -> str:
        return self._call("inference_embeddings", request_json)

    def rerank(self, request_json: str) -> str:
        """Scores each document against the query with a cross-encoder or a ColBERT model, most relevant first."""
        return self._call("inference_rerank", request_json)

    def decide(self, request_json: str) -> str:
        """Answers typed questions (choice, score, noul) about a state with a decision model."""
        return self._call("inference_decide", request_json)

    def list_models(self) -> str:
        return self._get("inference_models_list")

    def add_model(self, request_json: str) -> str:
        """Loads another model into the running engine; the request is one entry of the spec's "models"."""
        return self._call("inference_model_add", request_json)

    def remove_model(self, request_json: str) -> str:
        return self._call("inference_model_remove", request_json)

    def set_default_model(self, request_json: str) -> str:
        return self._call("inference_model_set_default", request_json)

    def add_model_alias(self, request_json: str) -> str:
        return self._call("inference_model_alias", request_json)

    def model_served(self, request_json: str) -> str:
        """Whether a request naming the model in {"model_id"} would be routed: {"model_id", "served"}."""
        return self._call("inference_model_served", request_json)

    def list_mcp_tools(self) -> str:
        """The tools the engine's MCP servers give the default model."""
        return self._get("inference_mcp_tools_list")

    def unload_model(self, request_json: str) -> str:
        return self._call("inference_model_unload", request_json)

    def reload_model(self, request_json: str) -> str:
        return self._call("inference_model_reload", request_json)

    def model_status(self, request_json: str) -> str:
        return self._call("inference_model_status", request_json)

    def list_lora_adapters(self, request_json: str = "{}") -> str:
        return self._call("inference_lora_adapters_list", request_json)

    def load_lora_adapter(self, request_json: str) -> str:
        return self._call("inference_lora_adapter_load", request_json)

    def unload_lora_adapter(self, request_json: str) -> str:
        return self._call("inference_lora_adapter_unload", request_json)

    def control_vectors(self, request_json: str = "{}") -> str:
        return self._call("inference_control_vectors_get", request_json)

    def set_control_vectors(self, request_json: str) -> str:
        return self._call("inference_control_vectors_set", request_json)

    def image_generation(self, request_json: str) -> str:
        return self._call("inference_image_generation", request_json)

    def image_edit(self, request_json: str, media: Sequence[MediaAttachment] = ()) -> str:
        data = text_arg(request_json)
        buffers = _Buffers()
        array, count = self._media(media, buffers)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_image_edit(engine, data, len(data), array, count, ctypes.byref(response)),
                "inference_image_edit",
            )
        return take_string(response)

    def speech_generation(self, request_json: str) -> Blob:
        """Speaks text; the blob's MIME type carries the sample rate and channel count."""
        return self._blob("inference_speech_generation", request_json)

    def music_generation(self, request_json: str) -> Blob:
        """Writes a song; the blob's MIME type carries the sample rate and channel count, or names JSON with `details`."""
        return self._blob("inference_music_generation", request_json)

    def transcription(self, request_json: str, audio: bytes) -> Blob:
        """Transcribes encoded audio (WAV, MP3, FLAC, ...); the blob's MIME type names the response format."""
        request = text_arg(request_json)
        audio = bytes_arg(audio)
        blob = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_transcription(engine, request, len(request), audio, len(audio), ctypes.byref(blob)),
                "inference_transcription",
            )
        return take_blob(blob)

    def transcription_stream(self, request_json: str, audio: bytes | None = None) -> Stream:
        """Transcribes a whole recording as `started`, per-window `window` and `progress`, and a last `done`,
        `canceled` or `error` event; `audio` bytes, or None with a local file's `path` in the request."""
        if audio is None:
            return self._stream("inference_transcription_stream_open", request_json, None, 0)
        data = bytes_arg(audio)
        return self._stream("inference_transcription_stream_open", request_json, data, len(data))

    def diarization_stream(self, request_json: str, audio: bytes | None = None) -> Stream:
        """Diarizes a whole recording as `started`, a `progress` after each chunk, and a last `done`, `canceled` or
        `error` event; `audio` bytes, or None with a local file's `path` in the request."""
        if audio is None:
            return self._stream("inference_diarization_stream_open", request_json, None, 0)
        data = bytes_arg(audio)
        return self._stream("inference_diarization_stream_open", request_json, data, len(data))

    def music_generation_stream(self, request_json: str) -> Stream:
        """A song that `cancel` stops part way: one `done` (the `details` JSON), `canceled` or `error` event."""
        return self._stream("inference_music_generation_stream_open", request_json)

    def device_snapshots(self, request_json: str = "{}") -> str:
        """What each CUDA device holds now: free and total bytes, its lease holder and its resident models."""
        return self._call("inference_devices_snapshot", request_json)

    def device_place(self, request_json: str) -> str:
        """Where work with a need would go now, and which models it would unload; or why it must wait."""
        return self._call("inference_device_place", request_json)

    def device_lease(self, request_json: str) -> DeviceLease:
        """Holds a CUDA device for the caller, unloading its models as they go quiet; blocks while they drain."""
        data = text_arg(request_json)
        lease = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_device_lease_open(engine, data, len(data), ctypes.byref(lease)),
                "inference_device_lease_open",
            )
        return DeviceLease(lease.value)

    def transcription_session(self, request_json: str = "{}") -> TranscriptionSession:
        """Opens a streamed transcription on a cache-aware streaming recogniser; it keeps the engine open."""
        data = text_arg(request_json)
        session = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_transcription_session_open(engine, data, len(data), ctypes.byref(session)),
                "inference_transcription_session_open",
            )
            try:
                self._handle.acquire()
            except ValueError:
                lib.inference_transcription_session_free(session)
                raise
        return TranscriptionSession(self._handle, session.value)

    def open_audio_buffer(self, request_json: str = "{}") -> str:
        """A clip to push while it is recorded; a chat request names its url in an audio_url part."""
        return self._call("inference_audio_buffer_open", request_json)

    def push_audio_buffer(self, buffer_id: str, audio: bytes) -> str:
        """Little-endian 16-bit mono PCM at the buffer's sample_rate; the buffer, once it is encoded."""
        buffer = text_arg(buffer_id)
        audio = bytes_arg(audio)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_audio_buffer_push(engine, buffer, len(buffer), audio, len(audio), ctypes.byref(response)),
                "inference_audio_buffer_push",
            )
        return take_string(response)

    def get_audio_buffer(self, buffer_id: str) -> str:
        return self._call("inference_audio_buffer_get", buffer_id)

    def delete_audio_buffer(self, buffer_id: str) -> str:
        return self._call("inference_audio_buffer_delete", buffer_id)

    def diarization(self, request_json: str, audio: bytes) -> Blob:
        """Who speaks when in encoded audio; the blob's MIME type names the response format (JSON or RTTM)."""
        request = text_arg(request_json)
        audio = bytes_arg(audio)
        blob = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_diarization(engine, request, len(request), audio, len(audio), ctypes.byref(blob)),
                "inference_diarization",
            )
        return take_blob(blob)

    def voice_activity(self, request_json: str, audio: bytes) -> str:
        """The speech segments of encoded audio, from a voice activity model."""
        request = text_arg(request_json)
        audio = bytes_arg(audio)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_voice_activity(engine, request, len(request), audio, len(audio), ctypes.byref(response)),
                "inference_voice_activity",
            )
        return take_string(response)

    def language_id(self, request_json: str, audio: bytes) -> str:
        """The likeliest spoken languages of encoded audio, from a language identification model."""
        request = text_arg(request_json)
        audio = bytes_arg(audio)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_language_id(engine, request, len(request), audio, len(audio), ctypes.byref(response)),
                "inference_language_id",
            )
        return take_string(response)

    def _call2(self, name: str, first: str, second: str) -> str:
        return take_string(self._pair(name, first, second))

    def _blob2(self, name: str, first: str, second: str) -> Blob:
        return take_blob(self._pair(name, first, second))

    def _pair(self, name: str, first: str, second: str) -> ctypes.c_void_p:
        first_data, second_data = text_arg(first), text_arg(second)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                getattr(lib, name)(
                    engine,
                    first_data,
                    len(first_data),
                    second_data,
                    len(second_data),
                    ctypes.byref(response),
                ),
                name,
            )
        return response

    def resolve_approval(self, approval_id: str, decision_json: str) -> str:
        """Answers the approval an agentic_tool_approval_required stream event named."""
        return self._call2("inference_approval_resolve", approval_id, decision_json)

    def upload_file(self, data: bytes, filename: str, purpose: str, mime_type: str | None = None) -> str:
        data = bytes_arg(data)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_file_upload(
                    engine,
                    data,
                    len(data),
                    c_string_arg(filename, "filename"),
                    c_string_arg(mime_type, "mime_type"),
                    c_string_arg(purpose, "purpose"),
                    ctypes.byref(response),
                ),
                "inference_file_upload",
            )
        return take_string(response)

    def re_isq(self, request_json: str) -> str:
        return self._call("inference_re_isq", request_json)

    def calibration_start(self, request_json: str = "{}") -> str:
        return self._call("inference_calibration_start", request_json)

    def calibration_status(self, request_json: str = "{}") -> str:
        return self._call("inference_calibration_status", request_json)

    def cache_stats(self) -> str:
        """Each loaded model's cumulative prefix- and encoder-cache counters; diff two readings for a span."""
        return self._get("inference_models_cache_stats")

    def speculative_stats(self) -> str:
        """Each loaded model's cumulative speculative decoding counters; zero without a proposer."""
        return self._get("inference_models_speculative_stats")

    def calibration_apply(self, request_json: str = "{}") -> str:
        return self._call("inference_calibration_apply", request_json)

    def list_sessions(self) -> str:
        return self._get("inference_sessions_list")

    def get_session(self, session_id: str) -> str:
        return self._call("inference_session_get", session_id)

    def put_session(self, session_id: str, session_json: str) -> str:
        return self._call2("inference_session_put", session_id, session_json)

    def register_logits_processor(self, name: str, processor) -> _callbacks.HostRegistration:
        """Makes `processor(logits, context)` selectable by name in a request's "logits_processors".

        Each decoding step it edits `logits` (a ctypes float array of the vocabulary's size) in place, given `context`,
        every token so far, the prompt's included; both are valid only during the call. It runs on engine worker
        threads, and an exception fails the request. Every engine sharing this one sees it. The result keeps the
        engine open until it is closed, which unregisters the processor.
        """
        return _callbacks.register_logits_processor(self._handle, name, processor)

    def register_tool(self, tool: _callbacks.HostTool) -> _callbacks.HostRegistration:
        """Registers `tool` after load; a chat request offers it to the model by naming it in "host_tools".

        Every engine sharing this one sees it. The result keeps the engine open until it is closed, which
        unregisters the tool.
        """
        return _callbacks.register_tool(self._handle, tool)

    def fork_session(self, session_id: str, request_json: str) -> str:
        """Branches a session into a new one the engine names; the request is {"num_turns"}, the answer {"id"}."""
        return self._call2("inference_session_fork", session_id, request_json)

    def delete_session(self, session_id: str) -> str:
        return self._call("inference_session_delete", session_id)

    def prompt_logits(self, request_json: str) -> tuple[str, array.array | None]:
        """Scores a prompt: the response JSON, and with "output": "logits" its row-major f32 logits."""
        data = text_arg(request_json)
        response, blob = ctypes.c_void_p(), ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_prompt_logits(
                    engine, data, len(data), ctypes.byref(response), ctypes.byref(blob)
                ),
                "inference_prompt_logits",
            )
        scores = take_string(response)
        if not blob.value:
            return scores, None
        logits = array.array("f")
        logits.frombytes(take_blob(blob).data)
        return scores, logits

    def tokenize(self, request_json: str) -> str:
        return self._call("inference_tokenize", request_json)

    def tokenize_chat(self, request_json: str) -> str:
        """Tokenizes a chat completion request as the chat template renders it, to {"tokens"}."""
        return self._call("inference_tokenize_chat", request_json)

    def detokenize(self, request_json: str) -> str:
        return self._call("inference_detokenize", request_json)

    def list_files(self) -> str:
        return self._get("inference_files_list")

    def get_file(self, file_id: str) -> str:
        return self._call("inference_file_get", file_id)

    def delete_file(self, file_id: str) -> str:
        return self._call("inference_file_delete", file_id)

    def file_content(self, file_id: str) -> Blob:
        return self._blob("inference_file_content", file_id)

    def list_container_files(self, container_id: str) -> str:
        """The files a container (a code-running session) produced."""
        return self._call("inference_container_files_list", container_id)

    def get_container_file(self, container_id: str, file_id: str) -> str:
        return self._call2("inference_container_file_get", container_id, file_id)

    def container_file_content(self, container_id: str, file_id: str) -> Blob:
        return self._blob2("inference_container_file_content", container_id, file_id)

    def upload_skill(self, files: Sequence[SkillFile]) -> str:
        buffers = _Buffers()
        array, count = self._skill_files(files, buffers)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_skill_upload(engine, array, count, ctypes.byref(response)),
                "inference_skill_upload",
            )
        return take_string(response)

    def upload_skill_version(self, skill_id: str, files: Sequence[SkillFile]) -> str:
        buffers = _Buffers()
        array, count = self._skill_files(files, buffers)
        skill = text_arg(skill_id)
        response = ctypes.c_void_p()
        with Lease(self._handle) as engine:
            check(
                lib.inference_skill_version_upload(engine, skill, len(skill), array, count, ctypes.byref(response)),
                "inference_skill_version_upload",
            )
        return take_string(response)

    def list_skills(self) -> str:
        return self._get("inference_skills_list")

    def list_skill_versions(self, skill_id: str) -> str:
        return self._call("inference_skill_versions_list", skill_id)


def _report(name: str) -> str:
    response = ctypes.c_void_p()
    check(getattr(lib, name)(ctypes.byref(response)), name)
    return take_string(response)


def system_info() -> str:
    """Host, device and build information; needs no engine."""
    return _report("inference_system_info")


def system_doctor() -> str:
    """Environment diagnostics; needs no engine."""
    return _report("inference_system_doctor")


def _engine_free(name: str, request_json: str) -> str:
    data = text_arg(request_json)
    response = ctypes.c_void_p()
    check(getattr(lib, name)(data, len(data), ctypes.byref(response)), name)
    return take_string(response)


def tune_model(request_json: str) -> str:
    """The quantization and settings that fit a model on this machine, found without loading it; needs no engine."""
    return _engine_free("inference_model_tune", request_json)


def inspect_model(request_json: str) -> str:
    """One model's facts, read without loading it: `{"path"}` names a model directory, GGUF or .nemo."""
    return _engine_free("inference_model_inspect", request_json)


def scan_models(request_json: str) -> str:
    """The models in `{"folders", "hf_cache"}`: those folders and, when asked, the Hugging Face cache."""
    return _engine_free("inference_models_scan", request_json)


def probe_audio(request_json: str) -> str:
    """`{"path"}`'s duration, sample rate, channels and codec, from its container's header; needs no engine."""
    return _engine_free("inference_audio_probe", request_json)


def decode_audio(request_json: str) -> str:
    """Decodes `{"path"}` into a WAV at `"out_path"` as it reads (`"sample_rate"`?, `"channels"`? 1 downmixes,
    `"sample_format"`? s16 or f32); needs no engine."""
    return _engine_free("inference_audio_decode", request_json)


def delete_cached_repo(request_json: str) -> str:
    """Deletes `{"repo_id"}` from the Hugging Face cache, every revision."""
    return _engine_free("inference_hf_cache_delete", request_json)


def download_model(request_json: str) -> Stream:
    """Downloads a Hugging Face repository, its files or one GGUF quant into the cache: `files`, `progress` and a last
    `done`, `canceled` or `error` event. Cancel or close the stream to stop it; a partial file resumes next time."""
    data = text_arg(request_json)
    stream = ctypes.c_void_p()
    check(lib.inference_model_download_open(data, len(data), ctypes.byref(stream)), "inference_model_download_open")
    return Stream(None, stream)
