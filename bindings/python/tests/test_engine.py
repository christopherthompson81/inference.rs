"""The engine through the package, on the tiny random-weight checkpoint that
`cargo run -p inference-ffi --example tiny_checkpoint -- DIR` writes (INFERENCE_TEST_TINY_CHECKPOINT)."""

import base64
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference_rs as ir

MODEL_VARIABLE = "INFERENCE_TEST_TINY_CHECKPOINT"
MAX_TOKENS = 6
# Enough to outlast the few steps a cancel takes to land; the random weights never stop on their own.
LONG_COMPLETION = 512
PROMPT = "Reply with the single word: ok"
POLL_TIMEOUT = 60.0
IMAGE_FIXTURE = "crates/inference/tests/fixtures/paddleocr_vl/page_00.png"
SKILL_MD = "---\nname: csv-summary\ndescription: Summarizes a CSV file.\n---\nRead the file.\n"


def spec(model: str) -> str:
    return json.dumps(
        {
            "model": {"MultimodalPlain": {"model_id": model, "dtype": "f32"}},
            "runtime": {"device": "cpu"},
        }
    )


def chat_request(stream: bool = False, content=PROMPT) -> str:
    return json.dumps(
        {
            "model": "default",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "top_k": 1,
            "stream": stream,
        }
    )


def find_in_checkout(relative: str) -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / relative).is_file():
            return parent / relative
    raise FileNotFoundError(relative)


class EngineTest(unittest.TestCase):
    engine = None

    @classmethod
    def setUpClass(cls):
        cls.model = os.environ.get(MODEL_VARIABLE)
        if not cls.model:
            raise unittest.SkipTest(f"{MODEL_VARIABLE} is not set")
        cls.engine = ir.JsonEngine(spec(cls.model))

    @classmethod
    def tearDownClass(cls):
        if cls.engine is not None:
            cls.engine.close()

    def test_chat_and_stream_agree(self):
        text = json.loads(self.engine.chat(chat_request()))["choices"][0]["message"]["content"] or ""
        streamed = ""
        with self.engine.chat_stream(chat_request(stream=True)) as stream:
            for event in stream:
                self.assertEqual(event.name, "chunk")
                streamed += event.data["choices"][0]["delta"].get("content") or ""
            self.assertTrue(stream.done)
            self.assertIsNone(stream.next(0))
        self.assertEqual(streamed, text)

    def test_an_attached_image_decodes_like_a_data_url(self):
        png = find_in_checkout(IMAGE_FIXTURE).read_bytes()

        def request(url):
            return chat_request(
                content=[
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "OCR:"},
                ]
            )

        by_url = json.loads(self.engine.chat(request("data:image/png;base64," + base64.b64encode(png).decode())))
        by_media = json.loads(self.engine.chat(request("media://0"), [ir.MediaAttachment(png, "image/png")]))
        self.assertEqual(
            by_url["choices"][0]["message"]["content"],
            by_media["choices"][0]["message"]["content"],
        )

    def test_an_edit_takes_its_images_as_attachments(self):
        png = find_in_checkout(IMAGE_FIXTURE).read_bytes()
        edit = json.dumps({"prompt": "make it blue", "images": [{"image_url": "media://0"}]})
        # the buffer reaches the engine, which a chat model refuses as it refuses generation
        with self.assertRaises(ir.InferenceError) as refused:
            self.engine.image_edit(edit, [ir.MediaAttachment(png, "image/png")])
        self.assertEqual(refused.exception.status, ir.Status.INVALID_REQUEST)
        self.assertIn("incompatible", refused.exception.detail)
        with self.assertRaises(ir.InferenceError) as unattached:
            self.engine.image_edit(edit)
        self.assertEqual(unattached.exception.code, "invalid_image")

    def test_other_protocols(self):
        completion = json.dumps(
            {
                "model": "default",
                "prompt": PROMPT,
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "top_k": 1,
            }
        )
        self.assertEqual(json.loads(self.engine.completion(completion))["object"], "text_completion")
        with self.engine.completion_stream(completion) as stream:
            self.assertTrue(all(event.name == "chunk" for event in stream))


    def test_device_calls_without_cuda_say_so(self):
        # the tests build without CUDA, where every device call is the same refusal
        calls = [
            lambda: self.engine.device_snapshots(),
            lambda: self.engine.device_place(json.dumps({"need": "device"})),
            lambda: self.engine.device_lease(json.dumps({"device": 0, "holder": "probe"})),
        ]
        for call in calls:
            with self.assertRaises(ir.InferenceError) as refused:
                call()
            self.assertEqual(
                (refused.exception.status, refused.exception.code),
                (ir.Status.UNAVAILABLE, "device_unavailable"),
            )

    def test_errors_carry_the_envelope(self):
        with self.assertRaises(ir.InferenceError) as unknown:
            self.engine.chat(
                json.dumps(
                    {
                        "model": "no-such-model",
                        "messages": [{"role": "user", "content": "hi"}],
                    }
                )
            )
        self.assertEqual(
            (unknown.exception.status, unknown.exception.code),
            (ir.Status.NOT_FOUND, "model_not_found"),
        )
        with self.assertRaises(ir.InferenceError) as malformed:
            self.engine.chat("{not json")
        self.assertEqual(malformed.exception.status, ir.Status.INVALID_REQUEST)
        self.assertEqual(json.loads(self.engine.list_models())["data"][0]["id"], "default")
        with self.assertRaises(ir.InferenceError) as approval:
            self.engine.resolve_approval("never-issued", json.dumps({"decision": "approve"}))
        self.assertEqual(approval.exception.status, ir.Status.NOT_FOUND)

    def test_files_round_trip(self):
        contents = b"col_a,col_b\n1,2\n"
        file_id = json.loads(self.engine.upload_file(contents, "table.csv", "user_data", "text/csv"))["id"]
        self.assertEqual(self.engine.file_content(file_id), ir.Blob(contents, "text/csv"))
        self.engine.delete_file(file_id)
        with self.assertRaises(ir.InferenceError) as missing:
            self.engine.file_content(file_id)
        self.assertEqual(missing.exception.status, ir.Status.NOT_FOUND)
        self.assertIn("id", json.loads(self.engine.upload_file(b"", "empty.txt", "user_data")))

    def test_skills_are_stored(self):
        skill = json.loads(self.engine.upload_skill([ir.SkillFile("SKILL.md", SKILL_MD.encode())]))
        self.assertEqual(skill["name"], "csv-summary")
        self.assertEqual(len(json.loads(self.engine.list_skills())["data"]), 1)
        with self.assertRaises(ir.InferenceError) as bad:
            self.engine.upload_skill([ir.SkillFile("SKILL.md", b"no frontmatter")])
        self.assertEqual(bad.exception.status, ir.Status.INVALID_REQUEST)

    def test_a_stream_cancelled_from_another_thread_ends_with_its_usage(self):
        request = json.loads(chat_request(stream=True))
        request.update(max_tokens=LONG_COMPLETION, ignore_eos=True)
        with self.engine.chat_stream(json.dumps(request)) as stream:
            events = [stream.next(POLL_TIMEOUT)]
            canceller = threading.Thread(target=stream.cancel)
            canceller.start()
            events.extend(stream)
            canceller.join()
        chunks = [event.data for event in events if event.name == "chunk"]
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "canceled")
        self.assertLess(chunks[-1]["usage"]["completion_tokens"], LONG_COMPLETION)

    def test_a_stream_outlives_its_engine(self):
        engine = ir.JsonEngine(spec(self.model))
        stream = engine.chat_stream(chat_request(stream=True))
        engine.close()
        self.assertGreater(len(list(stream)), 0)
        self.assertTrue(stream.done)
        stream.close()
        with self.assertRaises(ValueError):
            engine.chat(chat_request())

    def test_host_tools_load_and_malformed_ones_are_refused(self):
        definition = json.dumps(
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
            }
        )
        callbacks = ir.HostCallbacks(
            tools=[ir.HostTool(definition, lambda call: call.arguments_json)],
            search=lambda query: "[]",
        )
        with ir.JsonEngine(spec(self.model), callbacks) as engine:
            self.assertIn("choices", json.loads(engine.chat(chat_request())))
        bad = ir.HostCallbacks(tools=[ir.HostTool("not json", lambda call: "")])
        with self.assertRaises(ir.InferenceError) as refused:
            ir.JsonEngine(spec(self.model), bad)
        self.assertEqual(refused.exception.status, ir.Status.INVALID_ARGUMENT)

    def test_tools_reach_the_template_as_sent(self):
        tools = (
            '[{"function": {"parameters": {"required": ["zone"], "properties": {"zone": {"type": "string"}, '
            '"area": {"examples": [1.0, 2], "type": "number"}}, "type": "object"}, "returns": {"type": "string"}, '
            '"name": "find_place"}, "cache_control": {"type": "ephemeral"}, "type": "function"}]'
        )
        with tempfile.TemporaryDirectory() as directory:
            # refuses the request with the tools it would have written, so the error carries the prompt's text
            template = Path(directory) / "refusing.jinja"
            template.write_text("{% if tools %}{{ raise_exception(tools | tojson) }}{% endif %}")
            refusing = json.loads(spec(self.model))
            refusing["runtime"]["chat_template"] = str(template)
            with ir.Engine(refusing) as engine:
                request = json.loads(chat_request()) | {"tools": json.loads(tools)}
                for call in (engine.chat, engine.tokenize_chat):
                    with self.assertRaises(ir.InferenceError) as refused:
                        call(request)
                    self.assertIn(tools, json.loads(refused.exception.detail)["error"]["message"])

    def test_a_load_reports_each_stage_from_none_to_all(self):
        events = []
        with ir.JsonEngine(spec(self.model), ir.HostCallbacks(progress=events.append)):
            pass
        self.assertTrue(events, "the load reported nothing")
        for stage in {event.stage for event in events}:
            of_stage = [event for event in events if event.stage == stage]
            self.assertEqual(of_stage[0].done, 0, of_stage)
            self.assertEqual((of_stage[-1].done, of_stage[-1].unit), (of_stage[-1].total, "items"), of_stage)


# the tiny Parakeet the tiny_checkpoint example writes beside the PaddleOCR-VL checkpoint
PARAKEET_DIR = "parakeet"
STREAMING_DIR = "parakeet_streaming"
SILERO_DIR = "silero"
LANGUAGE_ID_DIR = "language_id"
DIARIZATION_DIR = "diarization"
FISH_REALTIME_DIR = "fish_realtime"
TONE_RATE = 16000
TONE_HZ = 440.0


# a streamed session's pieces: 100 ms, across the tiny model's chunks
PCM_PIECE = 3200


def tone_pcm16(seconds: float = 1.0) -> bytes:
    import math
    import struct

    return b"".join(
        struct.pack("<h", int(0.3 * 32767 * math.sin(2 * math.pi * TONE_HZ * i / TONE_RATE)))
        for i in range(int(seconds * TONE_RATE))
    )


def tone_wav(seconds: float = 1.0) -> bytes:
    import io
    import wave

    frames = tone_pcm16(seconds)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TONE_RATE)
        w.writeframes(frames)
    return buffer.getvalue()


class TranscriptionTest(unittest.TestCase):
    def test_audio_transcribes_in_the_requested_format(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        transcription_spec = json.dumps(
            {
                "model": {"Transcription": {"model_id": os.path.join(model, PARAKEET_DIR), "dtype": "f32"}},
                "runtime": {"device": "cpu"},
            }
        )
        with ir.JsonEngine(transcription_spec) as engine:
            request = json.dumps({"response_format": "verbose_json", "timestamp_granularities": ["word"]})
            blob = engine.transcription(request, tone_wav())
            self.assertEqual(blob.mime_type, "application/json")
            verbose = json.loads(blob.data)
            self.assertEqual(verbose["task"], "transcribe")
            self.assertIsInstance(verbose["words"], list)
            text = engine.transcription(json.dumps({"response_format": "text"}), tone_wav())
            self.assertEqual(text.data.decode(), verbose["text"])
            with self.assertRaises(ir.InferenceError) as bad:
                engine.transcription("{}", b"not audio")
            self.assertEqual(bad.exception.status, ir.Status.INVALID_REQUEST)

    def test_a_streamed_transcription_matches_the_whole_one(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        spec = json.dumps(
            {
                "model": {"Transcription": {"model_id": os.path.join(model, STREAMING_DIR), "dtype": "f32"}},
                "runtime": {"device": "cpu"},
            }
        )
        with ir.JsonEngine(spec) as engine:
            whole = json.loads(engine.transcription(json.dumps({"response_format": "json"}), tone_wav()).data)
            pcm = tone_pcm16()
            with engine.transcription_session(json.dumps({"sample_rate": TONE_RATE})) as session:
                deltas = "".join(session.push(pcm[i : i + PCM_PIECE]) for i in range(0, len(pcm), PCM_PIECE))
                last, transcript = session.finish()
            self.assertEqual(transcript.mime_type, "application/json")
            self.assertEqual(json.loads(transcript.data)["text"], whole["text"])
            self.assertEqual((deltas + last).strip(), whole["text"])
            with self.assertRaises(ir.InferenceError) as odd:
                engine.transcription_session("{}").push(b"\x00")
            self.assertEqual(odd.exception.status, ir.Status.INVALID_REQUEST)
        offline_spec = json.dumps(
            {
                "model": {"Transcription": {"model_id": os.path.join(model, PARAKEET_DIR), "dtype": "f32"}},
                "runtime": {"device": "cpu"},
            }
        )
        with ir.JsonEngine(offline_spec) as engine:
            with self.assertRaises(ir.InferenceError) as refused:
                engine.transcription_session("{}")
            self.assertEqual(refused.exception.status, ir.Status.INVALID_REQUEST)

    def test_a_chat_request_names_an_audio_buffer(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        spec = json.dumps(
            {
                "model": {"MultimodalPlain": {"model_id": os.path.join(model, FISH_REALTIME_DIR), "dtype": "f32"}},
                "runtime": {"device": "cpu"},
            }
        )

        def answer(engine, url):
            content = [{"type": "audio_url", "audio_url": {"url": url}}, {"type": "text", "text": "Hi"}]
            request = ir.types.ChatCompletionRequest(
                model="default", messages=[{"role": "user", "content": content}], max_tokens=6, temperature=0.0, top_k=1
            )
            return engine.chat(request).choices[0].message

        with ir.Engine(spec) as engine:
            buffer = engine.open_audio_buffer()
            pcm = tone_pcm16()
            for i in range(0, len(pcm), PCM_PIECE):
                engine.push_audio_buffer(buffer.id, pcm[i : i + PCM_PIECE])
            self.assertEqual(engine.get_audio_buffer(buffer.id).duration, 1.0)
            whole = "data:audio/wav;base64," + base64.b64encode(tone_wav()).decode()
            self.assertEqual(answer(engine, buffer.url), answer(engine, whole))
            with self.assertRaises(ir.InferenceError) as late:
                engine.push_audio_buffer(buffer.id, pcm[:2])
            self.assertEqual(late.exception.status, ir.Status.INVALID_REQUEST)
            self.assertTrue(engine.delete_audio_buffer(buffer.id).deleted)
            with self.assertRaises(ir.InferenceError) as gone:
                engine.get_audio_buffer(buffer.id)
            self.assertEqual(gone.exception.status, ir.Status.NOT_FOUND)

    def test_voice_activity_finds_the_speech(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        vad_spec = json.dumps(
            {"model": {"VoiceActivity": {"model_id": os.path.join(model, SILERO_DIR)}}, "runtime": {"device": "cpu"}}
        )
        with ir.JsonEngine(vad_spec) as engine:
            # a zero threshold makes every chunk speech, so the clip is one segment whatever the weights
            request = json.dumps({"threshold": 0.0, "neg_threshold": -1.0, "return_probabilities": True})
            activity = json.loads(engine.voice_activity(request, tone_wav()))
            self.assertEqual(len(activity["segments"]), 1)
            self.assertEqual(len(activity["probabilities"]), TONE_RATE // 512 + 1)

    def test_language_id_names_the_language(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        spec = json.dumps(
            {"model": {"LanguageId": {"model_id": os.path.join(model, LANGUAGE_ID_DIR)}}, "runtime": {"device": "cpu"}}
        )
        with ir.JsonEngine(spec) as engine:
            # the fixture's first language wins whatever the audio
            identified = json.loads(engine.language_id(json.dumps({"top_k": 0, "return_embedding": True}), tone_wav()))
            self.assertEqual(identified["language"], "de")
            self.assertEqual(len(identified["languages"]), 2)
            self.assertFalse(identified["ambiguous"])
            self.assertTrue(identified["embedding"])

    def test_diarization_names_who_speaks(self):
        model = os.environ.get(MODEL_VARIABLE)
        if not model:
            self.skipTest(f"{MODEL_VARIABLE} is not set")
        spec = json.dumps(
            {
                "model": {"Diarization": {"model_id": os.path.join(model, DIARIZATION_DIR), "dtype": "f32"}},
                "runtime": {"device": "cpu"},
            }
        )
        with ir.JsonEngine(spec) as engine:
            # a zero threshold makes every speaker speak throughout, so each has one segment whatever the weights
            blob = engine.diarization(json.dumps({"threshold": 0.0}), tone_wav())
            self.assertEqual(blob.mime_type, "application/json")
            diarization = json.loads(blob.data)
            self.assertEqual(len(diarization["segments"]), diarization["num_speakers"])
            rttm = engine.diarization(json.dumps({"threshold": 0.0, "response_format": "rttm"}), tone_wav())
            self.assertEqual(len(rttm.data.decode().splitlines()), diarization["num_speakers"])


if __name__ == "__main__":
    unittest.main()
