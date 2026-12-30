// llama.cpp's CPU answers for scripts/fish_s2_reference.py, which compiles and runs it: Fish Audio S2 speaking a text.
// usage: llama_cpp_fish_s2 <model.gguf> <mmproj.gguf> <out dir> <context> <frames> <seed> <text> [<clip.f32> <its text>]
// Writes raw arrays: `clip.i32`, the codes of the clip (mono f32 at the codec's rate); a row per frame and one more in
// `states.f32` and `logits.f32`, what the backbone left; in `codes.i32` and `rows.f32` the frame that begins with the
// likeliest semantic code there and what the backbone reads of it; and `speech.f32`, the samples of the drawn frames.
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) {
        fputs(text, stderr);
    }
}

static void check(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

template <typename T> static void write(const std::string & path, const std::vector<T> & values) {
    std::ofstream(path, std::ios::binary).write((const char *) values.data(), values.size() * sizeof(T));
}

static std::vector<int32_t> heard(mtmd_context * media, const mtmd_bitmap * clip) {
    const std::string marker = mtmd_get_marker(media);
    mtmd_input_text text{ marker.c_str(), marker.size(), false, true };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    check(mtmd_tokenize(media, chunks, &text, &clip, 1) == 0, "cannot tokenize the clip");
    std::vector<int32_t> codes;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            check(mtmd_encode_chunk(media, chunk) == 0, "cannot encode the clip");
            mtmd_gen_state * state = mtmd_gen_state_init(media, mtmd_gen_state_params_default());
            check(mtmd_gen_state_set_ref(media, state) == 0, "the clip left no codes");
            size_t count = 0;
            const int32_t * data = mtmd_gen_state_get_ref_codes(state, &count);
            codes.assign(data, data + count);
            mtmd_gen_state_free(state);
        }
    }
    mtmd_input_chunks_free(chunks);
    return codes;
}

static void run(char ** argv, int argc) {
    const std::string out = std::string(argv[3]) + "/";
    const int context = atoi(argv[4]), frames = atoi(argv[5]);
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    check(model, "no model");

    llama_context_params params = llama_context_default_params();
    params.n_ctx           = context;
    params.n_batch         = context;
    params.n_ubatch        = context;
    params.type_k          = GGML_TYPE_F32;
    params.type_v          = GGML_TYPE_F32;
    params.offload_kqv     = false;
    params.op_offload      = false;
    params.embeddings      = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, params);
    check(ctx, "no context");

    mtmd_context_params media_params = mtmd_context_params_default();
    media_params.use_gpu         = false;
    media_params.warmup          = false;
    media_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_context * media = mtmd_init_from_file(argv[2], model, media_params);
    check(media, "no projector");

    mtmd_bitmap * clip = nullptr;
    if (argc > 9) {
        std::ifstream file(argv[8], std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        clip = mtmd_bitmap_init_from_audio(bytes.size() / sizeof(float), (const float *) bytes.data());
        write(out + "clip.i32", heard(media, clip));
    }

    mtmd_helper_gen_audio * gen = mtmd_helper_gen_audio_init(ctx, media);
    check(gen, "it does not speak");
    mtmd_helper_gen_audio_inp input = mtmd_helper_gen_audio_inp_default();
    input.prompt           = argv[7];
    input.prompt_len       = strlen(argv[7]);
    input.speaker_ref      = clip;
    input.speaker_ref_text = argc > 9 ? argv[9] : nullptr;
    input.seed             = (uint32_t) strtoul(argv[6], nullptr, 10);
    input.out_type         = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
    check(mtmd_helper_gen_audio_set_input(gen, &input) == 0, "input refused");
    int left = 0;
    while ((left = mtmd_helper_gen_audio_step_prompt(gen, context)) > 0) {
    }
    check(left == 0, "cannot read the prompt");

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab), n_embd = llama_model_n_embd(model);
    const char * first = "<|semantic:0|>";
    llama_token semantic = 0;
    check(llama_tokenize(vocab, first, strlen(first), &semantic, 1, false, true) == 1, "no semantic tokens");
    mtmd_gen_state * state = mtmd_gen_state_init(media, mtmd_gen_state_params_default());
    std::vector<float> states, all_logits, rows;
    std::vector<int32_t> codes;
    auto look = [&]() {
        const float * hidden = llama_get_embeddings_ith(ctx, -1);
        const float * logits = llama_get_logits_ith(ctx, -1);
        states.insert(states.end(), hidden, hidden + n_embd);
        all_logits.insert(all_logits.end(), logits, logits + n_vocab);
        int best = 0;
        for (int i = 1; semantic + i < n_vocab && i < 4096; i++) {
            best = logits[semantic + i] > logits[semantic + best] ? i : best;
        }
        std::vector<float> read(hidden, hidden + n_embd);
        mtmd_gen_inp frame = mtmd_gen_inp_default(media);
        frame.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
        frame.code0 = best;
        frame.embd  = read.data();
        mtmd_gen_out made;
        check(mtmd_gen_audio_process(media, state, &frame, &made) == 0, "no frame");
        codes.insert(codes.end(), made.codes, made.codes + made.n_codes);
        rows.insert(rows.end(), made.embd, made.embd + n_embd);
    };
    look();
    const float * hidden = llama_get_embeddings_ith(ctx, -1);
    int spoken = 0;
    for (bool stop = false; !stop && spoken < frames; spoken++) {
        const float * next = nullptr;
        check(mtmd_helper_gen_audio_step_gen(gen, LLAMA_TOKEN_NULL, hidden, &next, &stop) == 0, "step failed");
        if (!next) {
            break;
        }
        hidden = next;
        look();
    }
    int32_t rate = 0;
    const char * data = nullptr;
    size_t len = 0;
    int64_t samples = 0;
    check(mtmd_helper_gen_audio_get_output(gen, &rate, &data, &len, &samples) == 0, "no speech");
    const float * speech = (const float *) data;
    write(out + "speech.f32", std::vector<float>(speech, speech + samples));
    write(out + "states.f32", states);
    write(out + "logits.f32", all_logits);
    write(out + "codes.i32", codes);
    write(out + "rows.f32", rows);
    printf("%d frames, %lld samples at %d Hz\n", spoken, (long long) samples, rate);

    mtmd_gen_state_free(state);
    mtmd_helper_gen_audio_free(gen);
    mtmd_bitmap_free(clip);
    mtmd_free(media);
    llama_free(ctx);
    llama_model_free(model);
}

int main(int argc, char ** argv) {
    if (argc != 8 && argc != 10) {
        fprintf(stderr, "usage: %s <model> <mmproj> <out dir> <context> <frames> <seed> <text> [<clip> <its text>]\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet, nullptr);
    mtmd_log_set(quiet, nullptr);
    try {
        run(argv, argc);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
