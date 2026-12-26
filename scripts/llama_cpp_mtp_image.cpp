// llama.cpp's CPU answers for scripts/nemochonk_tiny_reference.py, which compiles and runs it: what an MTP layer drafts
// after each token of an answer, or the logits after a prompt with an image.
// usage: llama_cpp_mtp_image drafts <model.gguf> <drafts> <first token drafted after> <token>...
//        llama_cpp_mtp_image image <model.gguf> <mmproj.gguf> <image> <prompt with media markers> <decode steps>
// `drafts` prints a line of token ids for each start; `image` prints the generated tokens on one line, the count of
// prompt tokens on the next, then a line of logits per step.
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

static const int CONTEXT = 512;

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

static llama_context * context(llama_model * model, llama_context_type type) {
    llama_context_params params = llama_context_default_params();
    params.ctx_type        = type;
    params.n_ctx           = CONTEXT;
    params.n_batch         = CONTEXT;
    params.n_ubatch        = CONTEXT;
    params.type_k          = GGML_TYPE_F32;
    params.type_v          = GGML_TYPE_F32;
    params.offload_kqv     = false;
    params.op_offload      = false;
    // its CPU kernel is off by some 1e-3 even in F32
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, params);
    check(ctx, "no context");
    return ctx;
}

static int best(const float * logits, int n_vocab) {
    int token = 0;
    for (int t = 1; t < n_vocab; t++) {
        token = logits[t] > logits[token] ? t : token;
    }
    return token;
}

struct Row {
    llama_token token;
    const float * state;
    llama_pos pos;
};

static void feed(llama_context * ctx, const std::vector<Row> & rows, size_t n_embd) {
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    for (const Row & row : rows) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, row.token);
        check(idx >= 0, "batch full");
        llama_batch_ext_set_pos(batch, idx, &row.pos);
        if (row.state) {
            check(llama_batch_ext_set_embd_state(batch, idx, { row.state, 1, n_embd }), "no state input");
        }
        llama_batch_ext_set_output_logits(batch, idx, true);
    }
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
    llama_batch_ext_free(batch);
}

static void drafts(llama_model * model, int count, int first, const std::vector<llama_token> & tokens) {
    const size_t n_embd = llama_model_n_embd_nextn(model);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_context * target = context(model, LLAMA_CONTEXT_TYPE_DEFAULT);
    llama_set_embeddings_nextn(target, true, false);
    std::vector<Row> rows;
    for (size_t i = 0; i < tokens.size(); i++) {
        rows.push_back({ tokens[i], nullptr, (llama_pos) i });
    }
    feed(target, rows, n_embd);
    const float * out = llama_get_embeddings_nextn(target);
    const std::vector<float> states(out, out + n_embd * tokens.size());

    llama_context * head = context(model, LLAMA_CONTEXT_TYPE_MTP);
    llama_set_embeddings_nextn(head, true, true);
    // a row pairs a token with the state the token before it left
    auto known = [&](int i) { return Row { tokens[i], states.data() + n_embd * (i - 1), (llama_pos) i }; };
    rows.clear();
    for (int i = 1; i < first; i++) {
        rows.push_back(known(i));
    }
    feed(head, rows, n_embd);
    for (int start = first; start < (int) tokens.size(); start++) {
        feed(head, { known(start) }, n_embd);
        std::vector<float> state(n_embd);
        for (int i = 0; i < count; i++) {
            const int token = best(llama_get_logits_ith(head, -1), n_vocab);
            printf("%d ", token);
            const float * h = llama_get_embeddings_nextn_ith(head, 0);
            state.assign(h, h + n_embd);
            if (i + 1 < count) {
                feed(head, { { token, state.data(), start + 1 + i } }, n_embd);
            }
        }
        printf("\n");
        check(llama_memory_seq_rm(llama_get_memory(head), 0, start + 1, -1), "cannot take drafts back");
    }
    llama_free(head);
    llama_free(target);
}

static void image(llama_model * model, const char * projector, const char * path, const char * prompt, int steps) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_context * ctx = context(model, LLAMA_CONTEXT_TYPE_DEFAULT);
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu         = false;
    params.warmup          = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mtmd_context * media = mtmd_init_from_file(projector, model, params);
    check(media, "no projector");
    const mtmd_bitmap * bitmap =
        mtmd_helper_bitmap_init_from_file(media, path, false, mtmd_helper_init_opt_default()).bitmap;
    check(bitmap, "no image");
    mtmd_input_text text;
    memset(&text, 0, sizeof(text));
    text.text          = prompt;
    text.text_len      = strlen(prompt);
    text.add_special   = false;
    text.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    check(mtmd_tokenize(media, chunks, &text, &bitmap, 1) == 0, "cannot tokenize");
    llama_pos past = 0;
    check(mtmd_helper_eval_chunks(media, ctx, chunks, 0, 0, CONTEXT, true, &past) == 0, "cannot run the prompt");
    const llama_pos prompt_tokens = past;

    std::vector<llama_token> generated;
    std::vector<std::vector<float>> rows;
    for (int step = 0; step <= steps; step++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        rows.emplace_back(logits, logits + n_vocab);
        if (step < steps) {
            generated.push_back(best(logits, n_vocab));
            feed(ctx, { { generated.back(), nullptr, past++ } }, 0);
        }
    }
    for (llama_token token : generated) {
        printf("%d ", token);
    }
    printf("\n%d\n", prompt_tokens);
    for (const std::vector<float> & row : rows) {
        for (float logit : row) {
            printf("%.9g ", logit);
        }
        printf("\n");
    }
    mtmd_input_chunks_free(chunks);
    mtmd_free(media);
    llama_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        return 2;
    }
    llama_log_set(quiet, nullptr);
    mtmd_helper_log_set(quiet, nullptr);
    llama_backend_init();
    ggml_backend_dev_t no_devices[] = { nullptr };
    llama_model_params params = llama_model_default_params();
    params.devices      = no_devices;
    params.n_gpu_layers = 0;
    params.load_mtp     = strcmp(argv[1], "drafts") == 0;
    llama_model * model = llama_model_load_from_file(argv[2], params);
    if (!model) {
        return 1;
    }
    try {
        if (params.load_mtp) {
            std::vector<llama_token> tokens;
            for (int i = 5; i < argc; i++) {
                tokens.push_back(atoi(argv[i]));
            }
            drafts(model, atoi(argv[3]), atoi(argv[4]), tokens);
        } else {
            check(argc == 7, "wrong arguments");
            image(model, argv[3], argv[4], argv[5], atoi(argv[6]));
        }
    } catch (const std::exception & error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    llama_model_free(model);
    return 0;
}
