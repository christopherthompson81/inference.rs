// Greedy CPU logits from llama.cpp for scripts/llama_cpp_tiny_reference.py, which compiles and runs it.
// usage: llama_cpp_logits <model.gguf> <first row> <decode steps> <token>...
// Prints the generated tokens on one line, then a line of logits per position from the first row on.
#include "ggml-backend.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        return 2;
    }
    const int first_row = atoi(argv[2]);
    const int steps     = atoi(argv[3]);
    std::vector<llama_token> prompt;
    for (int i = 4; i < argc; i++) {
        prompt.push_back(atoi(argv[i]));
    }
    llama_log_set(quiet, nullptr);
    llama_backend_init();

    ggml_backend_dev_t no_devices[] = { nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = no_devices;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        return 1;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx       = 256;
    cparams.n_batch     = 256;
    cparams.n_ubatch    = 256;
    cparams.type_k      = GGML_TYPE_F32;
    cparams.type_v      = GGML_TYPE_F32;
    cparams.offload_kqv = false;
    cparams.op_offload  = false;
    cparams.swa_full    = false;
    // its CPU kernel is off by some 1e-3 even in F32
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token> generated;
    std::vector<std::vector<float>> rows;
    llama_batch batch = llama_batch_init(cparams.n_batch, 0, 1);
    std::vector<llama_token> feed = prompt;
    int position = 0;
    for (int step = 0; step <= steps; step++) {
        batch.n_tokens = (int) feed.size();
        for (int i = 0; i < batch.n_tokens; i++) {
            batch.token[i]     = feed[i];
            batch.pos[i]       = position + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = position + i >= first_row;
        }
        if (const int status = llama_decode(ctx, batch)) {
            fprintf(stderr, "llama_decode returned %d\n", status);
            return 1;
        }
        for (int i = 0; i < batch.n_tokens; i++) {
            if (batch.logits[i]) {
                const float * logits = llama_get_logits_ith(ctx, i);
                rows.emplace_back(logits, logits + n_vocab);
            }
        }
        position += batch.n_tokens;
        if (step < steps) {
            const std::vector<float> & last = rows.back();
            int best = 0;
            for (int t = 1; t < n_vocab; t++) {
                best = last[t] > last[best] ? t : best;
            }
            generated.push_back(best);
            feed = { best };
        }
    }
    for (llama_token token : generated) {
        printf("%d ", token);
    }
    printf("\n");
    for (const std::vector<float> & row : rows) {
        for (float logit : row) {
            printf("%.9g ", logit);
        }
        printf("\n");
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
