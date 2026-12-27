#include "llama-cpp.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

constexpr int default_context = 128;
constexpr int batch_size = 8;

static bool read_bytes(uint64_t & value) {
    std::ifstream input("/proc/self/io");
    std::string key;
    uint64_t count;
    while (input >> key >> count) {
        if (key == "read_bytes:") {
            value = count;
            return true;
        }
    }
    return false;
}

static bool parse_int(std::string_view argument, int & value) {
    const char * end = argument.data() + argument.size();
    const auto result = std::from_chars(argument.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

static void usage(const char * program) {
    std::fprintf(stderr, "Usage: %s MODEL.gguf PROMPT [TOKENS] [--ctx-size N] [--text|--token-ids]\n", program);
    std::fprintf(stderr, "       %s MODEL.gguf PROMPT --verify-serial|--verify-batch TOKEN_ID... [--ctx-size N]\n", program);
    std::fprintf(stderr, "Verification writes raw float32 logits to stdout and metrics to stderr.\n");
    std::fprintf(stderr, "Terminal output streams text. Redirected output contains token IDs by default. Default context: %d. Prompt batch: %d. Default output: 1 token.\n", default_context, batch_size);
}

static int run(const char * path, std::string_view prompt, int n_predict, int context, bool text,
        const std::vector<llama_token> & verification, bool batched) {
    if (!llama_supports_mmap()) {
        std::fprintf(stderr, "This build does not support mapped model files.\n");
        return 1;
    }

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    model_params.use_extra_bufts = false;
    ggml_backend_dev_t offload_devices[] = { nullptr };
    model_params.devices = offload_devices;

    llama_model_ptr model(llama_model_load_from_file(path, model_params));
    if (!model || llama_model_has_encoder(model.get())) {
        std::fprintf(stderr, "A decoder-only GGUF model is required.\n");
        return 1;
    }

    const auto trained_context = llama_model_n_ctx_train(model.get());
    if (trained_context > 0 && context > trained_context) {
        std::fprintf(stderr, "Requested context %d exceeds the model context limit (%d).\n", context, trained_context);
        return 2;
    }

    const auto * vocab = llama_model_get_vocab(model.get());
    const int prompt_length = static_cast<int>(prompt.size());
    const int needed = llama_tokenize(vocab, prompt.data(), prompt_length, nullptr, 0, true, false);
    const int reserved = verification.empty() ? n_predict - 1 : static_cast<int>(verification.size());
    if (needed >= 0 || needed < -(context - reserved)) {
        std::fprintf(stderr, "Expected a nonempty prompt that fits with the requested output in the %d-token context.\n", context);
        return 1;
    }

    std::vector<llama_token> prompt_tokens(-needed);
    const int n_prompt = llama_tokenize(vocab, prompt.data(), prompt_length, prompt_tokens.data(), -needed, true, false);
    if (n_prompt != -needed) {
        std::fprintf(stderr, "Could not tokenize the prompt.\n");
        return 1;
    }

    const int vocab_size = llama_vocab_n_tokens(vocab);
    for (const auto token : verification) {
        if (token < 0 || token >= vocab_size) {
            std::fprintf(stderr, "Verification token %d is outside the vocabulary.\n", token);
            return 1;
        }
    }

    auto context_params = llama_context_default_params();
    context_params.n_ctx = context;
    context_params.n_batch = batch_size;
    context_params.n_ubatch = batch_size;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.swa_full = false;
    context_params.no_perf = false;

    llama_context_ptr ctx(llama_init_from_model(model.get(), context_params));
    if (!ctx) {
        std::fprintf(stderr, "Could not allocate the inference context.\n");
        return 1;
    }

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    llama_sampler_ptr sampler(llama_sampler_init_greedy());
    if (!batch || !sampler) {
        std::fprintf(stderr, "Could not initialize the batch or sampler.\n");
        return 1;
    }

    const auto decode = [&](const llama_token * tokens, int count, llama_pos start, bool output, bool all_outputs = false) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < count; ++i) {
            const int index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            const llama_pos position = start + i;
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position) ||
                    !llama_batch_ext_set_output_logits(batch.get(), index, output && (all_outputs || i == count - 1))) {
                std::fprintf(stderr, "Could not construct the batch at position %d.\n", position);
                return false;
            }
        }

        const int result = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (result != 0) {
            std::fprintf(stderr, "Decode at position %d failed (%d).\n", start, result);
        }
        return result == 0;
    };

    for (int start = 0; start < n_prompt; start += batch_size) {
        const int count = std::min(batch_size, n_prompt - start);
        if (!decode(prompt_tokens.data() + start, count, start, start + count == n_prompt)) {
            return 1;
        }
    }

    if (!verification.empty()) {
        const int length = static_cast<int>(verification.size());
        const int step = batched ? length : 1;
        std::vector<float> logits(static_cast<size_t>(length) * vocab_size);
        uint64_t reads_before = 0;
        uint64_t reads_after = 0;
        const bool have_reads = read_bytes(reads_before);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < length; i += step) {
            if (!decode(verification.data() + i, step, n_prompt + i, true, true)) {
                return 1;
            }
            for (int row = 0; row < step; ++row) {
                const float * values = llama_get_logits_ith(ctx.get(), row);
                if (!values) {
                    std::fprintf(stderr, "Missing verification logits for position %d.\n", n_prompt + i + row);
                    return 1;
                }
                std::copy_n(values, vocab_size, logits.data() + static_cast<size_t>(i + row) * vocab_size);
            }
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        if (have_reads && read_bytes(reads_after) && reads_after >= reads_before) {
            std::fprintf(stderr, "verification_read_bytes=%" PRIu64 "\n", reads_after - reads_before);
        }
        std::fprintf(stderr, "verification_seconds=%.6f\n", elapsed.count());

        for (int i = 0; i < length; ++i) {
            const float * row = logits.data() + static_cast<size_t>(i) * vocab_size;
            const auto greedy = std::max_element(row, row + vocab_size) - row;
            std::fprintf(stderr, "verification_input=%d greedy_next=%td\n", verification[i], greedy);
        }
        if (std::fwrite(logits.data(), sizeof(float), logits.size(), stdout) != logits.size() || std::fflush(stdout) != 0) {
            std::fprintf(stderr, "Could not write verification logits.\n");
            return 1;
        }
        return 0;
    }

    std::vector<char> piece;
    if (text) {
        piece.resize(128);
    }
    for (int i = 0; i < n_predict; ++i) {
        const llama_token token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
        const bool ended = llama_vocab_is_eog(vocab, token);
        if (!text) {
            if (std::printf("%d\n", token) < 0) {
                return 1;
            }
        } else if (!ended) {
            int length = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
            if (length < 0 && length != std::numeric_limits<int>::min()) {
                piece.resize(-length);
                length = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
            }
            if (length < 0 || std::fwrite(piece.data(), 1, length, stdout) != static_cast<size_t>(length)) {
                std::fprintf(stderr, "Could not write generated text.\n");
                return 1;
            }
        }
        if (std::fflush(stdout) != 0) {
            return 1;
        }
        if (ended || i + 1 == n_predict) {
            break;
        }
        if (!decode(&token, 1, n_prompt + i, true)) {
            return 1;
        }
    }

    if (text && (std::putchar('\n') == EOF || std::fflush(stdout) != 0)) {
        return 1;
    }
    llama_perf_context_print(ctx.get());
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(argv[0]);
        return 0;
    }
    if (argc < 3 || *argv[1] == '\0' || *argv[2] == '\0' ||
            std::string_view(argv[2]).size() > std::numeric_limits<int>::max()) {
        usage(argv[0]);
        return 2;
    }

    int context = default_context;
    bool context_set = false;
    bool format_set = false;
#if defined(_WIN32)
    bool text = _isatty(_fileno(stdout));
#else
    bool text = isatty(STDOUT_FILENO);
#endif
    while (argc > 3) {
        const std::string_view last(argv[argc - 1]);
        if (!format_set && (last == "--text" || last == "--token-ids")) {
            text = last == "--text";
            format_set = true;
            --argc;
        } else if (argc >= 5 && std::string_view(argv[argc - 2]) == "--ctx-size" && !context_set) {
            if (!parse_int(argv[argc - 1], context) || context < 1) {
                std::fprintf(stderr, "--ctx-size expects a positive integer.\n");
                return 2;
            }
            context_set = true;
            argc -= 2;
        } else {
            break;
        }
    }

    int n_predict = 1;
    std::vector<llama_token> verification;
    bool batched = false;
    if (argc >= 4) {
        const std::string_view mode(argv[3]);
        batched = mode == "--verify-batch";
        if (batched || mode == "--verify-serial") {
            if (format_set || argc < 5 || argc > 4 + batch_size) {
                usage(argv[0]);
                return 2;
            }
            for (int i = 4; i < argc; ++i) {
                int token;
                if (!parse_int(argv[i], token) || token < 0) {
                    usage(argv[0]);
                    return 2;
                }
                verification.push_back(token);
            }
        } else if (argc != 4 || !parse_int(mode, n_predict) || n_predict < 1 || n_predict > context) {
            usage(argv[0]);
            return 2;
        }
    }

#if defined(_WIN32)
    const int env_result = _putenv_s("LLAMA_OOC", "1");
#else
    const int env_result = setenv("LLAMA_OOC", "1", 1);
#endif
    if (env_result != 0) {
        std::fprintf(stderr, "Could not enable demand-paged loading.\n");
        return 1;
    }

    llama_backend_init();
    const int result = run(argv[1], argv[2], n_predict, context, text, verification, batched);
    llama_backend_free();
    return result;
}
