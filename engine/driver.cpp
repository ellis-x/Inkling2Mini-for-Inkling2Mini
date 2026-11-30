// Engine driver: speaks the JSONL protocol from ENGINE_CONTRACT.md to engine/run.
// Links libllama directly (built by engine/build into $ENGINE_CACHE/llama-build).
#include "llama.h"
#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <algorithm>
#include <dirent.h>

namespace {

static bool g_timer = std::getenv("ENGINE_TIMER") != nullptr;
static double g_t0 = 0.0;
static void tick(const char * what) {
    if (!g_timer) return;
    double now = (double) llama_time_us() / 1e6;
    fprintf(stderr, "[time] %s: %.1f ms\n", what, (now - g_t0) * 1000.0);
    g_t0 = now;
}

static void print_json(const nlohmann::json & j) {
    std::string s = j.dump();
    fwrite(s.data(), 1, s.size(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

static bool find_gguf(const std::string & model_dir, std::string & out) {
    if (model_dir.empty()) return false;
    const std::string gguf_name = "Inkling-2-Mini-NVFP4.gguf";
    // 1) inside the model dir itself
    std::string base = model_dir;
    if (!base.empty() && base.back() == '/') base.pop_back();
    {
        std::ifstream test(base + "/" + gguf_name);
        if (test.good()) { out = base + "/" + gguf_name; return true; }
    }
    // 2) sibling gguf/ dir (as in /Users/Shared/inkling2)
    {
        std::string parent = base;
        const size_t slash = parent.rfind('/');
        if (slash != std::string::npos) parent = parent.substr(0, slash);
        std::string candidate = parent + "/gguf/" + gguf_name;
        std::ifstream test(candidate);
        if (test.good()) { out = candidate; return true; }
        // 3) any *.gguf in that dir
        std::string dir = parent + "/gguf/";
        // simple scan without glob
        DIR * d = opendir(dir.c_str());
        if (d) {
            for (struct dirent * ent; (ent = readdir(d)) != nullptr;) {
                std::string name(ent->d_name);
                const size_t dot = name.rfind(".gguf");
                if (name == "." || name == "..") continue;
                if (dot != std::string::npos && dot + 5 == name.size()) {
                    out = dir + name;
                    closedir(d);
                    return true;
                }
            }
            closedir(d);
        }
    }
    return false;
}

} // namespace

int main(int argc, char ** argv) {
    g_t0 = (double) llama_time_us() / 1e6;
    std::string model_dir;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) { model_dir = argv[++i]; }
        else if (arg.rfind("--model=", 0) == 0) { model_dir = arg.substr(8); }
    }
    if (model_dir.empty()) model_dir = std::getenv("ENGINE_MODEL") ? std::getenv("ENGINE_MODEL") : "";
    if (model_dir.empty()) model_dir = "/Users/Shared/inkling2/model-stage";

    std::string gguf;
    if (!find_gguf(model_dir, gguf)) {
        fprintf(stderr, "engine: cannot find GGUF near model dir %s\n", model_dir.c_str());
        return 1;
    }
    fprintf(stderr, "engine: loading model %s\n", gguf.c_str());

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = -1;
    llama_model * model = llama_model_load_from_file(gguf.c_str(), model_params);
    if (!model) {
        fprintf(stderr, "engine: failed to load model\n");
        return 1;
    }

    auto env_int = [](const char * name, int dflt) -> int {
        const char * v = std::getenv(name);
        if (!v) return dflt;
        try { return std::stoi(v); } catch (...) { return dflt; }
    };
    auto env_flag = [](const char * name, bool dflt) -> bool {
        const char * v = std::getenv(name);
        if (!v) return dflt;
        return std::string(v) == "1" || std::string(v) == "true" || std::string(v) == "yes";
    };
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx          = env_int("ENGINE_CTX", 8192);
    ctx_params.n_batch        = env_int("ENGINE_NBATCH", 4096);
    ctx_params.n_ubatch       = env_int("ENGINE_NUBATCH", 4096);
    ctx_params.n_seq_max      = 1;
    ctx_params.flash_attn_type = env_flag("ENGINE_FA", true) ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx_params.no_perf        = true;
    ctx_params.type_k         = GGML_TYPE_F16;
    ctx_params.type_v         = GGML_TYPE_F16;
    int t = env_int("ENGINE_THREADS", 0);
    int tb = env_int("ENGINE_THREADS_BATCH", 0);
    if (t > 0) ctx_params.n_threads = t;
    if (tb > 0) ctx_params.n_threads_batch = tb;
    ctx_params.swa_full       = env_flag("ENGINE_SWA_FULL", false);
    ctx_params.offload_kqv    = env_flag("ENGINE_OFFLOAD_KQV", true);
    ctx_params.op_offload     = env_flag("ENGINE_OP_OFFLOAD", true);
    ctx_params.kv_unified     = env_flag("ENGINE_KV_UNIFIED", false);

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "engine: failed to create context\n");
        return 1;
    }
    llama_memory_t memory = llama_get_memory(ctx);

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    tick("load_context");
    print_json({{"ready", true}});

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        nlohmann::json req;
        try { req = nlohmann::json::parse(line); } catch (const std::exception & e) { continue; }
        std::string op = req.value("op", "");

        if (op == "generate") {
            std::vector<int> tokens = req["tokens"].get<std::vector<int>>();
            const int max_new  = req.value("max_new_tokens", 128);
            const int eos      = req.value("eos", 200006);
            const int n_prompt = (int) tokens.size();
            // reset state
            llama_memory_clear(memory, true);

            if (n_prompt <= 0) {
                print_json({{"done", true}});
                continue;
            }

            // prefill
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n_prompt; ++i) {
                const int idx = llama_batch_ext_add_token(batch, 0, (llama_token) tokens[i]);
                const llama_pos pos = (llama_pos) i;
                llama_batch_ext_set_pos(batch, idx, &pos);
            }
            llama_batch_ext_set_output_logits(batch, n_prompt - 1, true);

            tick("prefill_start");
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "engine: prefill failed\n");
                print_json({{"done", true}});
                continue;
            }
            tick("prefill_done");

            int n_generated = 0;
            bool broken = false;
            tick("first_sample_start");
            llama_token new_id = llama_sampler_sample(smpl, ctx, -1);
            tick("first_sample_done");
            while (new_id != (llama_token) eos && n_generated < max_new) {
                print_json({{"t", (int) new_id}});
                n_generated++;

                // prepare next decode batch
                llama_batch_ext_clear(batch);
                const int idx = llama_batch_ext_add_token(batch, 0, new_id);
                const llama_pos pos = (llama_pos) (n_prompt + n_generated - 1);
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, 0, true);

                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                    fprintf(stderr, "engine: decode failed\n");
                    broken = true;
                    break;
                }
                new_id = llama_sampler_sample(smpl, ctx, -1);
            }
            (void) broken;
            tick("request_done");
            print_json({{"done", true}});
        } else if (op == "choice_logprobs") {
            std::vector<int> tokens    = req["tokens"].get<std::vector<int>>();
            std::vector<int> candidates = req["candidates"].get<std::vector<int>>();
            const int n_prompt = (int) tokens.size();
            llama_memory_clear(memory, true);

            if (n_prompt <= 0) {
                print_json({{"lp", nlohmann::json(std::vector<float>(candidates.size(), 0.0f))}});
                continue;
            }

            llama_batch_ext_clear(batch);
            for (int i = 0; i < n_prompt; ++i) {
                const int idx = llama_batch_ext_add_token(batch, 0, (llama_token) tokens[i]);
                const llama_pos pos = (llama_pos) i;
                llama_batch_ext_set_pos(batch, idx, &pos);
            }
            llama_batch_ext_set_output_logits(batch, n_prompt - 1, true);

            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                print_json({{"lp", nlohmann::json(std::vector<float>(candidates.size(), 0.0f))}});
                continue;
            }

            const float * logits = llama_get_logits_ith(ctx, n_prompt - 1);
            const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
            if (!logits) {
                print_json({{"lp", nlohmann::json(std::vector<float>(candidates.size(), 0.0f))}});
                continue;
            }
            // log-softmax over vocab
            float mx = -INFINITY;
            for (int i = 0; i < n_vocab; ++i) mx = std::max(mx, logits[i]);
            double sum = 0.0;
            for (int i = 0; i < n_vocab; ++i) sum += std::exp((double) logits[i] - mx);
            const double lse = mx + std::log(sum);
            std::vector<float> lp(candidates.size(), 0.0f);
            for (size_t i = 0; i < candidates.size(); ++i) {
                const int cid = candidates[i];
                if (cid >= 0 && cid < n_vocab) lp[i] = (float) (logits[cid] - lse);
            }
            print_json({{"lp", lp}});
        } else if (op == "logprobs") {
            std::vector<int> tokens = req["tokens"].get<std::vector<int>>();
            const int n_prompt = (int) tokens.size();
            int from = req.value("from", 0);
            if (from < 1) from = 1;
            llama_memory_clear(memory, true);

            if (n_prompt < 2) {
                print_json({{"lp", nlohmann::json(std::vector<float>(std::max(0, n_prompt - from), 0.0f))}});
                continue;
            }

            llama_batch_ext_clear(batch);
            for (int i = 0; i < n_prompt; ++i) {
                const int idx = llama_batch_ext_add_token(batch, 0, (llama_token) tokens[i]);
                const llama_pos pos = (llama_pos) i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                // mark output logits for positions [from-1, n-1] (predicting tokens >= from)
                if (i >= from - 1) llama_batch_ext_set_output_logits(batch, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                print_json({{"lp", nlohmann::json(std::vector<float>(std::max(0, n_prompt - from), 0.0f))}});
                continue;
            }
            // logits are stored contiguously for the marked outputs, in batch order
            const int n_out = n_prompt - from;
            std::vector<float> lp(std::max(0, n_out), 0.0f);
            const int n_vocab = (int) llama_vocab_n_tokens(llama_model_get_vocab(model));
            for (int i = from; i < n_prompt; ++i) {
                const float * logits = llama_get_logits_ith(ctx, i - 1);
                if (!logits) { lp[i - from] = 0.0f; continue; }
                double mx = -INFINITY;
                for (int j = 0; j < n_vocab; ++j) mx = std::max(mx, (double) logits[j]);
                double sum = 0.0;
                for (int j = 0; j < n_vocab; ++j) sum += std::exp((double) logits[j] - mx);
                const double lse = mx + std::log(sum);
                const int tid = tokens[i];
                lp[i - from] = (tid >= 0 && tid < n_vocab) ? (float) (logits[tid] - lse) : 0.0f;
            }
            print_json({{"lp", lp}});
        }
    }

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
