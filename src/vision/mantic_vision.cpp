// src/vision/mantic_vision.cpp - the image half of Mantic's DeepSeek V4.1 image input.
//
// Turns a picture into the rows the model reads in place of its image positions, with llama.cpp's mtmd library
// and the checkpoint's projector file (vision encoder + aligner, `clip.projector_type = deepseek41v`).  One
// picture is one block, in reading order:
//
//   [start] ([cell] x columns [newline]) x rows [end]        at most 1,024 rows of n_embd floats
//
// The engine does the rest (src/program/main.cpp, GEN key img=): it puts the rows at the block's positions, routes
// them with the image router bias and gives them no Engram rows.
//
// This program is built from its OWN llama.cpp checkout (third_party/llama.cpp-mtmd, src/vision/CMakeLists.txt):
// the engine's pinned GGML predates the V4.1 projector, and moving that pin would change the engine's kernels.
//
//   mantic-vision --mmproj <projector.gguf> --model <the model's first GGUF shard> [--threads N]
//
// Resident: prints "READY <n_embd> <projector type>", then per stdin line
//   ENC <image file> <output file>   ->  "OK <rows> <ms>"  or  "ERR <message>"
//   QUIT
// The output file is int32 {'MVR1', rows, n_embd, 0} then float32 [rows][n_embd].  The text model is opened
// vocab-only (no weights): mtmd wants it for the marker's tokens.  The encoder runs on the CPU.
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <unistd.h>

namespace {

constexpr int32_t kRowsMagic = 0x3152564D;   // "MVR1", little-endian

void quiet_log(ggml_log_level level, const char* text, void*) {
    if (level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

void reply(const std::string& line) {
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

// "ENC <image> <out>": the image path ends at the last " " before the output path (the server writes paths
// without spaces; a person calling the tool by hand might not)
bool parse_enc(const std::string& line, std::string& image, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t space = rest.rfind(' ');
    if (space == std::string::npos || space == 0) return false;
    image = rest.substr(0, space);
    out = rest.substr(space + 1);
    return !image.empty() && !out.empty();
}

// a string or number of the projector's metadata ("" / 0 when it has none)
std::string gguf_text(const gguf_context* g, const char* key) {
    const int64_t k = g ? gguf_find_key(g, key) : -1;
    return k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_STRING ? gguf_get_val_str(g, k) : "";
}

int gguf_number(const gguf_context* g, const char* key) {
    const int64_t k = g ? gguf_find_key(g, key) : -1;
    return k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_UINT32 ? (int) gguf_get_val_u32(g, k) : 0;
}

// The text model is opened for its vocabulary only, but llama.cpp opens every part a split model names, and a
// Mantic pack's model is split six ways, its sixth part a link that only the engine's shard list resolves.  Its
// first part holds the metadata and no tensor, so a copy of it without the split keys is a whole model to the
// loader: written to `dir`, the caller removes it.  "" and `path` unchanged when it is not split; "" with `err`
// set on a failure.
std::string vocabulary_copy(const std::string& path, const std::string& dir, std::string& err) {
    const gguf_init_params params{true, nullptr};
    gguf_context* g = gguf_init_from_file(path.c_str(), params);
    if (!g) { err = "cannot read " + path; return ""; }
    std::string out;
    if (gguf_find_key(g, "split.count") >= 0) {
        if (gguf_get_n_tensors(g) != 0) {
            err = path + " is a split model whose first part holds tensors: pass a whole model";
        } else {
            for (const char* key : {"split.no", "split.count", "split.tensors.count"})
                if (gguf_find_key(g, key) >= 0) gguf_remove_key(g, key);
            out = dir + "/mantic-vision-vocabulary-" + std::to_string((long long) getpid()) + ".gguf";
            if (!gguf_write_to_file(g, out.c_str(), true)) {
                err = "cannot write " + out;
                out.clear();
            }
        }
    }
    gguf_free(g);
    return out;
}

// one picture -> its rows file.  "" on success, else what failed.
std::string encode(mtmd_context* ctx, int n_embd, const std::string& image, const std::string& out, int& rows) {
    mtmd_helper_bitmap_wrapper picture = mtmd_helper_bitmap_init_from_file(ctx, image.c_str(), false,
                                                                           mtmd_helper_init_opt_default());
    if (!picture.bitmap) return "cannot read the image " + image;
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const std::string marker = mtmd_default_marker();
    const mtmd_input_text text{marker.c_str(), marker.size(), false, true};
    const mtmd_bitmap* bitmaps[1] = {picture.bitmap};
    std::string err;
    const mtmd_input_chunk* block = nullptr;
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) err = "the image could not be preprocessed";
    for (size_t c = 0; err.empty() && c < mtmd_input_chunks_size(chunks); ++c) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) block = chunk;
    }
    if (err.empty() && !block) err = "the encoder made no image block";
    if (err.empty() && mtmd_encode_chunk(ctx, block) != 0) err = "the vision encoder failed";
    if (err.empty()) {
        rows = (int) mtmd_input_chunk_get_n_tokens(block);
        const float* embd = mtmd_get_output_embd(ctx);
        if (rows <= 0 || embd == nullptr) err = "the vision encoder returned no rows";
        // written under another name and renamed: a reader never sees half a file
        const std::string partial = out + ".part";
        FILE* f = err.empty() ? std::fopen(partial.c_str(), "wb") : nullptr;
        if (err.empty() && !f) err = "cannot write " + out;
        if (f) {
            const int32_t header[4] = {kRowsMagic, rows, n_embd, 0};
            const bool ok = std::fwrite(header, sizeof header, 1, f) == 1 &&
                            std::fwrite(embd, sizeof(float) * (size_t) n_embd, (size_t) rows, f) == (size_t) rows;
            if (std::fclose(f) != 0 || !ok || std::rename(partial.c_str(), out.c_str()) != 0) {
                std::remove(partial.c_str());
                err = "short write to " + out;
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(picture.bitmap);
    if (picture.video_ctx) mtmd_helper_video_free(picture.video_ctx);
    return err;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model;
    int threads = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty() || model.empty()) {
        std::fprintf(stderr, "usage: mantic-vision --mmproj <projector.gguf> --model <model.gguf> [--threads N]\n");
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);
    llama_backend_init();

    // the projector's own description: its output width is the model's input width, and only V4.1's is served
    int n_embd = 0;
    std::string kind;
    {
        const gguf_init_params params{true, nullptr};
        gguf_context* g = gguf_init_from_file(mmproj.c_str(), params);
        n_embd = gguf_number(g, "clip.vision.projection_dim");
        kind = gguf_text(g, "clip.projector_type");
        if (g) gguf_free(g);
    }
    if (n_embd <= 0 || kind.empty()) { reply("ERR " + mmproj + " is not a vision projector"); return 1; }
    if (kind != "deepseek41v") { reply("ERR the projector is '" + kind + "', not DeepSeek V4.1's (deepseek41v)"); return 1; }

    std::string err;
    const char* tmp = std::getenv("TMPDIR");
    const std::string vocabulary = vocabulary_copy(model, tmp && tmp[0] ? tmp : "/tmp", err);
    if (!err.empty()) { reply("ERR " + err); return 1; }
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* text = llama_model_load_from_file(vocabulary.empty() ? model.c_str() : vocabulary.c_str(), mp);
    if (!vocabulary.empty()) std::remove(vocabulary.c_str());
    if (!text) { reply("ERR cannot open the text model " + model); return 1; }

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.print_timings = false;
    cp.warmup = false;
    if (threads > 0) cp.n_threads = threads;
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), text, cp);
    if (!ctx || !mtmd_support_vision(ctx)) { reply("ERR cannot load the vision encoder " + mmproj); return 1; }
    reply("READY " + std::to_string(n_embd) + " " + kind);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string image, out;
        if (!parse_enc(line, image, out)) { reply("ERR expected: ENC <image> <output>"); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        int rows = 0;
        const std::string err = encode(ctx, n_embd, image, out, rows);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        char ok[64];
        std::snprintf(ok, sizeof ok, "OK %d %.0f", rows, ms);
        reply(err.empty() ? ok : "ERR " + err);
    }
    mtmd_free(ctx);
    llama_model_free(text);
    llama_backend_free();
    return 0;
}
