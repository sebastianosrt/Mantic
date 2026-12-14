// A request's image rows (src/program/image_rows.hpp): the files' headers, the prompt's image positions, loading
// only the pictures a request reads, and the row at a position.
#include "../src/program/image_rows.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include <vector>

using mantic::program::ImageRows;

namespace {

constexpr int kEmbd = 4;
std::string dir;

// a rows file of `rows` rows whose values are base + row (every column)
std::string write_rows(const char* name, int rows, float base, int embd = kEmbd, int32_t magic = ImageRows::kMagic,
                       int drop = 0) {
    const std::string path = dir + "/" + name;
    FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const int32_t h[4] = {magic, rows, embd, 0};
    std::fwrite(h, sizeof h, 1, f);
    std::vector<float> v((size_t) rows * embd);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < embd; ++c) v[(size_t) r * embd + c] = base + (float) r;
    if (!v.empty()) std::fwrite(v.data(), sizeof(float), v.size() - (size_t) drop, f);
    std::fclose(f);
    return path;
}

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "image_rows_test: %s\n", what);
        std::abort();
    }
}

}  // namespace

int main() {
    char tmpl[] = "/tmp/image_rows_test.XXXXXX";
    expect(mkdtemp(tmpl) != nullptr, "mkdtemp");
    dir = tmpl;
    const std::string a = write_rows("a", 3, 100.0f), b = write_rows("b", 2, 200.0f);
    std::string err;

    {   // two pictures: text, picture a (3 rows), text, picture b (2 rows), text
        ImageRows im;
        expect(im.open({a, b}, kEmbd, err), "open two files");
        expect(im.rows() == 5, "five rows");
        const std::vector<int32_t> prompt = {7, -11, -12, -13, 8, 9, -21, -22, 10};
        expect(im.bind(prompt, err), "bind");
        expect(im.load(0, err), "load all");
        expect(im.row(0) == nullptr && im.row(4) == nullptr && im.row(8) == nullptr, "text positions have no row");
        expect(im.row(1) != nullptr && im.row(1)[0] == 100.0f, "a's first row");
        expect(im.row(3) != nullptr && im.row(3)[3] == 102.0f, "a's last row");
        expect(im.row(6) != nullptr && im.row(6)[0] == 200.0f, "b's first row");
        expect(im.row(7) != nullptr && im.row(7)[2] == 201.0f, "b's last row");
        expect(im.row(9) == nullptr && im.row(-1) == nullptr, "outside the prompt");
    }
    {   // a kept conversation spares the prompt through picture a: only b is loaded
        ImageRows im;
        expect(im.open({a, b}, kEmbd, err), "open");
        expect(im.bind({7, -11, -12, -13, 8, 9, -21, -22, 10}, err), "bind");
        expect(im.load(5, err), "load from 5");
        expect(im.row(2) == nullptr, "a is not loaded");
        expect(im.row(6) != nullptr && im.row(6)[0] == 200.0f, "b is loaded");
    }
    {   // spared to the middle of picture a: a is loaded (its last rows are read)
        ImageRows im;
        expect(im.open({a, b}, kEmbd, err), "open");
        expect(im.bind({7, -11, -12, -13, 8, 9, -21, -22, 10}, err), "bind");
        expect(im.load(3, err), "load from 3");
        expect(im.row(3) != nullptr && im.row(3)[0] == 102.0f, "a's last row, loaded");
    }
    {   // the prompt's image positions and the files' rows disagree
        ImageRows im;
        expect(im.open({a, b}, kEmbd, err), "open");
        expect(!im.bind({7, -11, -12, -13, 8, -21, 10}, err), "too few image positions");
        expect(!im.bind({7, -11, -12, -13, 8, -21, -22, -23, 10}, err), "too many image positions");
    }
    {   // an agent's conversation: many pictures, every one read (the old bound was 16)
        std::vector<std::string> files;
        std::vector<int32_t> prompt;
        for (int k = 0; k < 40; ++k) {
            files.push_back(write_rows(("many" + std::to_string(k)).c_str(), 2, 1000.0f * k));
            prompt.insert(prompt.end(), {5, -(k * 2 + 2), -(k * 2 + 3)});
        }
        prompt.push_back(6);
        ImageRows im;
        expect(im.open(files, kEmbd, err), "open forty files");
        expect(im.bind(prompt, err) && im.load(0, err), "bind and load forty");
        expect(im.row(1) != nullptr && im.row(1)[0] == 0.0f, "the first picture's first row");
        expect(im.row(119) != nullptr && im.row(119)[0] == 39001.0f, "the last picture's last row");
        // (a mapped file stays readable once the server's cache deletes it)
        for (const std::string& f : files) std::remove(f.c_str());
        expect(im.row(118) != nullptr && im.row(118)[1] == 39000.0f, "a deleted file's rows, mapped");
    }
    {   // a prompt cannot end inside a picture
        ImageRows im;
        expect(im.open({b}, kEmbd, err), "open");
        expect(!im.bind({7, 8, -21, -22}, err), "ends in an image");
        expect(im.bind({7, 8, -21, -22, 9}, err), "text after it");
    }
    {   // files that are refused
        ImageRows im;
        expect(!im.open({}, kEmbd, err), "no file");
        expect(!im.open({dir + "/missing"}, kEmbd, err), "missing file");
        expect(!im.open({write_rows("w", 2, 0.0f, kEmbd + 1)}, kEmbd, err), "another width");
        expect(!im.open({write_rows("m", 2, 0.0f, kEmbd, 0x12345678)}, kEmbd, err), "another magic");
        expect(!im.open({write_rows("s", 2, 0.0f, kEmbd, ImageRows::kMagic, 1)}, kEmbd, err), "cut short");
        expect(!im.open({write_rows("z", 0, 0.0f)}, kEmbd, err), "no rows");
        expect(!im.open({write_rows("big", (int) ImageRows::kMaxRows + 1, 0.0f)}, kEmbd, err), "too many rows");
        std::vector<std::string> many(ImageRows::kMaxFiles + 1, a);
        expect(!im.open(many, kEmbd, err), "too many files");
        expect(im.empty(), "a refused open leaves nothing");
    }
    for (const char* name : {"a", "b", "w", "m", "s", "z", "big"}) std::remove((dir + "/" + name).c_str());
    rmdir(dir.c_str());
    std::puts("image_rows_test: ok");
    return 0;
}
