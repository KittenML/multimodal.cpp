// A runner's log is read while the runner writes it.
#include "log_lines.h"

#include <filesystem>
#include <fstream>
#include <iostream>

namespace {

// A file that stays at its end until someone seeks in it, as Apple's C++ library has it.
struct StickyFile : std::filebuf {
    bool ended = false;
    int_type underflow() override {
        const auto next = ended ? traits_type::eof() : std::filebuf::underflow();
        ended = traits_type::eq_int_type(next, traits_type::eof());
        return next;
    }
    pos_type seekoff(off_type off, std::ios::seekdir way, std::ios::openmode which) override {
        ended = false;
        return std::filebuf::seekoff(off, way, which);
    }
    pos_type seekpos(pos_type pos, std::ios::openmode which) override {
        ended = false;
        return std::filebuf::seekpos(pos, which);
    }
};

template <class File>
bool reads_on(const char* name) {
    const auto path = std::filesystem::temp_directory_path() / (std::string("mm-log-lines-") + name);
    std::ofstream log(path, std::ios::binary);
    File file;
    if (!log || !file.open(path, std::ios::in | std::ios::binary)) {
        std::cerr << name << ": cannot open " << path << '\n';
        return false;
    }
    std::istream input(&file);
    std::string line;
    bool good = true;
    const auto expect = [&](const char* written, bool whole, const std::string& wanted) {
        log << written << std::flush;
        const bool got = mm::next_line(input, line);
        if (got != whole || line != wanted) {
            std::cerr << name << ": after \"" << written << "\" got " << got << " \"" << line << "\", not \"" << wanted << "\"\n";
            good = false;
        }
        if (got) line.clear();
    };
    expect("", false, "");
    expect("one\ntw", true, "one");
    expect("", false, "tw");
    expect("", false, "tw");
    expect("o\r\n\nfour\n", true, "two");
    expect("", true, "");
    expect("", true, "four");
    expect("", false, "");
    expect("five\n", true, "five");
    file.close();
    log.close();
    std::filesystem::remove(path);
    return good;
}

}  // namespace

int main() {
    const bool plain = reads_on<std::filebuf>("plain"), sticky = reads_on<StickyFile>("sticky");
    return plain && sticky ? 0 : 1;
}
