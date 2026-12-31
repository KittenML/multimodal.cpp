#pragma once

#include <istream>
#include <string>

namespace mm {

// Reads on in a log that another program still writes, opened as binary. True when `line` is a whole line, without its
// end; until then `line` keeps what there is of it for the next call.
inline bool next_line(std::istream& log, std::string& line) {
    std::string part;
    std::getline(log, part);
    line += part;
    if (log.good()) {
        if (line.ends_with('\r')) line.pop_back();
        return true;
    }
    log.clear();
    log.seekg(log.tellg());  // Apple's C++ library otherwise never sees what is written after the end was reached
    return false;
}

}  // namespace mm
