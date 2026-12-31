// While it lives, tts08 loads the decoder's weights ("decoder/<name>") from a GGUF pack. The path is only the key.
#pragma once

#include "engine/weights_loader.hpp"  // tts08 set_weight_source
#include "pack_file.h"

namespace mithi {

class DecoderSource {
 public:
    DecoderSource(std::string path, GgufPack* pack) : path_(std::move(path)) {
        set_weight_source(path_, [pack](const std::string& name, std::vector<int32_t>& shape, std::vector<uint8_t>& bytes) {
            const auto it = pack->table.tensors.find("decoder/" + name);
            if (it == pack->table.tensors.end()) return false;
            shape.assign(it->second.shape.begin(), it->second.shape.end());
            bytes.resize(it->second.nbytes);
            pack->read(it->second, bytes.data());
            return true;
        });
    }
    ~DecoderSource() { set_weight_source(path_, {}); }
    DecoderSource(const DecoderSource&) = delete;
    DecoderSource& operator=(const DecoderSource&) = delete;

 private:
    std::string path_;
};

}  // namespace mithi
