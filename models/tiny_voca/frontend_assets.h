#pragma once

#include "g2p_word.h"
#include "homographs.h"

namespace mm_tiny_voca {

G2PWordTables load_g2p_tables(const Pack& pack);
std::vector<HomographRule> read_homograph_rules(std::string_view text);

}  // namespace mm_tiny_voca
