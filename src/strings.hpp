#pragma once

#include <string_view>

namespace pi {

// "layers.2" before "layers.10": digit runs compare as numbers.
inline bool naturalLess(std::string_view a, std::string_view b) {
    size_t i = 0, j = 0;
    const auto isDigit = [](char c) { return c >= '0' && c <= '9'; };
    while (i < a.size() && j < b.size()) {
        if (isDigit(a[i]) && isDigit(b[j])) {
            const size_t si = i, sj = j;
            while (i < a.size() && isDigit(a[i])) i++;
            while (j < b.size() && isDigit(b[j])) j++;
            std::string_view na = a.substr(si, i - si), nb = b.substr(sj, j - sj);
            while (na.size() > 1 && na[0] == '0') na.remove_prefix(1);
            while (nb.size() > 1 && nb[0] == '0') nb.remove_prefix(1);
            if (na.size() != nb.size()) return na.size() < nb.size();
            if (na != nb) return na < nb;
        } else {
            if (a[i] != b[j]) return a[i] < b[j];
            i++;
            j++;
        }
    }
    return a.size() - i < b.size() - j;
}

} // namespace pi
