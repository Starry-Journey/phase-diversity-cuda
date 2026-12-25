#pragma once

#include <string>
#include <vector>

#include "pd/status.hpp"
#include "pd/types.hpp"

namespace pd {

struct NollTerm {
    int n = 0;
    int m = 0;
};

// Noll j -> (n, m) using the standard rule (j >= 1): inside shell n the |m|
// values ascend (0,2,2,4,4.. for even n; 1,1,3,3.. for odd n) and the sign is
// + for even j, - for odd j.  With the basis convention below this means
// "even j uses cos, odd j uses sin".
NollTerm noll_to_nm(int j);

// Noll/OSA normalised Zernike: m == 0 -> sqrt(n+1), m != 0 -> sqrt(2(n+1)).
// m > 0 uses cos(m*theta), m < 0 uses sin(|m|*theta).
double zernike_value(int n, int m, double rho, double theta);

// "N4" .. "N15" plus the legacy aliases Z4 -> N4, Z8 -> N8, Z9 -> N7.
Status parse_term_label(const std::string& label, int& noll_j);
const char* noll_label(int noll_j);

// "N4=0.1,N7=-0.05" (missing terms are zero).  Rejects unknown labels,
// duplicates and non-finite values.
Status parse_coeffs(const std::string& spec, Coeffs& out);
std::string coeffs_to_string(const Coeffs& coeffs);

}  // namespace pd
