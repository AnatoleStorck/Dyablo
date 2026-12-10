#pragma once

#include <array>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "utils/misc/Dyablo_assert.h"

namespace dyablo {
namespace PRISM {

/// Elements with PRISM tabulated data (gizmo_rtz initialize_elements) : symbol and atomic number
inline const std::vector<std::pair<std::string, int>> network_elements = {
  { "H",  1}, {"He",  2}, { "C",  6}, { "N",  7}, { "O",  8},
  {"Ne", 10}, {"Mg", 12}, {"Si", 14}, { "S", 16}, {"Fe", 26}
};

inline std::string int2roman(int num) {
    std::vector<std::pair<int, std::string>> value_symbols = {
        {1000, "M"}, {900, "CM"}, {500, "D"}, {400, "CD"},
        {100, "C"}, {90, "XC"}, {50, "L"}, {40, "XL"},
        {10, "X"}, {9, "IX"}, {5, "V"}, {4, "IV"},
        {1, "I"}
    };

    std::string roman;
    for (const auto& [value, symbol] : value_symbols) {
        while (num >= value) {
            roman += symbol;
            num -= value;
        }
    }
    return roman;
}

/**
 * Map the ions of cooling/ions (H_I,H_II,H2,He_I,...) to the slots of the solver's ion fractions.
 *
 * The slots of an element are its ionization stages from the neutral one, then H2 for hydrogen
 * (slot 2, after H_II). The ions listed for an element must be its first slots : its highest
 * stages can be left out to reduce the network.
 *
 * Fills, for each atomic number Z :
 *  - ions2passive[Z] : index in `fields` of slot 0 of the element (-1 if it is not in the network),
 *    slot j being at index ions2passive[Z] + j
 *  - nions_and_molecules[Z] : number of slots listed for the element
 * and `fields`, the passive scalar of each listed ion : f<ion> (fH_I, fH2, ...), which holds the ion
 * mass density rho * X_elem * x_ion (see PassiveScalar_IC_constant_metallicity).
 **/
template< size_t N >
void parse_ion_network(
    const std::vector<std::string>& ions,
    bool include_H2,
    std::array<int, N>& ions2passive,
    std::array<int, N>& nions_and_molecules,
    std::vector<std::string>& fields
) {
    std::set<std::string> listed;
    for (std::string ion : ions) {
        // Trim whitespace
        ion.erase(ion.find_last_not_of(" \n\r\t") + 1);
        ion.erase(0, ion.find_first_not_of(" \n\r\t"));
        if (ion == "CO") continue; // CO is tracked in nCO
        const bool inserted = listed.insert(ion).second;
        DYABLO_ASSERT_HOST_RELEASE(inserted, "PRISM: ion `" << ion << "` is listed twice in cooling/ions");
    }

    ions2passive.fill(-1);
    nions_and_molecules.fill(0);
    fields.clear();
    for (const auto& [symbol, Z] : network_elements) {
        std::vector<std::string> slots;
        for (int stage = 1; stage <= Z + 1; stage++)
            slots.push_back(symbol + "_" + int2roman(stage));
        if (Z == 1 && include_H2)
            slots.push_back("H2");

        // The listed slots of the element must be its first ones
        int n = 0;
        while (n < (int)slots.size() && listed.erase(slots[n]))
            n++;
        for (int j = n + 1; j < (int)slots.size(); j++)
            DYABLO_ASSERT_HOST_RELEASE(!listed.count(slots[j]),
                "PRISM: cooling/ions has `" << slots[j] << "` but not `" << slots[n]
                << "`: the ions of an element must be its first stages (from the neutral one, then H2)");

        if (n == 0) continue; // Element not in the network
        ions2passive[Z] = fields.size();
        nions_and_molecules[Z] = n;
        for (int j = 0; j < n; j++)
            fields.push_back("f" + slots[j]);
    }

    DYABLO_ASSERT_HOST_RELEASE(listed.empty(), "PRISM: unknown ion `" << *listed.begin() << "` in cooling/ions");

    // If running with H2, make sure it is included
    if (include_H2)
        DYABLO_ASSERT_HOST_RELEASE(nions_and_molecules[1] == 3, "PRISM: H2 is included but H_I, H_II and H2 are not all in cooling/ions");
}

} // namespace PRISM
} // namespace dyablo
