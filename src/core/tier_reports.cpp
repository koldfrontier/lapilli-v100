// src/core/tier_reports.cpp - a session's reports over its expert tiers (Lapilli-m5n port: written for lapilli's base,
// whose ExpertTier reports through expert_map() and has no expert_pairs()).
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/expert_map.hpp"
#include "basalt/program/expert_spill.hpp"

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        for (const ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    total = 0;
    homes.clear();
    routed.clear();
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        int64_t c_total = 0;
        std::vector<uint8_t> c_homes;
        std::vector<uint32_t> c_routed;
        t->expert_map(c_total, c_homes, c_routed);
        if (c_total <= 0) continue;
        total += c_total;
        homes.insert(homes.end(), c_homes.begin(), c_homes.end());
        routed.insert(routed.end(), c_routed.begin(), c_routed.end());
        any = true;
    }
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += t->gpu_slots();
        primary += t->slots();
        ram_mib += (int64_t) (t->ram_bytes() >> 20);
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

}  // namespace basalt::core