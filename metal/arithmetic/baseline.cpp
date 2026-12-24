// Get the existing pre-layout AFT1 arithmetic tree without running a second layout.
#define main existing_sim
#include "../../sim_cosmic_3d.cpp"
#undef main
#include <stdexcept>
int main(int argc, char **argv) {
    if (argc < 2 || std::string(argv[1]) != "tree")
        return existing_sim(argc, argv);
    if (argc != 5)
        return 2;
    std::ifstream src(argv[2], std::ios::binary);
    src.exceptions(std::ios::failbit | std::ios::badbit);
    AdjHeader h{};
    src.read((char *)&h, sizeof h);
    if (h.magic != 0x43574131)
        throw std::runtime_error("bad CSR");
    std::vector<uint64_t> off(h.n_nodes + 1);
    std::vector<uint32_t> adj(h.n_undir * 2), local(h.n_nodes);
    src.read((char *)off.data(), off.size() * 8);
    src.read((char *)adj.data(), adj.size() * 4);
    mera2::Level g;
    g.is_unit_w = true;
    for (uint32_t i = 0; i < h.n_nodes; i++)
        if (off[i + 1] > off[i]) {
            local[i] = g.mass.size();
            g.off.push_back(off[i]);
            g.mass.push_back(1.f + float(off[i + 1] - off[i]));
            g.cond.push_back(1.f);
        }
    g.N = g.mass.size();
    g.off.push_back(adj.size());
    for (auto i : adj)
        g.adj.push_back(local[i]);
    uint32_t seed = std::stoul(argv[3]);
    mera2::coarsen_l1(g, 1, 2, 1, seed, 28, mera2::Coupling{}, true);
    std::ofstream dst(argv[4], std::ios::binary);
    uint32_t header[] = {0x31544641u, g.N, uint32_t(g.tree.depth), seed};
    dst.write((char *)header, sizeof header);
    dst.write((char *)g.tree.code.data(), 8 * g.N);
    return dst ? 0 : 1;
}
