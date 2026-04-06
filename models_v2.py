import torch
import torch.nn as nn
import numpy as np

DOPANT_LIST = ["Al", "Co", "Fe", "Mg", "Mn", "Ni", "Ti", "Zr"]
N_DOPANTS   = len(DOPANT_LIST)
D_TO_IDX    = {d: i for i, d in enumerate(DOPANT_LIST)}

def encode_dopants(d1, d2, d3, l1, l2, l3):
    mh = np.zeros(N_DOPANTS)
    lv = np.zeros(N_DOPANTS)
    for d, l in [(d1, l1), (d2, l2), (d3, l3)]:
        if d in D_TO_IDX:
            idx = D_TO_IDX[d]
            mh[idx] = 1.0
            lv[idx] = l
    return mh, lv

class M3GNetMultiDopantPredictor(nn.Module):
    def __init__(self, m3gnet_potential, aux_dim=4, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.potential = m3gnet_potential
        self.energy_proj = nn.Linear(1, 64)
        self.dopant_mlp = nn.Sequential(
            nn.Linear(N_DOPANTS * 2, 64),
            nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.GELU(),
        )
        n_pairs = N_DOPANTS * (N_DOPANTS - 1) // 2
        self.synergy_mlp = nn.Sequential(
            nn.Linear(n_pairs, 64), nn.GELU(),
            nn.Linear(64, 32),      nn.GELU(),
        )
        trunk_in = 64 + 64 + 32 + aux_dim
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden_dim),            # 0
            nn.LayerNorm(hidden_dim),                   # 1
            nn.GELU(),                                  # 2
            nn.Dropout(dropout),                        # 3 
            nn.Linear(hidden_dim, 128),                 # 4
            nn.GELU(),                                  # 5
            nn.Dropout(dropout / 2),                    # 6  <-- Fixed
            nn.Linear(128, 64),                         # 7
            nn.GELU(),                                  # 8
        )
        self.head_cap   = nn.Linear(64, 1)
        self.head_ehull = nn.Linear(64, 1)

    def _pairwise(self, mh: torch.Tensor) -> torch.Tensor:
        pairs = [mh[:, i] * mh[:, j]
                 for i in range(N_DOPANTS) for j in range(i + 1, N_DOPANTS)]
        return torch.stack(pairs, dim=1)

    def forward(self, graphs, lattices, state_attrs, multihot, dop_levels, aux_feats):
        import dgl
        device = lattices.device
        batched_g = dgl.batch(graphs).to(device)
        
        sa_list = []
        for s in state_attrs:
            if s is not None:
                sa_list.append(s.float().to(device) if isinstance(s, torch.Tensor)
                               else torch.tensor(np.array(s), dtype=torch.float32).to(device))
        state_attr = torch.stack(sa_list) if sa_list else None
        
        energies = self.potential(batched_g, lattices, state_attr)[0]
        graph_feat = self.energy_proj(energies.view(-1, 1))
        d_feat = self.dopant_mlp(torch.cat([multihot, dop_levels], dim=1))
        s_feat = self.synergy_mlp(self._pairwise(multihot))
        
        x = torch.cat([graph_feat, d_feat, s_feat, aux_feats], dim=1)
        h = self.trunk(x)
        return self.head_cap(h).squeeze(1), self.head_ehull(h).squeeze(1)
