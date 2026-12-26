"""Block [3] of the proposal: Low-Rank Residual Concept Graph (Res-CG), v1 and v4.

Inserted between MCSAF and the linear classifier. The linear head of MVP-CBM
treats the concepts as independent; Res-CG lets active concepts send signed
messages to the others through an auditable relation matrix

    A = (U V^T) * (1 - I)                      (rank r, no self-loops)
    c' = c + gamma * ReLU(c) A                 (row i of A: messages sent by concept i)

U, V are 30 x r and gamma is a scalar: 30*8*2 + 1 = 481 parameters for BUSI.
V starts at zero, so A = 0 and the model is exactly MVP-CBM at step 0.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResConceptGraph(nn.Module):
    def __init__(self, num_concepts, rank=8, init_std=0.1):
        super().__init__()
        self.num_concepts = num_concepts
        self.U = nn.Parameter(torch.randn(num_concepts, rank) * init_std)
        self.V = nn.Parameter(torch.zeros(num_concepts, rank))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.register_buffer('off_diag', 1.0 - torch.eye(num_concepts))

    def relation(self):
        """Signed concept-to-concept relation matrix A, shape [C, C]."""
        return (self.U @ self.V.t()) * self.off_diag

    def forward(self, concept_scores):
        # concept_scores: [B, C]; only active (positive) concepts send messages.
        message = F.relu(concept_scores) @ self.relation()
        return concept_scores + self.gamma * message


class ResConceptGraphV4(nn.Module):
    """Res-CG v4 (final Block 3): normalised residual concept graph.

    Same position as v1 (MCSAF output -> classifier). v1 sends almost no messages
    on BUSI: MCSAF scores are mostly negative, so ReLU(c) = 0, and they vary very
    little across images (std ~0.018), so the linear head barely learns.
    v4 standardises the scores per concept, z = BN(c) (batch stats, no affine), and
    restores their scale with a learnable affine h = a * z + b, initialised from the
    first training batch so that h = c at step 0 (ActNorm-style). Messages come from
    ReLU(z), so about half the concepts are active:

        c' = h + gamma * ReLU(z) A,      A = (U V^T) * (1 - I),  V = 0 at init

    At step 0 the block is the identity, so the model starts as MVP-CBM.
    30 concepts, rank 8: a, b (60) + U, V (480) + gamma (1) = 541 parameters.
    """

    def __init__(self, num_concepts, rank=8, init_std=0.1):
        super().__init__()
        n = num_concepts
        self.bn = nn.BatchNorm1d(n, affine=False)
        self.scale = nn.Parameter(torch.ones(n))
        self.shift = nn.Parameter(torch.zeros(n))
        self.register_buffer('initialised', torch.tensor(0, dtype=torch.uint8))
        self.U = nn.Parameter(torch.randn(n, rank) * init_std)
        self.V = nn.Parameter(torch.zeros(n, rank))
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.register_buffer('off_diag', 1.0 - torch.eye(n))

    def relation(self):
        """Signed concept-to-concept relation matrix A, shape [C, C]."""
        return (self.U @ self.V.t()) * self.off_diag

    def forward(self, c):
        if self.training and not bool(self.initialised):
            with torch.no_grad():  # data-dependent init: h = c on the first batch
                self.scale.copy_(c.std(0, unbiased=False).clamp_min(1e-3))
                self.shift.copy_(c.mean(0))
                self.initialised.fill_(1)
        z = self.bn(c)
        h = z * self.scale + self.shift
        return h + self.gamma * (F.relu(z) @ self.relation())
