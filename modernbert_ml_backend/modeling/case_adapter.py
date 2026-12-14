"""Document-level classification with local and cross-window attention."""
import torch
from torch import nn
from modeling.evidence_fusion import Heads


def pool(values, scores, groups, count):
    scores = scores.flatten()
    maxima = scores.new_full((count,), -torch.inf)
    maxima.scatter_reduce_(0, groups, scores.detach(), 'amax')
    weights = (scores - maxima[groups]).exp()
    weights = weights / scores.new_zeros(count).index_add_(0, groups, weights)[groups]
    return values.new_zeros(count, values.shape[1]).index_add_(0, groups, values * weights[:,None])


class CaseAdapter(nn.Module):
    def __init__(self, width, evidence, mode, hidden=64):
        super().__init__()
        self.mode = mode
        self.adapter = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,hidden),nn.GELU())
        self.local = nn.Linear(hidden,1)
        self.window = nn.Linear(hidden,1)
        self.combine = nn.Sequential(nn.Linear(3*hidden,hidden),nn.GELU(),nn.LayerNorm(hidden))
        self.evidence = nn.Sequential(nn.Linear(evidence,hidden),nn.GELU(),nn.LayerNorm(hidden))
        self.gate = nn.Linear(2*hidden,hidden)
        self.drop = nn.Dropout(.25)
        self.head = Heads(hidden,4,4,4,hierarchical=mode in ('hierarchy','combined'))

    def forward(self, batch):
        blocks, owners, windows, documents, evidence = batch
        features = self.adapter(blocks)
        cls, mean = features[windows], features[windows+1]
        if self.mode in ('attention','combined'):
            local = pool(features,self.local(features),owners,len(windows))
            text = self.combine(torch.cat([cls,mean,local],1))
            text = pool(text,self.window(text),documents,len(evidence))
        else:
            text = pool(cls,cls.new_zeros(len(cls)),documents,len(evidence))
        if self.mode in ('fusion','combined'):
            structured = self.evidence(evidence)
            gate = self.gate(torch.cat([text,structured],1)).sigmoid()
            text = gate*text + (1-gate)*structured
        return self.head(self.drop(text))['case']
