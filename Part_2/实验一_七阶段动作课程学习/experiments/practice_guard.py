"""Keep accepted policy updates close to a validated policy on its own successful trajectories."""
from copy import deepcopy
import hashlib
import torch
from torch.distributions import Normal, kl_divergence


class PracticeGuard:
    def __init__(self, policy, agent_index, teacher, records):
        teacher_net = deepcopy(policy)
        data = torch.load(teacher, map_location='cpu')
        teacher_net.load_state_dict(data['policies'][agent_index])
        digest = hashlib.sha256(teacher.read_bytes()).hexdigest()
        collected = [torch.load(path, map_location='cpu') for path in records]
        if not all(record['teacher_sha256'] == digest for record in collected):
            raise ValueError('Self-practice does not match the reference policy')
        generator = torch.Generator().manual_seed(718100 + agent_index)
        blocks = []
        for phase, count in [('start', 512), ('walk', 1536)]:
            source = torch.cat([r['agents'][agent_index][phase] for r in collected])
            if not len(source):
                raise ValueError('Empty practice phase: ' + phase)
            # Sample each phase evenly so short start-up states retain influence.
            order = torch.randperm(len(source), generator=generator)
            blocks.append(source[order.repeat((count+len(order)-1)//len(order))[:count]])
        self.inputs = torch.cat(blocks).to(next(policy.parameters()).device)
        with torch.no_grad():
            reference = teacher_net.distribution(self.inputs)
            self.mean = reference.mean.clone()
            self.std = reference.stddev.clone()
        self.max_batches = 12
        self.accepted = self.rejected = 0
        self.last_kl = (0., 0.)

    def divergence(self, policy, indices):
        reference = Normal(self.mean[indices], self.std[indices])
        return kl_divergence(reference, policy.distribution(self.inputs[indices])).mean(-1)

    def penalty(self, policy):
        ids = torch.randint(len(self.inputs), (256,), device=self.inputs.device)
        return self.divergence(policy, ids).mean()

    def update(self, policy, optimizer, train, *args):
        before = deepcopy(policy.state_dict())
        adam = deepcopy(optimizer.state_dict())
        metrics = train(policy, optimizer, *args, guard=self)
        with torch.no_grad():
            kl = self.divergence(policy, slice(None))
            self.last_kl = (kl[:512].mean().item(), kl[512:].mean().item())
        if not torch.isfinite(kl).all() or max(self.last_kl) > .08:
            policy.load_state_dict(before)
            optimizer.load_state_dict(adam)
            self.rejected += 1
            self.max_batches = max(1, self.max_batches//2)
        else:
            self.accepted += 1
            self.max_batches = min(12, self.max_batches+1)
        return metrics
