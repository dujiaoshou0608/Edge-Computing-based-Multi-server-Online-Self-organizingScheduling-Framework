import torch
import torch.nn as nn
import torch.nn.functional as F


class Greedy(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, log_p):
        return torch.argmax(log_p, dim=1).long()


class Sampling(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, log_p):
        return torch.multinomial(log_p.exp(), 1).long().squeeze(1)


class ActorNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Use the configured input feature dimension when available.
        input_dim = getattr(cfg, "input_dim", 6)

        self.input_dim = input_dim

        self.Embedding = nn.Linear(input_dim, cfg.embed, bias=False)
        self.Encoder = nn.LSTM(
            input_size=cfg.embed,
            hidden_size=cfg.hidden,
            batch_first=True
        )
        self.Decoder = nn.LSTM(
            input_size=cfg.embed,
            hidden_size=cfg.hidden,
            batch_first=True
        )

        self.Vec = nn.Parameter(torch.FloatTensor(cfg.embed))
        self.Vec2 = nn.Parameter(torch.FloatTensor(cfg.embed))

        self.W_q = nn.Linear(cfg.hidden, cfg.hidden, bias=True)
        self.W_ref = nn.Conv1d(cfg.hidden, cfg.hidden, 1, 1)

        self.W_q2 = nn.Linear(cfg.hidden, cfg.hidden, bias=True)
        self.W_ref2 = nn.Conv1d(cfg.hidden, cfg.hidden, 1, 1)

        self.dec_input = nn.Parameter(torch.FloatTensor(cfg.embed))

        self._initialize_weights(cfg.init_min, cfg.init_max)

        self.clip_logits = cfg.clip_logits
        self.softmax_T = cfg.softmax_T
        self.n_glimpse = cfg.n_glimpse

        self.task_selecter = {
            'greedy': Greedy(),
            'sampling': Sampling()
        }.get(cfg.decode_type, None)

    def _initialize_weights(self, init_min=-0.08, init_max=0.08):
        for param in self.parameters():
            nn.init.uniform_(param.data, init_min, init_max)

    def forward(self, raw_input, device):
        """
        Generate a task ordering from the actor network.

        Args:
            raw_input: Tensor with shape (batch, task_n, feature_dim).
        """

        batch, task_n, feature_dim = raw_input.size()

        if feature_dim != self.input_dim:
            raise ValueError(
                f"Input feature dimension mismatch! "
                f"Model expects {self.input_dim}, "
                f"but got {feature_dim}"
            )

        embed_enc_inputs = self.Embedding(raw_input)
        embed = embed_enc_inputs.size(2)

        mask = torch.zeros((batch, task_n), device=device)

        enc_h, (h, c) = self.Encoder(embed_enc_inputs, None)
        ref = enc_h

        pi_list = []
        log_ps = []


        dec_input = self.dec_input.unsqueeze(0).repeat(batch, 1).unsqueeze(1).to(device)

        for _ in range(task_n):
            _, (h, c) = self.Decoder(dec_input, (h, c))
            query = h.squeeze(0)

            for _ in range(self.n_glimpse):
                query = self.glimpse(query, ref, mask)

            logits = self.pointer(query, ref, mask)
            log_p = torch.log_softmax(logits, dim=-1)

            next_node = self.task_selecter(log_p)

            dec_input = torch.gather(
                input=embed_enc_inputs,
                dim=1,
                index=next_node.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, embed)
            )

            pi_list.append(next_node)
            log_ps.append(log_p)

            mask += torch.zeros((batch, task_n), device=device).scatter_(
                dim=1,
                index=next_node.unsqueeze(1),
                value=1
            )

        pi = torch.stack(pi_list, dim=1)
        ll = self.get_log_likelihood(torch.stack(log_ps, 1), pi)

        return pi, ll

    def glimpse(self, query, ref, mask, inf=1e8):
        u1 = self.W_q(query).unsqueeze(-1).repeat(1, 1, ref.size(1))
        u2 = self.W_ref(ref.permute(0, 2, 1))
        V = self.Vec.unsqueeze(0).unsqueeze(0).repeat(ref.size(0), 1, 1)

        u = torch.bmm(V, torch.tanh(u1 + u2)).squeeze(1)
        u = u - inf * mask

        a = F.softmax(u / self.softmax_T, dim=1)
        d = torch.bmm(u2, a.unsqueeze(2)).squeeze(2)

        return d

    def pointer(self, query, ref, mask, inf=1e8):
        u1 = self.W_q2(query).unsqueeze(-1).repeat(1, 1, ref.size(1))
        u2 = self.W_ref2(ref.permute(0, 2, 1))
        V = self.Vec2.unsqueeze(0).unsqueeze(0).repeat(ref.size(0), 1, 1)

        u = torch.bmm(V, self.clip_logits * torch.tanh(u1 + u2)).squeeze(1)
        u = u - inf * mask

        return u

    def get_log_likelihood(self, _log_p, pi):
        log_p = torch.gather(_log_p, dim=2, index=pi[:, :, None])
        return torch.sum(log_p.squeeze(-1), 1)
