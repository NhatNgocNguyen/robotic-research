import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HID_SIZE = 256
OUT_FEATURES = 10


class CentralAttention1(nn.Module):
    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def __init__(
        self,
        state_size,
        action_size,
        no_agents,
        scan_size,
        hidden_dim=128,
        attend_heads=4,
        batch_size=256,
    ):
        super().__init__()
        assert hidden_dim % attend_heads == 0

        self.state_size = state_size
        self.action_size = action_size
        self.nagents = no_agents
        self.scan_size = scan_size
        self.attend_heads = attend_heads
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size

        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3),
            nn.ReLU(),
            nn.Flatten(),
        )
        test = np.ones((1, 1, scan_size))
        with torch.no_grad():
            n_features = self.conv(torch.as_tensor(test).float()).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Linear(256, OUT_FEATURES),
        )

        self.q1 = nn.Sequential(
            nn.Linear(2 * hidden_dim, HID_SIZE),
            nn.ReLU(),
            nn.Linear(HID_SIZE, HID_SIZE),
            nn.ReLU(),
            nn.Linear(HID_SIZE, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(2 * hidden_dim, HID_SIZE),
            nn.ReLU(),
            nn.Linear(HID_SIZE, HID_SIZE),
            nn.ReLU(),
            nn.Linear(HID_SIZE, 1),
        )

        self.conv.apply(self.init_weights)
        self.fc.apply(self.init_weights)
        self.q1.apply(self.init_weights)
        self.q2.apply(self.init_weights)

        indim = self.state_size + self.action_size
        self.encoder = nn.Sequential(
            nn.BatchNorm1d(indim + OUT_FEATURES, affine=False),
            nn.Linear(indim + OUT_FEATURES, hidden_dim),
            nn.LeakyReLU(),
        )
        self.encoder.apply(self.init_weights)

        attend_dim = hidden_dim // attend_heads
        self.key_extractors = nn.ModuleList()
        self.queries = nn.ModuleList()
        self.value_extractors = nn.ModuleList()

        for _ in range(attend_heads):
            self.key_extractors.append(nn.Linear(hidden_dim, attend_dim, bias=False))
            self.value_extractors.append(
                nn.Sequential(nn.Linear(hidden_dim, attend_dim), nn.LeakyReLU())
            )

        for _ in range(3 * attend_heads):
            self.queries.append(nn.Linear(hidden_dim, attend_dim, bias=False))

    def conv_forward(self, scan):
        conv_out = self.conv(scan.view(scan.shape[0], 1, scan.shape[1]))
        return self.fc(conv_out)

    def forward(self, obs, acts, scan):
        scanned_features = self.conv_forward(scan)
        inps = torch.cat([torch.cat((obs, acts), dim=1), scanned_features], 1)
        sa_encodings_v = self.encoder(inps)
        sa_encodings = sa_encodings_v.reshape(self.nagents, self.batch_size, self.hidden_dim)

        all_heads_keys = [[k_ext(enc) for enc in sa_encodings] for k_ext in self.key_extractors]
        all_heads_values = [[v_ext(enc) for enc in sa_encodings] for v_ext in self.value_extractors]

        all_heads_query = []
        all_heads_query.append([query(sa_encodings[0]) for query in self.queries[0:4]])
        all_heads_query.append([query(sa_encodings[1]) for query in self.queries[4:8]])
        all_heads_query.append([query(sa_encodings[2]) for query in self.queries[8:12]])

        catted_torches = []
        for ind in range(self.nagents):
            other_all_values = []
            for curr_head_keys, curr_head_values, query in zip(
                all_heads_keys, all_heads_values, all_heads_query[ind]
            ):
                keys = [k for j, k in enumerate(curr_head_keys) if j != ind]
                values = [v for j, v in enumerate(curr_head_values) if j != ind]
                attend_logits = torch.matmul(
                    query.view(query.shape[0], 1, -1),
                    torch.stack(keys).permute(1, 2, 0),
                )
                scaled_attend_logits = attend_logits / np.sqrt(keys[0].shape[1])
                attend_weights = F.softmax(scaled_attend_logits, dim=2)
                other_values = (torch.stack(values).permute(1, 2, 0) * attend_weights).sum(dim=2)
                other_all_values.append(other_values)
            catted_torches.append(torch.cat((sa_encodings[ind], *other_all_values), dim=1))

        all_agents_embeddings = torch.cat([catted_torches[0], catted_torches[1], catted_torches[2]], 0)
        return self.q1(all_agents_embeddings), self.q2(all_agents_embeddings)
