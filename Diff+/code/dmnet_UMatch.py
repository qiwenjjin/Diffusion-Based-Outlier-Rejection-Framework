from ops import batch_symeig as _batch_symeig
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PointCN(nn.Module):
    def __init__(self, channels, out_channels=None):
        nn.Module.__init__(self)
        if not out_channels:
           out_channels = channels
        self.shot_cut = None
        if out_channels != channels:
            self.shot_cut = nn.Conv1d(channels, out_channels, kernel_size=1)
        self.conv = nn.Sequential(
                nn.InstanceNorm1d(channels, eps=1e-3),
                nn.BatchNorm1d(channels),
                nn.ReLU(inplace=True),
                nn.Conv1d(channels, out_channels, kernel_size=1),
                nn.InstanceNorm1d(out_channels, eps=1e-3),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv1d(out_channels, out_channels, kernel_size=1),
            )
            
    def forward(self, x):
        out = self.conv(x)
        if self.shot_cut:
            out = out + self.shot_cut(x)
        else:
            out = out + x
        return out


class AttentionPropagation(nn.Module):
    def __init__(self, channels, head):
        nn.Module.__init__(self)
        self.head = head
        self.head_dim = channels // head
        self.query_filter, self.key_filter, self.value_filter = nn.Conv1d(channels, channels, kernel_size=1),\
                                                              nn.Conv1d(channels, channels, kernel_size=1),\
                                                              nn.Conv1d(channels, channels, kernel_size=1)
        self.mh_filter = nn.Conv1d(channels, channels, kernel_size=1)
        self.cat_filter = nn.Sequential(
            nn.Conv1d(2*channels, 2*channels, kernel_size=1),
            nn.BatchNorm1d(2*channels), nn.ReLU(inplace=True),
            nn.Conv1d(2*channels, channels, kernel_size=1),
        )

    def forward(self, motion1, motion2, weight_v = None):
        #motion1(q) attend to motion(k,v)
        batch_size = motion1.shape[0]
        query, key, value = self.query_filter(motion1).view(batch_size, self.head, self.head_dim, -1),\
                            self.key_filter(motion2).view(batch_size, self.head, self.head_dim, -1),\
                            self.value_filter(motion2).view(batch_size, self.head, self.head_dim, -1)
        if weight_v is not None:
            value = value * weight_v.view(batch_size, 1, 1, -1)
        score = torch.softmax(torch.einsum('bhdn,bhdm->bhnm', query, key) / self.head_dim ** 0.5, dim = -1)
        add_value = torch.einsum('bhnm,bhdm->bhdn', score, value).reshape(batch_size, self.head_dim * self.head, -1)
        add_value = self.mh_filter(add_value)
        motion1_new = motion1 + self.cat_filter(torch.cat([motion1, add_value], dim=1))
        return motion1_new

class Pool(nn.Module):
    def __init__(self, channels, head, k, drop_p=0.):
        nn.Module.__init__(self)
        self.k = k

        self.init_filter = PointCN(channels)
        self.drop = nn.Dropout(p=drop_p) if drop_p > 0 else nn.Identity()
        self.proj = nn.Linear(channels, 1)
        self.sigmoid = nn.Sigmoid()
        self.pool = AttentionPropagation(channels, head)

    def top_k_graph(self, scores, x, k):
        # x: BCN
        x = self.init_filter(x)
        num_nodes = x.shape[-1]
        num_sampled_nodes = int(k * num_nodes)
        values, idx = torch.topk(scores, num_sampled_nodes, dim=-1)
        if idx.dim() == 1:
            idx = idx.unsqueeze(0)
            values = values.unsqueeze(0)
        idx_gather = idx.unsqueeze(1).repeat(1, x.shape[1], 1) # BK->BCK
        x_new = torch.gather(x, 2, idx_gather) # BCK
        values = values.unsqueeze(1)
        x_new = torch.mul(x_new, values.repeat(1, x.shape[1], 1))
        return x_new, idx

    def forward(self, x):
        # x: BCN
        Z = self.drop(x).permute(0,2,1)
        weights = self.proj(Z).squeeze()
        scores = self.sigmoid(weights)
        x_new, idx = self.top_k_graph(scores, x, self.k) # x_new: BCK
        x_new = self.pool(x_new, x) # BCK
        return x_new


class Unpool(nn.Module):
    def __init__(self, channels, head):
        nn.Module.__init__(self)
        self.unpool = AttentionPropagation(channels, head)

    def forward(self, x, x_ori):
        # x: BCK, x_ori: BCN
        x_new = self.unpool(x_ori, x) # BCN
        return x_new


class BottomGAT(nn.Module):
    def __init__(self, channels, head):
        nn.Module.__init__(self)
        self.gat = AttentionPropagation(channels, head)

    def forward(self, d):
        d = self.gat(d, d)
        return d


class GUFBlock(nn.Module):
    def __init__(self, channels, head, ks):
        nn.Module.__init__(self)
        self.ks = ks
        self.pools = nn.ModuleList()
        self.bottom_gat = BottomGAT(channels, head)
        self.unpools = nn.ModuleList()
        for k in self.ks:
            self.pools.append(Pool(channels, head, k))
            self.unpools.append(Unpool(channels, head))
        self.inlier_pre = InlinerPredictor(channels)

    def forward(self, d):
        # xs: B1N4, d: BCN
        d_ori_list = []
        for i in range(len(self.ks)):
            d_ori_list.append(d)
            d = self.pools[i](d)
        d = self.bottom_gat(d)
        d_ori_list = d_ori_list[::-1]
        for j in range(len(self.ks)):
            d = self.unpools[j](d, d_ori_list[j])
        # BCN -> B1N -> BN
        logits = torch.squeeze(self.inlier_pre(d), 1)
        return d, logits


class GUFStageHead(nn.Module):
    def __init__(self, in_channels, config):
        super().__init__()
        self.layer_num = config.layer_num
        self.init_project = nn.Conv1d(in_channels, config.net_channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            [GUFBlock(config.net_channels, config.head, config.r_list) for _ in range(5)]
        )

    def forward(self, x):  # x: [B, 4, N, 1]
        x = x.squeeze(-1)           # -> [B, 4, N]
        d = self.init_project(x)    # -> [B, out_channels, N]
        res_logits_head = []
        for block in self.blocks:
            d, logits = block(d)
            logits = logits.unsqueeze(1).unsqueeze(-1)
            res_logits_head.append(logits)
        d = d.unsqueeze(3)          # -> [B, out_channels, N, 1]
        return d, res_logits_head

class GUFStageTail(nn.Module):
    def __init__(self, channels, config):
        super().__init__()
        self.layer_num = config.layer_num
        self.blocks = nn.ModuleList(
            [GUFBlock(channels, config.head, config.r_list) for _ in range(1)]
        )

    def forward(self, d):  # x: [B, channels, N, 1]
        d = d.squeeze(-1)  # -> [B, channels, N]
        res_logits_tail = []
        for block in self.blocks:
            d, logits = block(d)
            logits = logits.unsqueeze(1).unsqueeze(-1)
            res_logits_tail.append(logits)  # logits: [B, N]
        return logits, res_logits_tail

class GCN_Block(nn.Module):
    def __init__(self, in_channel):
        super(GCN_Block, self).__init__()
        self.in_channel = in_channel
        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channel, self.in_channel, (1, 1)),
            nn.BatchNorm2d(self.in_channel),
            nn.ReLU(inplace=True),
        )

    def graph_aggregation(self, x, w):
        B, _, N, _ = x.size()
        # with torch.no_grad():
        w = torch.relu(torch.tanh(w))
        A = torch.bmm(w, w.transpose(1, 2))
        I = torch.eye(N).unsqueeze(0).to(x.device).detach()
        A = A + I
        D_out = torch.sum(A, dim=-1)
        D = (1 / D_out) ** 0.5
        D = torch.diag_embed(D)
        L = torch.bmm(D, A)
        L = torch.bmm(L, D)
        out = x.squeeze(-1).transpose(1, 2).contiguous()
        out = torch.bmm(L, out).unsqueeze(-1)
        out = out.transpose(1, 2).contiguous()

        return out

    def forward(self, x, w):
        out = self.graph_aggregation(x, w)
        out = self.conv(out)
        return out


def get_timestep_embedding(timesteps, embedding_dim):
    """
    This matches the implementation in Denoising Diffusion Probabilistic Models:
    From Fairseq.
    Build sinusoidal embeddings.
    This matches the implementation in tensor2tensor, but differs slightly
    from the description in Section 3.5 of "Attention Is All You Need".
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


class InlinerPredictor(nn.Module):
    def __init__(self, channels):
        nn.Module.__init__(self)

        self.inlier_pre = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.InstanceNorm1d(channels, eps=1e-3),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, 1, kernel_size=1)
        )
                                                                
    def forward(self, d):
        # BCN -> B1N
        return self.inlier_pre(d)


class DMNet(nn.Module):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.net_depth, self.in_channels, self.clusters = config.net_depth, config.net_channels, config.clusters
        self.weights_init = GUFStageHead(4, config)
        self.weights_iter = GUFStageTail(config.net_channels, config)
        self.gcn = GCN_Block(self.in_channels)
        self.noise_pre = InlinerPredictor(self.in_channels)
        self.scale = config.diffuser.scale
        self.time_embed_channels = self.in_channels * 4
        self.embd_layers = nn.Sequential(
            nn.ReLU(),
            nn.Linear(self.time_embed_channels, self.in_channels),
        )
        self.time_embed = nn.Sequential(
            nn.Linear(self.in_channels, self.time_embed_channels),
            nn.ReLU(),
            nn.Linear(self.time_embed_channels, self.time_embed_channels),
        )

    def forward(self, w_vec_fore, timesteps, data: dict) -> dict:
        w_vec_fore = w_vec_fore.squeeze(1)  # b1n1 -> bn1
        w_vec_fore = (w_vec_fore / self.scale + 0.5).clamp(0., 1.)
        xs = data["xs"]
        assert xs.dim() == 4 and xs.shape[1] == 1  # data: b*1*n*c
        input = xs.transpose(1, 3)  # b 1 n 4
        x_cond, res_logits_head = self.weights_init(input)  # input.shape:[32, 4, 2000, 1]
        # 构造t
        time_embd = self.time_embed(timestep_embedding(timesteps, self.in_channels))
        x_cond = x_cond + self.embd_layers(time_embd).unsqueeze(-1).unsqueeze(-1)  # b c n 1
        # 注入条件
        out_g = self.gcn(x_cond, w_vec_fore)  # b c n 1     b n
        out = out_g + x_cond # out.shape:[32,128,2000,1] 
        # 估计噪声
        logits, res_logits_tail = self.weights_iter(out) # logits.shape:[32,1,2000,1]
        # out = self.denosier(xs, x_cond, timesteps, w_vec_fore)
        # logits = self.noise_pre(out) # logits.shape:[32,1,2000,1]
        
        # 拼接 res_logits_head 和 res_logits_tail
        all_logits_raw = res_logits_head + res_logits_tail
        
        # 分层计算 logits 和 e_hat
        all_e_hat, all_logits = [], []
        for layer_logits in all_logits_raw:
            layer_logits = layer_logits.squeeze(1).squeeze(-1)
            e_hat = weighted_8points(xs, layer_logits)
            all_logits.append(layer_logits)
            all_e_hat.append(e_hat)
        
        w_vec = logits.clone()
        w_vec = torch.relu(torch.tanh(w_vec))
        w_vec = (w_vec - 0.5) * self.scale

        logits = logits.squeeze(1).squeeze(-1)
        e_hat = weighted_8points(xs, logits)

        pred = {
            "e_hat": e_hat,
            "logits": logits,
            "w_vec": w_vec,
            "all_logits": all_logits,
            "all_e_hat": all_e_hat,
        }
        
        return pred

def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def weighted_8points(x_in, logits):
    # x_in: batch * 1 * N * 4
    x_shp = x_in.shape
    # Turn into weights for each sample
    weights = torch.relu(torch.tanh(logits))
    x_in = x_in.squeeze(1)

    # Make input data (num_img_pair x num_corr x 4)
    xx = torch.reshape(x_in, (x_shp[0], x_shp[2], 4)).permute(0, 2, 1)

    # Create the matrix to be used for the eight-point algorithm
    X = torch.stack([
        xx[:, 2] * xx[:, 0], xx[:, 2] * xx[:, 1], xx[:, 2],
        xx[:, 3] * xx[:, 0], xx[:, 3] * xx[:, 1], xx[:, 3],
        xx[:, 0], xx[:, 1], torch.ones_like(xx[:, 0])
    ], dim=1).permute(0, 2, 1)
    wX = torch.reshape(weights, (x_shp[0], x_shp[2], 1)) * X
    XwX = torch.matmul(X.permute(0, 2, 1), wX)

    # Recover essential matrix from self-adjoing eigen
    v = batch_symeig(XwX)
    e_hat = torch.reshape(v[:, :, 0], (x_shp[0], 9))

    # Make unit norm just in case
    e_hat = e_hat / torch.norm(e_hat, dim=1, keepdim=True)
    return e_hat


def batch_symeig(X):
    return _batch_symeig(X)
