from torch import nn
from einops import repeat
from einops.layers.torch import Rearrange

from vit_toolbox.models.common import PreNorm, FeedForward
from vit_toolbox.models.attention import MultiHeadAttention
import torch

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                PreNorm(dim, MultiHeadAttention(dim=dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim=dim, hidden_dim=mlp_dim, dropout=dropout)),
            ])
            for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            x = x + attn(x)
            x = x + ff(x)
        return x

class ProjectInOut(nn.Module):
    def __init__(self, dim_outer, dim_inner, fn):
        super().__init__()
        self.fn = fn
        need_projection = dim_outer != dim_inner
        self.project_in = nn.Linear(dim_outer, dim_inner) if need_projection else nn.Identity()
        self.project_out = nn.Linear(dim_inner, dim_outer) if need_projection else nn.Identity()

    def forward(self, x, *args, **kwargs):
        x = self.project_in(x)
        x = self.fn(x, *args, **kwargs)
        return self.project_out(x)

class CrossTransformer(nn.Module):
    def __init__(self, sm_dim, lg_dim, depth, heads, dim_head, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                ProjectInOut(sm_dim, lg_dim, MultiHeadAttention(dim=lg_dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                ProjectInOut(lg_dim, sm_dim, MultiHeadAttention(dim=sm_dim, heads=heads, dim_head=dim_head, dropout=dropout)),
            ]) for _ in range(depth)
        ])

    def forward(self, sm_tokens, lg_tokens):
        sm_cls, sm_patch_tokens = sm_tokens[:, :1], sm_tokens[:, 1:]
        lg_cls, lg_patch_tokens = lg_tokens[:, :1], lg_tokens[:, 1:]

        for sm_to_lg, lg_to_sm in self.layers:
            sm_cls = sm_cls + sm_to_lg(sm_cls, context=lg_patch_tokens, kv_include_self=True)
            lg_cls = lg_cls + lg_to_sm(lg_cls, context=sm_patch_tokens, kv_include_self=True)

        return torch.cat((sm_cls, sm_patch_tokens), dim=1), torch.cat((lg_cls, lg_patch_tokens), dim=1)

class MultiScaleEncoder(nn.Module):
    def __init__(self, *, depth, sm_dim, lg_dim, sm_enc_params, lg_enc_params, cross_attn_heads, cross_attn_depth,
                 cross_attn_dim_head=64, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Transformer(sm_dim, **sm_enc_params, dropout=dropout),
                Transformer(lg_dim, **lg_enc_params, dropout=dropout),
                CrossTransformer(sm_dim, lg_dim, cross_attn_depth, cross_attn_heads, cross_attn_dim_head, dropout),
            ]) for _ in range(depth)
        ])

    def forward(self, sm_tokens, lg_tokens):
        for sm_enc, lg_enc, cross_attn in self.layers:
            sm_tokens = sm_enc(sm_tokens)
            lg_tokens = lg_enc(lg_tokens)
            sm_tokens, lg_tokens = cross_attn(sm_tokens, lg_tokens)
        return sm_tokens, lg_tokens

class ImageEmbedder(nn.Module):
    def __init__(self, *, dim, image_size, patch_size, dropout=0.0):
        super().__init__()
        assert image_size % patch_size == 0
        num_patches = (image_size // patch_size) ** 2
        patch_dim = 3 * patch_size * patch_size
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def forward(self, img):
        x = self.to_patch_embedding(img)
        b, n, _ = x.shape
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=b)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding[:, : n + 1]
        return self.dropout(x)

class CrossViT(nn.Module):
    def __init__(self, *, image_size=32, num_classes=10, sm_dim=96, lg_dim=192, sm_patch_size=4, sm_enc_depth=1,
                 sm_enc_heads=4, sm_enc_mlp_dim=192, sm_enc_dim_head=32, lg_patch_size=8, lg_enc_depth=2,
                 lg_enc_heads=4, lg_enc_mlp_dim=384, lg_enc_dim_head=32, cross_attn_depth=2, cross_attn_heads=4,
                 cross_attn_dim_head=32, depth=3, dropout=0.1, emb_dropout=0.1):
        super().__init__()
        self.sm_embedder = ImageEmbedder(dim=sm_dim, image_size=image_size, patch_size=sm_patch_size, dropout=emb_dropout)
        self.lg_embedder = ImageEmbedder(dim=lg_dim, image_size=image_size, patch_size=lg_patch_size, dropout=emb_dropout)
        self.encoder = MultiScaleEncoder(
            depth=depth,
            sm_dim=sm_dim,
            lg_dim=lg_dim,
            sm_enc_params=dict(depth=sm_enc_depth, heads=sm_enc_heads, mlp_dim=sm_enc_mlp_dim, dim_head=sm_enc_dim_head),
            lg_enc_params=dict(depth=lg_enc_depth, heads=lg_enc_heads, mlp_dim=lg_enc_mlp_dim, dim_head=lg_enc_dim_head),
            cross_attn_heads=cross_attn_heads,
            cross_attn_depth=cross_attn_depth,
            cross_attn_dim_head=cross_attn_dim_head,
            dropout=dropout,
        )
        self.sm_head = nn.Sequential(nn.LayerNorm(sm_dim), nn.Linear(sm_dim, num_classes))
        self.lg_head = nn.Sequential(nn.LayerNorm(lg_dim), nn.Linear(lg_dim, num_classes))

    def forward(self, img):
        sm_tokens = self.sm_embedder(img)
        lg_tokens = self.lg_embedder(img)
        sm_tokens, lg_tokens = self.encoder(sm_tokens, lg_tokens)
        return self.sm_head(sm_tokens[:, 0]) + self.lg_head(lg_tokens[:, 0])
