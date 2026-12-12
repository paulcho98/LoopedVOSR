OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26894-31dc-7f01-b146-845faa0a2d42
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment, `loop_grad_passes` review, round 2 (confirmation of fixes). Verify against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). Round 1 reviewed commit 1f8aea1 ("Add gradient through the last N passes (loop_grad_passes)"); your report is `project/reviews/gate2_bptt_r1_out.md` (final answer near the end): no BLOCKER or MAJOR, three MINOR findings BP-01, BP-02, BP-03. The fixes are in ONE commit whose subject starts with "loop_grad_passes review round 1:"; find it with `git log --oneline -8` and review `git show <sha>` (files: `models/lightningdit.py`, `train_vosr_distill.py`, `tests/test_looped.py`), reading files at that commit with `git show <sha>:<path>`. Ignore the working tree and the unrelated evaluation-side commits in between.

Author's response:
- BP-01 (a no-grad diagnostic head after the first-carry clear repopulated the autocast cache and cut the final head's gradient in eager bf16 with return_passes): in a gradient-carrying non-final pass the head now runs WITH gradient whenever it is needed, i.e. for hq/both feedback or when only `return_passes` asks for it (condition changed from "carry and grad enabled and loop_embed is not None" to "carry and grad enabled and (loop_embed is not None or return_passes)"). Claim: after the first-carry clear nothing in the call runs under no_grad any more, so the self-contained property holds by construction; in hidden mode that head's output only goes to the detached `outputs` list, so values and gradients are unchanged (gradients bit-identical to the same call without return_passes). The author preferred this to a second clear. New test: 36 cases (hidden with and without RMS, hq, both; N in {1, 2, all}; depths 2-4; eager bf16) asserting every head, prefix, block and feedback parameter has a finite non-zero gradient equal to the gradient without return_passes; negative control with the fix reverted fails exactly the hidden-mode N >= 2 cases.
- BP-02: booleans are rejected for `loop_grad_passes` in the model and in `check_loop_config`, which now also validates the value and rejects a value other than 1 without `loop: true`.
- BP-03: the self-comparison test is replaced by a comparison against the previously reviewed implementation loaded as an independent module from `git show 423bdd1:models/lightningdit.py`, in five scenarios (fp32; bf16; fp32 and bf16 with return_passes; bf16 gradient call after a prior no-grad use), checking outputs, every parameter gradient, the number of head evaluations, the returned pass lists and RNG state, with negative controls.
- 353 CPU tests pass.

Your tasks:
1. BP-01, BP-02, BP-03: RESOLVED, PARTIAL (say exactly what remains) or NOT RESOLVED, with file:line. For BP-01 try to break the "nothing runs under no_grad after the first-carry clear" claim: every feedback mode, N in {1, 2, all}, depths 1 to 4, return_passes on and off, an enclosing no_grad, feedback-only training (frozen backbone), and the N = 1 path, where the previously reviewed behaviour (a no-grad head on non-final passes, clear before the final pass) must be unchanged; also check that running the diagnostic head with gradient cannot change gradients, retain a graph across passes in a way that matters, or add a gradient path into parameters in hidden mode.
2. Regressions from this commit only, against both the default (N = 1) path and the reviewed N >= 2 behaviour.
3. New BLOCKER/MAJOR issues only.

Finish with a final line that begins with the token `G2B-R2-VERDICT-C9X1:` followed by a space and exactly one word, PASS or FINDINGS. PASS means BP-01 to BP-03 are RESOLVED and there are no new BLOCKER/MAJOR issues.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll inspect the fix commit and the prior review first, then trace each execution path directly from the committed snapshots. I’ll treat the working tree as untrusted and use `git show` throughout, including for line-numbered citations.
exec
/bin/bash -lc 'git log --oneline -8' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
234ad87 loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
f3dab74 analyze: known checkpoint identities must agree even with the unverified override
47611d5 Add OCR secondary evaluation: TAIR spotting protocol runner, image export, parsing and analysis
4a68425 Diagnostics review round 1: checkpoint identity, source clustering, one-step only, latent text split
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)

exec
/bin/bash -lc "sed -n '1,260p' project/reviews/gate2_bptt_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR
 exited 2 in 0ms:
sed: can't read project/reviews/gate2_bptt_r1_out.md: No such file or directory

exec
/bin/bash -lc "git show 234ad87:models/lightningdit.py | nl -ba | sed -n '1,520p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""
     2	Lightning DiT's codes are built from original DiT & SiT.
     3	(https://github.com/facebookresearch/DiT; https://github.com/willisma/SiT)
     4	It demonstrates that a advanced DiT together with advanced diffusion skills
     5	could also achieve a very promising result with 1.35 FID on ImageNet 256 generation.
     6	
     7	Enjoy everyone, DiT strikes back!
     8	
     9	by Maple (Jingfeng Yao) from HUST-VL
    10	"""
    11	
    12	import os
    13	import math
    14	import numpy as np
    15	
    16	import torch
    17	import torch.nn as nn
    18	import torch.nn.functional as F
    19	from torch.utils.checkpoint import checkpoint
    20	
    21	from timm.models.vision_transformer import PatchEmbed, Mlp
    22	from .swiglu_ffn import SwiGLUFFN 
    23	from .pos_embed import VisionRotaryEmbeddingFast
    24	from .rmsnorm import RMSNorm
    25	
    26	
    27	
    28	class MultiHeadCrossAttention(nn.Module):
    29	    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0, qk_norm=False, fused_attn: bool = True, **block_kwargs):
    30	        super().__init__()
    31	        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
    32	
    33	        self.d_model = d_model
    34	        self.num_heads = num_heads
    35	        self.head_dim = d_model // num_heads
    36	        self.scale = self.head_dim ** -0.5  
    37	        self.fused_attn = fused_attn
    38	
    39	        self.q_linear = nn.Linear(d_model, d_model)
    40	        self.k_linear = nn.Linear(d_model, d_model)
    41	        self.v_linear = nn.Linear(d_model, d_model)
    42	        
    43	        self.attn_drop = nn.Dropout(attn_drop)
    44	        self.proj = nn.Linear(d_model, d_model)
    45	        self.proj_drop = nn.Dropout(proj_drop)
    46	
    47	        if qk_norm:
    48	            self.q_norm = RMSNorm(self.head_dim)
    49	            self.k_norm = RMSNorm(self.head_dim)
    50	        else:
    51	            self.q_norm = nn.Identity()
    52	            self.k_norm = nn.Identity()
    53	
    54	    def forward(self, x, cond, mask=None):
    55	        B, N, C = x.shape
    56	        B_cond, N_cond, _ = cond.shape
    57	
    58	        q = self.q_linear(x)
    59	        k = self.k_linear(cond)
    60	        v = self.v_linear(cond)
    61	
    62	
    63	        q = q.view(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    64	        k = k.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    65	        v = v.view(B_cond, N_cond, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
    66	        
    67	    
    68	        q = self.q_norm(q)
    69	        k = self.k_norm(k)
    70	
    71	
    72	        if self.fused_attn:
    73	            x = F.scaled_dot_product_attention(
    74	                q, k, v, 
    75	                attn_mask=None, 
    76	                dropout_p=self.attn_drop.p if self.training else 0.0
    77	            )
    78	        else:
    79	            q = q * self.scale
    80	            attn = q @ k.transpose(-2, -1)
    81	            attn = attn.softmax(dim=-1)
    82	            attn = self.attn_drop(attn)
    83	            x = attn @ v
    84	
    85	
    86	        x = x.permute(0, 2, 1, 3).contiguous().view(B, N, C)
    87	
    88	        x = self.proj(x)
    89	        x = self.proj_drop(x)
    90	
    91	        return x
    92	
    93	
    94	
    95	
    96	
    97	@torch.compile
    98	def modulate_adasin(x, shift, scale):
    99	    if shift is None:
   100	        return x * (1 + scale.unsqueeze(1))
   101	    return x * (1 + scale) + shift
   102	@torch.compile
   103	def modulate(x, shift, scale):
   104	    if shift is None:
   105	        return x * (1 + scale.unsqueeze(1))
   106	    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
   107	
   108	class Attention(nn.Module):
   109	    """
   110	    Attention module of LightningDiT.
   111	    """
   112	    def __init__(
   113	        self,
   114	        dim: int,
   115	        num_heads: int = 8,
   116	        qkv_bias: bool = False,
   117	        qk_norm: bool = False,
   118	        attn_drop: float = 0.,
   119	        proj_drop: float = 0.,
   120	        norm_layer: nn.Module = nn.LayerNorm,
   121	        fused_attn: bool = True,
   122	        use_rmsnorm: bool = False,
   123	    ) -> None:
   124	        super().__init__()
   125	        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
   126	        
   127	        self.num_heads = num_heads
   128	        self.head_dim = dim // num_heads
   129	        self.scale = self.head_dim ** -0.5
   130	        self.fused_attn = fused_attn
   131	        
   132	        if use_rmsnorm:
   133	            norm_layer = RMSNorm
   134	            
   135	        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
   136	        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   137	        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
   138	        self.attn_drop = nn.Dropout(attn_drop)
   139	        self.proj = nn.Linear(dim, dim)
   140	        self.proj_drop = nn.Dropout(proj_drop)
   141	        
   142	    def forward(self, x: torch.Tensor, rope=None) -> torch.Tensor:
   143	        B, N, C = x.shape
   144	        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
   145	        q, k, v = qkv.unbind(0)
   146	        q, k = self.q_norm(q), self.k_norm(k)
   147	        
   148	        if rope is not None:
   149	            q = rope(q)
   150	            k = rope(k)
   151	
   152	        if self.fused_attn:
   153	            x = F.scaled_dot_product_attention(
   154	                q, k, v,
   155	                dropout_p=self.attn_drop.p if self.training else 0.,
   156	            )
   157	        else:
   158	            q = q * self.scale
   159	            attn = q @ k.transpose(-2, -1)
   160	            attn = attn.softmax(dim=-1)
   161	            attn = self.attn_drop(attn)
   162	            x = attn @ v
   163	
   164	        x = x.transpose(1, 2).reshape(B, N, C)
   165	        x = self.proj(x)
   166	        x = self.proj_drop(x)
   167	        return x
   168	
   169	
   170	class TimestepEmbedder(nn.Module):
   171	    """
   172	    Embeds scalar timesteps into vector representations.
   173	    Same as DiT.
   174	    """
   175	    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
   176	        super().__init__()
   177	        self.frequency_embedding_size = frequency_embedding_size
   178	        self.mlp = nn.Sequential(
   179	            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
   180	            nn.SiLU(),
   181	            nn.Linear(hidden_size, hidden_size, bias=True),
   182	        )
   183	
   184	    @staticmethod
   185	    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
   186	        """
   187	        Create sinusoidal timestep embeddings.
   188	        Args:
   189	            t: A 1-D Tensor of N indices, one per batch element. These may be fractional.
   190	            dim: The dimension of the output.
   191	            max_period: Controls the minimum frequency of the embeddings.
   192	        Returns:
   193	            An (N, D) Tensor of positional embeddings.
   194	        """
   195	        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
   196	        half = dim // 2
   197	        freqs = torch.exp(
   198	            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
   199	        ).to(device=t.device)
   200	        
   201	        args = t[:, None].float() * freqs[None]
   202	        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
   203	        
   204	        if dim % 2:
   205	            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
   206	            
   207	        return embedding
   208	    
   209	    # @torch.compile
   210	    def forward(self, t: torch.Tensor) -> torch.Tensor:
   211	        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
   212	        t_emb = self.mlp(t_freq)
   213	        return t_emb
   214	
   215	
   216	class LightningDiTBlock(nn.Module):
   217	    """
   218	    Lightning DiT Block. We add features including: 
   219	    - ROPE
   220	    - QKNorm 
   221	    - RMSNorm
   222	    - SwiGLU
   223	    - No shift AdaLN.
   224	    Not all of them are used in the final model, please refer to the paper for more details.
   225	    """
   226	    def __init__(
   227	        self,
   228	        hidden_size,
   229	        num_heads,
   230	        mlp_ratio=4.0,
   231	        use_qknorm=False,
   232	        use_swiglu=False, 
   233	        use_rmsnorm=False,
   234	        wo_shift=False,
   235	        z_dims=None,
   236	        num_fused_layers=1,
   237	        encdim_ratio=2,
   238	        **block_kwargs
   239	    ):
   240	        super().__init__()
   241	        # Initialize normalization layers
   242	        if not use_rmsnorm:
   243	            self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   244	            self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   245	        else:
   246	            self.norm1 = RMSNorm(hidden_size)
   247	            self.norm2 = RMSNorm(hidden_size)
   248	            
   249	        # Initialize attention layer
   250	        self.attn = Attention(
   251	            hidden_size,
   252	            num_heads=num_heads,
   253	            qkv_bias=True,
   254	            qk_norm=use_qknorm,
   255	            use_rmsnorm=use_rmsnorm,
   256	            **block_kwargs
   257	        )
   258	        
   259	        # Initialize MLP layer
   260	        mlp_hidden_dim = int(hidden_size * mlp_ratio)
   261	        approx_gelu = lambda: nn.GELU(approximate="tanh")
   262	        if use_swiglu:
   263	            # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
   264	            self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
   265	        else:
   266	            self.mlp = Mlp(
   267	                in_features=hidden_size,
   268	                hidden_features=mlp_hidden_dim,
   269	                act_layer=approx_gelu,
   270	                drop=0
   271	            )
   272	
   273	
   274	        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
   275	
   276	        self.z_dims = z_dims
   277	        if self.z_dims is not None:
   278	            # self.num_fused_layers = num_fused_layers
   279	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   280	            # approx_gelu = lambda: nn.GELU(approximate="tanh")
   281	            # self.layer_norm = nn.LayerNorm(self.z_dims)
   282	            # self.mlp_ca = Mlp(
   283	            #     in_features=self.z_dims,
   284	            #     hidden_features=hidden_size * encdim_ratio,
   285	            #     out_features=hidden_size,
   286	            #     act_layer=approx_gelu,
   287	            #     drop=0
   288	            # )
   289	
   290	            self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
   291	            # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
   292	
   293	    @torch.compile
   294	    def forward(self, x, c, z=None, feat_rope=None):
   295	        B, N, C = x.shape
   296	
   297	        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
   298	            self.scale_shift_table[None] + c.reshape(B, 6, -1)
   299	        ).chunk(6, dim=1)
   300	
   301	        x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
   302	        if self.z_dims is not None:
   303	            x = x + self.cross_attn(x, z)
   304	        x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
   305	
   306	        return x
   307	
   308	class FinalLayer(nn.Module):
   309	    """
   310	    The final layer of LightningDiT.
   311	    """
   312	    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
   313	        super().__init__()
   314	        if not use_rmsnorm:
   315	            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   316	        else:
   317	            self.norm_final = RMSNorm(hidden_size)
   318	        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
   319	        self.adaLN_modulation = nn.Sequential(
   320	            nn.SiLU(),
   321	            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
   322	        )
   323	    @torch.compile
   324	    def forward(self, x, c):
   325	        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
   326	        x = modulate(self.norm_final(x), shift, scale)
   327	        x = self.linear(x)
   328	        return x
   329	
   330	
   331	def _detach(z):
   332	    return z.detach() if torch.is_tensor(z) else z
   333	
   334	
   335	def _autocast_active():
   336	    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
   337	
   338	
   339	class LightningDiT(nn.Module):
   340	    """
   341	    Diffusion model with a Transformer backbone.
   342	    """
   343	    def __init__(
   344	        self,
   345	        input_size=32,
   346	        patch_size=2,
   347	        in_channels=32,
   348	        out_channels=32,
   349	        hidden_size=1152,
   350	        depth=28,
   351	        num_heads=16,
   352	        mlp_ratio=4.0,
   353	        learn_sigma=False,
   354	        use_qknorm=False,
   355	        use_swiglu=False,
   356	        use_rope=False,
   357	        use_rmsnorm=False,
   358	        wo_shift=False,
   359	        use_checkpoint=False,
   360	        z_dims=None,
   361	        encdim_ratio=2, 
   362	        num_fused_layers=1,
   363	        auxiliary_time_cond=False,
   364	        loop_fuse=False,
   365	        loop_state_norm='none',
   366	        loop_feedback='hidden',
   367	        loop_grad_passes=1,
   368	    ):
   369	        super().__init__()
   370	        self.learn_sigma = learn_sigma
   371	        self.in_channels = in_channels  # lq + zt
   372	        self.out_channels = out_channels
   373	        self.patch_size = patch_size
   374	        self.num_heads = num_heads
   375	        self.use_rope = use_rope
   376	        self.use_rmsnorm = use_rmsnorm
   377	        self.depth = depth
   378	        self.hidden_size = hidden_size
   379	        self.use_checkpoint = use_checkpoint
   380	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   381	        self.t_embedder = TimestepEmbedder(hidden_size)
   382	        num_patches = self.x_embedder.num_patches
   383	        # Will use fixed sin-cos embedding:
   384	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   385	
   386	        # use rotary position encoding, borrow from EVA
   387	        if self.use_rope:
   388	            half_head_dim = hidden_size // num_heads // 2
   389	            hw_seq_len = input_size // patch_size
   390	            self.feat_rope = VisionRotaryEmbeddingFast(
   391	                dim=half_head_dim,
   392	                pt_seq_len=hw_seq_len,
   393	            )
   394	        else:
   395	            self.feat_rope = None
   396	
   397	        self.t_block = nn.Sequential(
   398	            nn.SiLU(),
   399	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   400	        )
   401	
   402	        self.blocks = nn.ModuleList([
   403	            LightningDiTBlock(hidden_size, 
   404	                     num_heads, 
   405	                     mlp_ratio=mlp_ratio, 
   406	                     use_qknorm=use_qknorm, 
   407	                     use_swiglu=use_swiglu, 
   408	                     use_rmsnorm=use_rmsnorm,
   409	                     wo_shift=wo_shift,
   410	                     z_dims=z_dims,
   411	                     num_fused_layers=num_fused_layers,
   412	                     encdim_ratio=encdim_ratio,
   413	                     ) for _ in range(depth)
   414	        ])
   415	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   416	
   417	        self.z_dims = z_dims
   418	        if self.z_dims is not None:
   419	            self.num_fused_layers = num_fused_layers
   420	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   421	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   422	            self.layer_norm = nn.LayerNorm(self.z_dims)
   423	            self.mlp_ca = Mlp(
   424	                in_features=self.z_dims,
   425	                hidden_features=hidden_size * encdim_ratio,
   426	                out_features=hidden_size,
   427	                act_layer=approx_gelu,
   428	                drop=0
   429	            )
   430	            
   431	        self.auxiliary_time_cond = auxiliary_time_cond
   432	        if auxiliary_time_cond:
   433	            self.r_embedder = TimestepEmbedder(hidden_size)
   434	        else:
   435	            self.r_embedder = None
   436	
   437	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   438	        # state back into the anchor tokens. Absent by default (exactly upstream).
   439	        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
   440	        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
   441	        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
   442	        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
   443	        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
   444	        self.loop_feedback = loop_feedback
   445	        # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
   446	        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and not isinstance(loop_grad_passes, bool)
   447	                                             and loop_grad_passes >= 1), loop_grad_passes
   448	        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
   449	        self.loop_grad_passes = loop_grad_passes
   450	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
   451	        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
   452	                           if loop_fuse and loop_feedback != 'hidden' else None)
   453	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   454	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   455	        self.loop_state_norm = loop_state_norm
   456	
   457	        self.initialize_weights()
   458	        if self.loop_fuse is not None:
   459	            nn.init.zeros_(self.loop_fuse.weight)
   460	            nn.init.zeros_(self.loop_fuse.bias)
   461	        if self.loop_embed is not None:
   462	            nn.init.zeros_(self.loop_embed.proj.weight)
   463	            nn.init.zeros_(self.loop_embed.proj.bias)
   464	
   465	    def initialize_weights(self):
   466	        # Initialize transformer layers:
   467	        def _basic_init(module):
   468	            if isinstance(module, nn.Linear):
   469	                torch.nn.init.xavier_uniform_(module.weight)
   470	                if module.bias is not None:
   471	                    nn.init.constant_(module.bias, 0)
   472	        self.apply(_basic_init)
   473	
   474	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   475	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   476	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   477	
   478	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   479	        w = self.x_embedder.proj.weight.data
   480	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   481	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   482	
   483	        # Initialize label embedding table:
   484	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   485	
   486	        # Initialize timestep embedding MLP:
   487	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   488	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   489	        if self.auxiliary_time_cond:
   490	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   491	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   492	
   493	
   494	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   495	
   496	        # Zero-out output layers:
   497	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   498	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   499	        nn.init.constant_(self.final_layer.linear.weight, 0)
   500	        nn.init.constant_(self.final_layer.linear.bias, 0)
   501	
   502	    def unpatchify(self, x):
   503	        """
   504	        x: (N, T, patch_size**2 * C)
   505	        imgs: (N, H, W, C)
   506	        """
   507	        c = self.out_channels
   508	        p = self.x_embedder.patch_size[0]
   509	        h = w = int(x.shape[1] ** 0.5)
   510	        assert h * w == x.shape[1]
   511	
   512	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   513	        x = torch.einsum('nhwpqc->nchpwq', x)
   514	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   515	        return imgs
   516	
   517	    def enable_fused_attn(self):
   518	        for block in self.blocks:
   519	            block.attn.fused_attn = True
   520	            block.cross_attn.fused_attn = True

exec
/bin/bash -lc 'git show --stat --summary 234ad87 && git show --format=fuller --find-renames 234ad87 -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 234ad87:train_vosr_distill.py | nl -ba | sed -n '1,360p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
commit 234ad879f098e8fbe3db3409ee63204741140038
Author: paulcho98 <paul.hyunbin@gmail.com>
Date:   Sat Dec 12 13:47:52 2026 +0900

    loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
    
    In a gradient-carrying non-final pass the head now runs with gradient
    whenever it is needed, including when only return_passes asks for it, so
    nothing runs under no_grad after the first-carry cache clear and no
    graph-less cast can reach a later gradient use (BP-01). Booleans are
    rejected for loop_grad_passes in the model and in the config check
    (BP-02). The N = 1 regression test now compares against the previously
    reviewed implementation loaded from commit 423bdd1 (BP-03).
    
    Not yet reviewed.

 models/lightningdit.py |  12 +++--
 tests/test_looped.py   | 130 +++++++++++++++++++++++++++++++++++++++++++++----
 train_vosr_distill.py  |   5 ++
 3 files changed, 133 insertions(+), 14 deletions(-)
commit 234ad879f098e8fbe3db3409ee63204741140038
Author:     paulcho98 <paul.hyunbin@gmail.com>
AuthorDate: Sat Dec 12 13:47:52 2026 +0900
Commit:     paulcho98 <paul.hyunbin@gmail.com>
CommitDate: Sat Dec 12 13:47:52 2026 +0900

    loop_grad_passes review round 1: diagnostic head with grad on carry passes, reject bool, legacy reference test
    
    In a gradient-carrying non-final pass the head now runs with gradient
    whenever it is needed, including when only return_passes asks for it, so
    nothing runs under no_grad after the first-carry cache clear and no
    graph-less cast can reach a later gradient use (BP-01). Booleans are
    rejected for loop_grad_passes in the model and in the config check
    (BP-02). The N = 1 regression test now compares against the previously
    reviewed implementation loaded from commit 423bdd1 (BP-03).
    
    Not yet reviewed.

diff --git a/models/lightningdit.py b/models/lightningdit.py
index 71fcb60..65b25f4 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -443,8 +443,8 @@ class LightningDiT(nn.Module):
         assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
         self.loop_feedback = loop_feedback
         # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
-        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and loop_grad_passes >= 1), \
-            loop_grad_passes
+        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and not isinstance(loop_grad_passes, bool)
+                                             and loop_grad_passes >= 1), loop_grad_passes
         assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
         self.loop_grad_passes = loop_grad_passes
         self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
@@ -620,8 +620,12 @@ class LightningDiT(nn.Module):
                 if last:
                     x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
                     out = self.unpatchify(x)                  # (N, out_channels, H, W)
-                elif carry and grad_enabled and self.loop_embed is not None:
-                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
+                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
+                    # graph kept into the next gradient pass (hq/both). When only return_passes needs it
+                    # (hidden mode) the head still runs with grad: a no-grad head here, after the first-carry
+                    # clear, would cache graph-less head casts that the final head then reuses. Its output
+                    # only goes to the detached outputs list, so it adds no gradient.
+                    u_prev = self.unpatchify(self.final_layer(h, c))
                 elif self.loop_embed is not None or return_passes:
                     with torch.no_grad():
                         u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
diff --git a/tests/test_looped.py b/tests/test_looped.py
index ae4142d..532b5d9 100644
--- a/tests/test_looped.py
+++ b/tests/test_looped.py
@@ -1369,21 +1369,101 @@ def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
         assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
 
 
+LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
+
+
+@pytest.fixture(scope="module")
+def legacy_lightningdit(tmp_path_factory):
+    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
+    import importlib
+    import shutil
+    import subprocess
+    import sys
+    try:
+        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
+                             text=True, check=True).stdout
+    except Exception:
+        pytest.skip(f"git revision {LEGACY_REV} not available")
+    root = tmp_path_factory.mktemp("legacy")
+    shutil.copytree("models", root / "legacy_models")
+    (root / "legacy_models" / "lightningdit.py").write_text(src)
+    sys.path.insert(0, str(root))
+    try:
+        mod = importlib.import_module("legacy_models.lightningdit")
+    finally:
+        sys.path.pop(0)
+    assert "loop_grad_passes" not in src
+    return mod
+
+
+def _count_heads(m):
+    calls = []
+    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
+    return calls
+
+
 @pytest.mark.parametrize("mode,norm", FB_MODES)
 @pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
-def test_grad_passes_one_is_bit_identical_to_default(mode, norm, n_loops):
-    m_def = _looped_n(mode, norm)                                    # ctor default
-    m1 = _looped_n(mode, norm, 1)
-    m1.load_state_dict(m_def.state_dict())
+@pytest.mark.parametrize("explicit", [False, True])
+def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
+    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
+    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
+    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
+    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
+    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
+    old.load_state_dict(new.state_dict(), strict=True)
+    heads = {"new": _count_heads(new), "old": _count_heads(old)}
     x, t, r, z = _inputs_t()
-    for amp in (False, True):
+    x2, t2, r2, z2 = _inputs_t(seed=9)
+    names = [n for n, _ in new.named_parameters()]
+
+    def run(m, amp, rp, pre):
         ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
+        rng0 = torch.get_rng_state()
         with ctx:
-            o_def, o1 = m_def(x, t, r, z, n_loops=n_loops), m1(x, t, r, z, n_loops=n_loops)
-        assert torch.equal(o_def, o1)
-        gd, g1 = _all_grads(m_def, o_def), _all_grads(m1, o1)
-        for n in gd:
-            assert (gd[n] is None) == (g1[n] is None) and (gd[n] is None or torch.equal(gd[n], g1[n])), n
+            if pre:
+                with torch.no_grad():
+                    m(x2, t2, r2, z2, n_loops=3)
+            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
+        out = res[0] if rp else res
+        assert torch.equal(torch.get_rng_state(), rng0)
+        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
+                                                allow_unused=True)))
+        return out, (res[1] if rp else None), g
+
+    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
+                         (True, False, True)]:
+        for k in heads:
+            heads[k].clear()
+        o_new, p_new, g_new = run(new, amp, rp, pre)
+        o_old, p_old, g_old = run(old, amp, rp, pre)
+        assert torch.equal(o_new, o_old), (amp, rp, pre)
+        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
+        if rp:
+            for key in ("hidden", "outputs"):
+                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
+        for n in names:
+            a, b = g_new[n], g_old[n]
+            assert (a is None) == (b is None), (amp, rp, pre, n)
+            if a is not None:
+                assert torch.equal(a, b), (amp, rp, pre, n)
+
+
+def test_loop_grad_passes_rejects_bool():
+    T = _train_mod()
+    for b in (True, False):
+        with pytest.raises(AssertionError):
+            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
+        with pytest.raises(ValueError, match="loop_grad_passes"):
+            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
+    for bad in (0, -2, 2.0, "some", None):
+        with pytest.raises(ValueError):
+            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
+    with pytest.raises(ValueError):
+        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
+    for ok in (1, 2, 7, "all"):
+        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
+    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
 
 
 @pytest.mark.parametrize("mode,norm", FB_MODES)
@@ -1589,3 +1669,33 @@ def test_bp2_config():
     assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
     for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
         assert cfg[k] == base[k], k
+
+
+# ---------------- BP-01: return_passes diagnostics must not break gradients (eager bf16) ----------------
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_grad", [1, 2, "all"])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_return_passes_keeps_gradients_bf16(mode, norm, n_grad, n_loops):
+    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
+    and feedback parameter a finite non-zero gradient equal to the same call without return_passes."""
+    m = _looped_n(mode, norm, n_grad)
+    x, t, r, z = _inputs_t()
+    names = [n for n, _ in m.named_parameters()]
+    grads = {}
+    for rp in (False, True):
+        with _bf16():
+            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
+        out = res[0] if rp else res
+        grads[rp] = _grads(out.float().square().mean(), m, names)
+        if rp:
+            assert len(res[1]["outputs"]) == n_loops and all(not v.requires_grad for v in res[1]["outputs"])
+    heads = [n for n in names if n.startswith("final_layer.")]
+    must = heads + PREFIX + CORE + [n for n in names if n.startswith(("loop_fuse.", "loop_embed."))]
+    for n in must:
+        assert grad_ok(grads[True][n]), n
+    for n in names:
+        a, b = grads[False][n], grads[True][n]
+        assert (a is None) == (b is None), n
+        if a is not None:
+            assert torch.equal(a, b), n
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 067f008..7d138ec 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -406,6 +406,11 @@ def check_loop_config(args):
         raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
     if args.loop_min_depth != 1 and not args.loop:
         raise ValueError("loop_min_depth != 1 requires loop: true")
+    lgp = args.loop_grad_passes
+    if not (lgp == 'all' or (isinstance(lgp, int) and not isinstance(lgp, bool) and lgp >= 1)):
+        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
+    if lgp != 1 and not args.loop:
+        raise ValueError("loop_grad_passes other than 1 requires loop: true")
     if args.train_feedback_only and not args.loop:
         raise ValueError("train_feedback_only requires loop: true")
     if args.train_feedback_only and args.loop_min_depth < 2:

exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '1,1300p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	import os
     2	import yaml
     3	import copy, glob
     4	import logging
     5	from collections import OrderedDict
     6	from tqdm import tqdm
     7	from models.lightningdit import LightningDiT
     8	from pathlib import Path
     9	from vosr import VOSR, sample_n_loops
    10	from datasets import load_dataset
    11	from dataloaders.realsr_dataset import TxtPairDataset
    12	import gc
    13	
    14	
    15	import torch, timm
    16	from torch.utils.data import DataLoader
    17	from torchvision.utils import make_grid, save_image
    18	from accelerate import Accelerator
    19	from accelerate.logging import get_logger
    20	from accelerate.utils import DistributedType, ProjectConfiguration, set_seed, DistributedDataParallelKwargs
    21	from safetensors.torch import save_file
    22	from diffusers.optimization import get_scheduler
    23	from diffusers.utils import check_min_version, make_image_grid
    24	my_torch_cache_root = 'preset/ckpts/torch_cache'
    25	os.makedirs(my_torch_cache_root, exist_ok=True)
    26	torch.hub.set_dir(my_torch_cache_root)
    27	import torchvision
    28	from torchvision import transforms
    29	from torchvision.transforms import Normalize
    30	from PIL import Image
    31	import math, json, time
    32	from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    33	import pyiqa
    34	import os, random
    35	import numpy as np
    36	from dataloaders.realesrgan_gpu import RealESRGAN_degradation
    37	
    38	import os
    39	import logging
    40	
    41	
    42	torch.set_float32_matmul_precision("high")  # PyTorch 2.x
    43	torch.backends.cuda.matmul.allow_tf32 = True
    44	torch.backends.cudnn.allow_tf32 = True
    45	torch.backends.cudnn.benchmark = True
    46	torch.backends.cudnn.deterministic = False
    47	
    48	if hasattr(torch, '_C') and hasattr(torch._C, '_cuda_setDeviceAllocator'):
    49	    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    50	
    51	def load_model_weights_with_interpolation(accelerator, target_model, state_dict, model_name="model"):
    52	    target_model_state = target_model.state_dict()
    53	    new_state_dict = {}
    54	    
    55	    for k, v in state_dict.items():
    56	        if k in target_model_state:
    57	            if "pos_embed" in k and v.shape != target_model_state[k].shape:
    58	                if accelerator.is_main_process:
    59	                    print(f"[{model_name}] Resizing {k} from {v.shape} to {target_model_state[k].shape}")
    60	                
    61	                v_len = v.shape[1]
    62	                target_len = target_model_state[k].shape[1]
    63	                dim = v.shape[-1]
    64	                
    65	                src_size = int(math.sqrt(v_len))
    66	                tgt_size = int(math.sqrt(target_len))
    67	                
    68	                v_img = v.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2)
    69	                v_img = torch.nn.functional.interpolate(
    70	                    v_img, size=(tgt_size, tgt_size), mode='bicubic', align_corners=False
    71	                )
    72	                v = v_img.permute(0, 2, 3, 1).reshape(1, tgt_size * tgt_size, dim)
    73	            
    74	            if "rope" in k or "freqs_cos" in k or "freqs_sin" in k:
    75	                continue
    76	                
    77	            new_state_dict[k] = v
    78	        else:
    79	            if accelerator.is_main_process:
    80	                print(f"[{model_name}] Skipping key {k} (not in current model)")
    81	
    82	    msg = target_model.load_state_dict(new_state_dict, strict=False)
    83	    if accelerator.is_main_process:
    84	        print(f"[{model_name}] Loaded weights. Missing keys: {len(msg.missing_keys)}")
    85	    skipped = [k for k in state_dict if k not in target_model_state]
    86	    return msg, skipped
    87	         
    88	
    89	def _resolve_ckpt_dir(weight_file_path):
    90	    """
    91	    Given a weight file like .../checkpoint-00010000/clean_weights/ema_model.safetensors,
    92	    walk up to find the checkpoint-XXXXXXXX directory and parse global_step.
    93	    Returns: (ckpt_dir, global_step)  or  (None, 0).
    94	    """
    95	    cur = os.path.abspath(weight_file_path)
    96	    for _ in range(5):
    97	        cur = os.path.dirname(cur)
    98	        basename = os.path.basename(cur)
    99	        if basename.startswith("checkpoint-"):
   100	            try:
   101	                step = int(basename.split("-")[-1])
   102	            except ValueError:
   103	                step = 0
   104	            return cur, step
   105	    return None, 0
   106	
   107	
   108	def find_latest_checkpoint(args):
   109	    """
   110	    Resolve checkpoint path and parse global step.
   111	    - If args.resume_ckpt is a .safetensors / .pth file, trace up to find
   112	      the checkpoint-XXXXXXXX directory for accelerator.load_state().
   113	    - Otherwise auto-discover the latest checkpoint directory.
   114	    Returns: (resume_dir, global_step)
   115	    """
   116	    checkpoint_dir = f"{args.output_dir}/checkpoints"
   117	    resume_ckpt = args.resume_ckpt
   118	
   119	    if resume_ckpt is not None and resume_ckpt != "":
   120	        if os.path.isfile(resume_ckpt):
   121	            ckpt_dir, step = _resolve_ckpt_dir(resume_ckpt)
   122	            if ckpt_dir is not None:
   123	                print(f"resume_ckpt file: {resume_ckpt} -> checkpoint dir: {ckpt_dir} (Step {step})")
   124	                return ckpt_dir, step
   125	            else:
   126	                raise ValueError(
   127	                    f"Cannot locate checkpoint-XXXXXXXX directory from: {resume_ckpt}"
   128	                )
   129	        elif os.path.isdir(resume_ckpt):
   130	            try:
   131	                step = int(os.path.basename(os.path.normpath(resume_ckpt)).split("-")[-1])
   132	            except ValueError:
   133	                step = 0
   134	            return resume_ckpt, step
   135	        else:
   136	            print(f"resume_ckpt does not exist: {resume_ckpt}. Will try auto-discovery.")
   137	
   138	    elif os.path.exists(checkpoint_dir):
   139	        subdirs = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
   140	        if len(subdirs) > 0:
   141	            subdirs.sort(key=lambda x: int(x.split("-")[-1]))
   142	            latest_ckpt_name = subdirs[-1]
   143	            resume_path = os.path.join(checkpoint_dir, latest_ckpt_name)
   144	            
   145	            try:
   146	                ckpt_files = os.listdir(resume_path)
   147	                has_model_file = any(f in ckpt_files for f in ["pytorch_model.bin", "model.safetensors", "pytorch_model.bin.index.json"])
   148	                if not has_model_file:
   149	                    raise ValueError(f"Checkpoint directory missing model files: {resume_path}")
   150	                
   151	                global_step = int(latest_ckpt_name.split("-")[-1])
   152	                print(f"Found latest checkpoint: {resume_path} (Step {global_step})")
   153	                return resume_path, global_step
   154	            except (ValueError, Exception) as e:
   155	                if len(subdirs) >= 2:
   156	                    second_latest_ckpt_name = subdirs[-2]
   157	                    resume_path = os.path.join(checkpoint_dir, second_latest_ckpt_name)
   158	                    try:
   159	                        global_step = int(second_latest_ckpt_name.split("-")[-1])
   160	                        print(f"Latest checkpoint failed ({str(e)}). Using second-latest: {resume_path} (Step {global_step})")
   161	                        return resume_path, global_step
   162	                    except ValueError:
   163	                        global_step = 0
   164	                        print(f"Using second-latest checkpoint: {resume_path} (Step {global_step})")
   165	                        return resume_path, global_step
   166	                else:
   167	                    try:
   168	                        global_step = int(latest_ckpt_name.split("-")[-1])
   169	                    except ValueError:
   170	                        global_step = 0
   171	                    print(f"Warning: latest checkpoint validation failed ({str(e)}), still using: {resume_path} (Step {global_step})")
   172	                    return resume_path, global_step
   173	
   174	    return None, 0
   175	
   176	
   177	
   178	logger = get_logger(__name__)
   179	
   180	
   181	def normalize_report_to(report_to):
   182	    if report_to is None:
   183	        return None
   184	    if isinstance(report_to, str):
   185	        value = report_to.strip()
   186	        if value.lower() in {"", "none", "null", "false", "off", "no"}:
   187	            return None
   188	        return value
   189	    return report_to
   190	
   191	
   192	def report_to_wandb(report_to):
   193	    if report_to is None:
   194	        return False
   195	    if isinstance(report_to, str):
   196	        return report_to.lower() in {"wandb", "all"}
   197	    return any(str(item).lower() in {"wandb", "all"} for item in report_to)
   198	
   199	def filter_collate_fn(batch):
   200	    """
   201	    Collate that keeps only Tensor (and numeric) fields and drops strings.
   202	    Prevents metadata like 'base_name' from breaking accelerate.
   203	    """
   204	    if not batch:
   205	        return {}
   206	        
   207	    filtered_batch = []
   208	    for item in batch:
   209	        clean_item = {}
   210	        for k, v in item.items():
   211	            if isinstance(v, (torch.Tensor, int, float, np.ndarray)):
   212	                clean_item[k] = v
   213	        filtered_batch.append(clean_item)
   214	    
   215	    return torch.utils.data.default_collate(filtered_batch)
   216	
   217	def requires_grad(model, flag=True):
   218	    """
   219	    Set requires_grad flag for all parameters in a model.
   220	    """
   221	    for p in model.parameters():
   222	        p.requires_grad = flag
   223	
   224	class SafeFileHandler(logging.FileHandler):
   225	    """FileHandler that silently ignores flush errors on filesystems that don't support it."""
   226	    def flush(self):
   227	        try:
   228	            super().flush()
   229	        except OSError:
   230	            pass
   231	
   232	    def emit(self, record):
   233	        try:
   234	            super().emit(record)
   235	        except OSError:
   236	            pass
   237	
   238	def create_logger(logging_dir):
   239	    """
   240	    Create a logger that writes to a log file and stdout.
   241	    """
   242	    logging.basicConfig(
   243	        level=logging.INFO,
   244	        format='[\033[34m%(asctime)s\033[0m] %(message)s',
   245	        datefmt='%Y-%m-%d %H:%M:%S',
   246	        handlers=[logging.StreamHandler(), SafeFileHandler(f"{logging_dir}/log.txt")]
   247	    )
   248	    logger = logging.getLogger(__name__)
   249	    return logger
   250	
   251	
   252	@torch.no_grad()
   253	def update_ema(ema_model, model, decay=0.9999):
   254	    """
   255	    Step the EMA model towards the current model.
   256	    Strips DDP (module.) and torch.compile (_orig_mod.) name prefixes.
   257	    """
   258	    ema_params = OrderedDict(ema_model.named_parameters())
   259	    model_params = OrderedDict(model.named_parameters())
   260	
   261	    for name, param in model_params.items():
   262	        if not param.requires_grad:
   263	            continue  # frozen (train_feedback_only): keep the EMA copy bit-identical. Upstream freezes nothing.
   264	        name = name.replace("module.", "")
   265	        name = name.replace("_orig_mod.", "")
   266	        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
   267	        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)
   268	
   269	
   270	def load_dinov2(args, device):
   271	    if args.enc_type == 'dinov2b':
   272	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
   273	    elif args.enc_type == 'dinov2l':
   274	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
   275	    elif args.enc_type == 'dinov2g':
   276	        encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14')
   277	        # encoder.load_state_dict(checkpoint, strict=False)
   278	
   279	    del encoder.head
   280	
   281	    encoder.head = torch.nn.Identity()
   282	
   283	    def forward_with_features(self, x, masks=None):
   284	        # print(f'++++> x_input size is {x.shape}')
   285	        features = {}
   286	        layer_indices = list(range(len(self.blocks)))
   287	
   288	        if isinstance(x, list):
   289	            return self.forward_features_list(x, masks)
   290	
   291	        x = self.prepare_tokens_with_masks(x, masks)
   292	
   293	        for i, blk in enumerate(self.blocks):
   294	            x = blk(x)
   295	            if i in layer_indices:
   296	                features[f'layer_{i}'] = x[:, 1:]
   297	        
   298	        x_norm = self.norm(x)
   299	        # print(f'++++> x_norm size is {x_norm.shape}')
   300	        
   301	        return features, x_norm[:, 1:]
   302	    
   303	    import types
   304	    encoder.forward_with_features = types.MethodType(forward_with_features, encoder)
   305	
   306	    encoder = encoder.to(device)
   307	    encoder.eval()
   308	
   309	    return encoder
   310	
   311	
   312	def preprocess_raw_image(x, args):
   313	    x = x / 255.
   314	    x = torch.nn.functional.interpolate(x, args.dinov2_size, mode='bicubic').clip(0., 1.)
   315	    x = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(x)
   316	    return x
   317	
   318	
   319	def load_config(config_path):
   320	    with open(config_path, 'r') as f:
   321	        config = yaml.safe_load(f)
   322	    return config
   323	
   324	
   325	def load_dataset_config(path):
   326	    txt_paths = []
   327	    probs = []
   328	    with open(path, "r") as f:
   329	        for line in f:
   330	            line = line.strip()
   331	            if not line or line.startswith("#"):
   332	                continue
   333	            parts = [x.strip() for x in line.split(",")]
   334	            if len(parts) == 1:
   335	                dataset_path, repeat = parts[0], 1
   336	            elif len(parts) == 2:
   337	                dataset_path, repeat = parts[0], int(parts[1])
   338	            else:
   339	                raise ValueError(f"Invalid line format: {line}")
   340	            txt_paths.append(dataset_path)
   341	            probs.append(repeat)
   342	    return txt_paths, probs
   343	
   344	
   345	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   346	                       inloop_eval=True, step_log=None, save_full_state=True,
   347	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
   348	                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
   349	PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
   350	
   351	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   352	
   353	
   354	FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
   355	
   356	
   357	def feedback_keys(loop, loop_feedback='hidden'):
   358	    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
   359	    if not loop:
   360	        return set()

 succeeded in 0ms:
     1	"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
     2	Run from the VOSR dir:
     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
     4	"""
     5	import random
     6	from types import SimpleNamespace
     7	
     8	import numpy as np
     9	import pytest
    10	import torch
    11	import torch.nn as nn
    12	
    13	from models.lightningdit import LightningDiT
    14	from models.light_decoder import LightDecoder
    15	from vosr import VOSR, sample_n_loops
    16	
    17	KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
    18	          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
    19	          use_rope=True, use_rmsnorm=True)
    20	
    21	
    22	def grad_ok(g):
    23	    """A gradient is present: not None, every value finite, and not all zero (NaN/inf fail)."""
    24	    return g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0)
    25	
    26	
    27	@pytest.fixture(autouse=True)
    28	def _no_cuda_rng(monkeypatch):
    29	    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    30	    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    31	    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
    32	
    33	
    34	def _models(seed=0):
    35	    torch.manual_seed(seed)
    36	    m0 = LightningDiT(**KW)
    37	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    38	    for p in m0.final_layer.parameters():
    39	        nn.init.normal_(p, std=0.1)
    40	    m1 = LightningDiT(**KW, loop_fuse=True)
    41	    m1.load_state_dict(m0.state_dict(), strict=False)
    42	    return m0, m1
    43	
    44	
    45	def _inputs(B=2, seed=1):
    46	    g = torch.Generator().manual_seed(seed)
    47	    x = torch.randn(B, 8, 8, 8, generator=g)
    48	    t = torch.rand(B, generator=g)
    49	    r = torch.rand(B, generator=g) * t
    50	    z = [torch.randn(B, 16, 32, generator=g)]
    51	    return x, t, r, z
    52	
    53	
    54	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    55	    m0, m1 = _models()
    56	    assert m0.loop_fuse is None
    57	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    58	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    59	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    60	
    61	
    62	def test_upstream_state_dict_load_missing_keys():
    63	    m0, _ = _models()
    64	    looped = LightningDiT(**KW, loop_fuse=True)
    65	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    66	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    67	    plain = LightningDiT(**KW)
    68	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    69	    assert not msg.missing_keys and not msg.unexpected_keys
    70	
    71	
    72	@pytest.mark.parametrize("flexible", [False, True])
    73	def test_zero_fuse_equivalence(flexible):
    74	    m0, m1 = _models()
    75	    m0.eval(), m1.eval()
    76	    x, t, r, z = _inputs()
    77	    with torch.no_grad():
    78	        f0 = m0.forward_flexible if flexible else m0.forward
    79	        f1 = m1.forward_flexible if flexible else m1.forward
    80	        ref = f0(x, t, r, z)
    81	        for n in (1, 2, 3, 4, 8):
    82	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    83	
    84	
    85	@pytest.mark.parametrize("flexible", [False, True])
    86	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    87	    m0, m1 = _models()
    88	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    89	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    90	    x, t, r, z = _inputs()
    91	    with torch.no_grad():
    92	        f1 = m1.forward_flexible if flexible else m1.forward
    93	        ref = m0(x, t, r, z)
    94	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    95	        for n in (2, 3):
    96	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    97	
    98	
    99	def test_n_loops_without_loop_fuse_raises():
   100	    m0, _ = _models()
   101	    x, t, r, z = _inputs()
   102	    with pytest.raises(ValueError):
   103	        m0(x, t, r, z, n_loops=2)
   104	    with pytest.raises(ValueError):
   105	        m0.forward_flexible(x, t, r, z, n_loops=2)
   106	
   107	
   108	def _record_block_grad_mode(model):
   109	    seen = []
   110	    blk = model.blocks[0]
   111	    orig = blk.forward
   112	
   113	    def wrapped(*a, **k):
   114	        seen.append(torch.is_grad_enabled())
   115	        return orig(*a, **k)
   116	    blk.forward = wrapped
   117	    return seen
   118	
   119	
   120	@pytest.mark.parametrize("use_checkpoint", [False, True])
   121	def test_gradient_only_through_last_pass(use_checkpoint):
   122	    _, m1 = _models()
   123	    m1.use_checkpoint = use_checkpoint
   124	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   125	    seen = _record_block_grad_mode(m1)
   126	    x, t, r, z = _inputs()
   127	    out = m1(x, t, r, z, n_loops=3)
   128	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   129	    if not use_checkpoint:
   130	        assert seen == [False, False, True]
   131	    else:
   132	        assert seen == [False, False, False]
   133	    out.square().mean().backward()
   134	    if use_checkpoint:
   135	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   136	        assert len(seen) == 4
   137	    assert grad_ok(m1.loop_fuse.weight.grad)
   138	    assert grad_ok(m1.x_embedder.proj.weight.grad)
   139	
   140	    # the gradient equals that of a manual "previous passes detached" computation
   141	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   142	    m1.zero_grad(set_to_none=True)
   143	    with torch.no_grad():
   144	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   145	    h_prev = passes["hidden"][-1]
   146	    orig_fuse = m1.loop_fuse.forward
   147	    calls = []
   148	
   149	    def fuse_from_fixed_h(h):
   150	        calls.append(1)
   151	        return orig_fuse(h_prev)
   152	    m1.loop_fuse.forward = fuse_from_fixed_h
   153	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   154	    m1.loop_fuse.forward = orig_fuse
   155	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   156	    out2.square().mean().backward()
   157	    for n, g in g_loop.items():
   158	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   159	
   160	
   161	def test_no_grad_respected():
   162	    _, m1 = _models()
   163	    seen = _record_block_grad_mode(m1)
   164	    x, t, r, z = _inputs()
   165	    with torch.no_grad():
   166	        out = m1(x, t, r, z, n_loops=3)
   167	    assert seen == [False, False, False] and not out.requires_grad
   168	
   169	
   170	def test_return_passes():
   171	    _, m1 = _models()
   172	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   173	    x, t, r, z = _inputs()
   174	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   175	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   176	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   177	    assert out.requires_grad
   178	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   179	    with torch.no_grad():
   180	        for k in (1, 2):
   181	            torch.testing.assert_close(passes["outputs"][k - 1], m1(x, t, r, z, n_loops=k))
   182	
   183	
   184	def test_sample_onestep_explicit_noise_and_n_loops():
   185	    _, m1 = _models()
   186	    calls = []
   187	
   188	    class Rec(nn.Module):
   189	        def __init__(self, m):
   190	            super().__init__()
   191	            self.m = m
   192	
   193	        def forward(self, *a, **k):
   194	            calls.append(k.get("n_loops"))
   195	            return self.m(*a, **k)
   196	    vosr = _vosr()
   197	    lq = torch.randn(2, 4, 8, 8)
   198	    z = [torch.randn(2, 16, 32)]
   199	    noise = torch.randn(2, 4, 8, 8)
   200	    a = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise)
   201	    b = vosr.sample_onestep(Rec(m1), lq, venc_fea=z, n_steps=2, n_loops=3, noise=noise.clone())
   202	    assert torch.equal(a, b) and calls == [3, 3, 3, 3]
   203	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False})
   204	    vosr.args.weak_cond_strength_aelq_list = [0.05, 0.25]
   205	    c = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   206	    d = vosr.sample_multistep_fm(tea, lq, venc_fea=z, n_steps=2, noise=noise)
   207	    assert torch.equal(c, d)
   208	
   209	
   210	# ---------------- losses ----------------
   211	
   212	def _vosr():
   213	    args = SimpleNamespace(cond_strength_aelq_list=[5, 1], weak_cond_strength_aelq=0.1,
   214	                           weak_cond_strength_aelq_list=[0.05, 0.25])
   215	    return VOSR(u_weight=1.0, time_dist=["uniform", 0, 1.0], cfg_ratio=0.1, cfg_scale=0.5, interp_type="lin",
   216	                accelerator=SimpleNamespace(device=torch.device("cpu")), args=args)
   217	
   218	
   219	class Recorder(nn.Module):
   220	    def __init__(self, m, log):
   221	        super().__init__()
   222	        self.m, self.log = m, log
   223	
   224	    def forward(self, *a, **k):
   225	        self.log.append(k.get("n_loops", "absent"))
   226	        return self.m(*a, **k)
   227	
   228	
   229	def _decoder_and_lpips():
   230	    dec = LightDecoder(block_out_channels=(32, 32), layers_per_block=1)
   231	    dec.eval().requires_grad_(False)
   232	    feat = nn.Conv2d(3, 8, 3, padding=1).requires_grad_(False)
   233	
   234	    def lpips_fn(a, b):  # differentiable stand-in for pyiqa lpips-vgg (inputs in [0, 1])
   235	        assert a.dtype == torch.float32 and b.dtype == torch.float32
   236	        return (feat(a) - feat(b)).abs().mean(dim=(1, 2, 3))
   237	    return dec, lpips_fn
   238	
   239	
   240	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   241	@pytest.mark.parametrize("n_loops", [1, 3])
   242	def test_loss_sets_forward_backward_and_n_loops(loss_set, n_loops):
   243	    torch.manual_seed(0)
   244	    _, student = _models()
   245	    nn.init.normal_(student.loop_fuse.weight, std=0.01)
   246	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   247	    s_log, t_log = [], []
   248	    s, te = Recorder(student, s_log), Recorder(tea, t_log)
   249	    vosr = _vosr()
   250	    dec, lpips_fn = _decoder_and_lpips()
   251	    B = 2
   252	    lq, hq = torch.randn(B, 4, 8, 8), torch.randn(B, 4, 8, 8)
   253	    z = [torch.randn(B, 16, 32)]
   254	    gt = torch.rand(B, 3, 16, 16) * 2 - 1          # decoder upsamples 2x in this tiny config
   255	    decode_fn = lambda zl: dec(zl / 0.18215)
   256	    if loss_set == "A":
   257	        loss, terms = vosr.loss_recon_onestep(s, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   258	        assert set(terms) == {"recon_mse", "recon_lpips"}
   259	        assert len(s_log) == 1 and not t_log
   260	    elif loss_set == "B":
   261	        loss, _, terms = vosr.loss_fm_distill_rcgm_improved(s, lq, hq, z, model_tea=te, n_loops=n_loops, return_terms=True)
   262	        assert set(terms) == {"v_loss", "u_loss"}
   263	        assert len(s_log) == 4  # v call, u call, 2 rollout calls
   264	    else:
   265	        loss, _, terms = vosr.loss_set_c(s, lq, hq, z, te, gt, decode_fn, lpips_fn, n_loops=n_loops, lambda_recon=0.5)
   266	        assert {"v_loss", "u_loss", "recon_mse", "recon_lpips", "loss_a", "loss_b"} <= set(terms)
   267	        torch.testing.assert_close(loss.detach(), terms["loss_b"] + 0.5 * terms["loss_a"])
   268	        assert len(s_log) == 5
   269	    assert s_log == [n_loops] * len(s_log)
   270	    assert all(v == "absent" for v in t_log)        # teacher never gets n_loops
   271	    assert torch.isfinite(loss)
   272	    loss.backward()
   273	    assert grad_ok(student.x_embedder.proj.weight.grad)
   274	    if n_loops > 1:
   275	        assert grad_ok(student.loop_fuse.weight.grad)
   276	    assert all(p.grad is None for p in tea.parameters())
   277	    assert all(p.grad is None for p in dec.parameters())
   278	
   279	
   280	def test_rcgm_default_call_unchanged_signature():
   281	    # upstream call shape still works and returns (loss, loss)
   282	    _, student = _models()
   283	    vosr = _vosr()
   284	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   285	    out = vosr.loss_fm_distill_rcgm_improved(student, torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   286	                                             [torch.randn(2, 16, 32)], model_tea=tea)
   287	    assert len(out) == 2 and out[0] is out[1]
   288	
   289	
   290	def test_set_a_gradient_reaches_student_not_decoder():
   291	    torch.manual_seed(0)
   292	    _, student = _models()
   293	    dec, lpips_fn = _decoder_and_lpips()
   294	    vosr = _vosr()
   295	    lq = torch.randn(2, 4, 8, 8)
   296	    loss, _ = vosr.loss_recon_onestep(student, lq, [torch.randn(2, 16, 32)], torch.rand(2, 3, 16, 16) * 2 - 1,
   297	                                      lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=1)
   298	    loss.backward()
   299	    assert grad_ok(student.final_layer.linear.weight.grad)
   300	    assert grad_ok(student.blocks[0].attn.qkv.weight.grad)
   301	    assert all(p.grad is None for p in dec.parameters())
   302	    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
   303	
   304	
   305	# ---------------- loop-count sampler ----------------
   306	
   307	def test_sampler_deterministic_uniform_and_isolated():
   308	    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
   309	    a = [sample_n_loops(42, s, 4) for s in range(4000)]
   310	    b = [sample_n_loops(42, s, 4) for s in range(4000)]
   311	    assert a == b
   312	    assert random.getstate() == st[0]
   313	    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
   314	               for x, y in zip(np.random.get_state(), st[1]))
   315	    assert torch.equal(torch.get_rng_state(), st[2])
   316	    assert set(a) == {1, 2, 3, 4}
   317	    counts = np.bincount(a, minlength=5)[1:]
   318	    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
   319	    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
   320	    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
   321	
   322	
   323	
   324	# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
   325	
   326	def _ddp_worker(rank, world, port, find_unused, q):
   327	    import os
   328	    import torch.distributed as dist
   329	    from torch.nn.parallel import DistributedDataParallel as DDP
   330	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   331	    dist.init_process_group("gloo", rank=rank, world_size=world)
   332	    try:
   333	        torch.manual_seed(0)
   334	        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
   335	        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
   336	        x, t, r, z = _inputs(seed=10 + rank)
   337	        for step in range(4):
   338	            n = sample_n_loops(42, step, 2)  # same on every rank
   339	            opt.zero_grad(set_to_none=True)
   340	            m(x, t, r, z, n_loops=n).square().mean().backward()
   341	            opt.step()
   342	        w = m.module.loop_fuse.weight.detach().clone()
   343	        dist.all_reduce(w)
   344	        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
   345	    except Exception as e:  # noqa
   346	        q.put((rank, "err", repr(e)[:200]))
   347	    finally:
   348	        dist.destroy_process_group()
   349	
   350	
   351	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   352	    import torch.multiprocessing as mp
   353	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   354	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   355	    ctx = mp.get_context("spawn")
   356	    q = ctx.Queue()
   357	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   358	    [p.start() for p in procs]
   359	    [p.join(120) for p in procs]
   360	    res = sorted(q.get(timeout=10) for _ in procs)
   361	    assert all(s == "ok" and same for _, s, same in res), res
   362	
   363	
   364	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   365	
   366	def _models_rms(seed=0):
   367	    m0, _ = _models(seed)
   368	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   369	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   370	    return m0, m_rms
   371	
   372	
   373	@pytest.mark.parametrize("flexible", [False, True])
   374	def test_rms_zero_fuse_equivalence(flexible):
   375	    m0, m_rms = _models_rms()
   376	    x, t, r, z = _inputs()
   377	    with torch.no_grad():
   378	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   379	        f = m_rms.forward_flexible if flexible else m_rms
   380	        for n in (1, 2, 4):
   381	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   382	
   383	
   384	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   385	    _, m_none = _models()
   386	    _, m_rms = _models_rms()
   387	    for m in (m_none, m_rms):
   388	        torch.manual_seed(5)
   389	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   390	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   391	    x, t, r, z = _inputs()
   392	    with torch.no_grad():
   393	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   394	        for n in (2, 3):
   395	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   396	        # the fused input is the RMS-normalised state
   397	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   398	        h = p["hidden"][0]
   399	        hn = m_rms._loop_state(h)
   400	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   401	        assert torch.equal(m_none._loop_state(h), h)
   402	    with pytest.raises(AssertionError):
   403	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   404	
   405	
   406	def test_rms_gradient_only_last_pass():
   407	    _, m = _models_rms()
   408	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   409	    seen = _record_block_grad_mode(m)
   410	    x, t, r, z = _inputs()
   411	    m(x, t, r, z, n_loops=3).square().mean().backward()
   412	    assert seen == [False, False, True]
   413	    assert grad_ok(m.loop_fuse.weight.grad)
   414	
   415	
   416	def test_optimizer_param_groups():
   417	    from train_vosr_distill import optimizer_params
   418	    _, m = _models()
   419	    # default: exactly model.parameters() -> one group, as upstream
   420	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   421	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   422	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   423	    assert len(opt.param_groups) == 2
   424	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   425	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   426	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   427	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   428	    # the scheduler scales each group from its own base lr
   429	    from diffusers.optimization import get_scheduler
   430	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   431	    sch.step()
   432	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   433	    m0, _ = _models()
   434	    with pytest.raises(AssertionError):
   435	        optimizer_params(m0, 2e-5, 0.1)
   436	
   437	
   438	# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------
   439	
   440	def _train_mod():
   441	    import train_vosr_distill
   442	    return train_vosr_distill
   443	
   444	
   445	def test_strict_init_both_ways():
   446	    T = _train_mod()
   447	    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
   448	    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
   449	    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
   450	    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
   451	    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
   452	    for missing, unexpected, skipped, loop in [
   453	            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
   454	            (rope + fuse, [], [], False),            # control missing loop_fuse
   455	            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
   456	            (rope + fuse + rembed, [], [], True),
   457	            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
   458	        with pytest.raises(ValueError):
   459	            T.check_strict_init(missing, unexpected, skipped, loop)
   460	    # default (strict_init false) is upstream's permissive load: the check is not called at all
   461	    assert T.LOOPED_DEFAULTS["strict_init"] is False
   462	
   463	
   464	def test_strict_init_against_real_state_dicts():
   465	    T = _train_mod()
   466	    m0, _ = _models()
   467	    sd = m0.state_dict()
   468	    for loop in (False, True):
   469	        target = LightningDiT(**KW, loop_fuse=loop)
   470	        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
   471	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)
   472	
   473	
   474	def test_resume_guard():
   475	    T = _train_mod()
   476	    ns = SimpleNamespace
   477	    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
   478	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
   479	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
   480	    for v in ("", "/some/checkpoint-00002500"):
   481	        with pytest.raises(ValueError, match="rerun the identical command"):
   482	            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))
   483	
   484	
   485	def test_resume_event_record():
   486	    import json
   487	    T = _train_mod()
   488	    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
   489	    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
   490	    json.dumps(rec)
   491	    assert rec["resumed_from_step"] == 2500 and rec["num_processes"] == 4 and rec["local_batch_size"] == 8
   492	    assert rec["global_batch_per_optimizer_step"] == 32 and rec["train_batch_size"] == 32
   493	    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")
   494	
   495	
   496	def test_step_log_terms_single_process():
   497	    T = _train_mod()
   498	    terms = [{"loss": torch.tensor(1.0, requires_grad=True) * 1, "v_loss": torch.tensor(0.5)},
   499	             {"loss": torch.tensor(3.0), "v_loss": torch.tensor(1.5)}]
   500	    st = (torch.get_rng_state(), random.getstate())
   501	    out = T.step_log_terms(terms, lambda t: t.clone())
   502	    assert out == {"loss": 2.0, "v_loss": 1.0}
   503	    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
   504	
   505	
   506	def _reduce_worker(rank, world, port, q):
   507	    import os
   508	    import torch.distributed as dist
   509	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   510	    dist.init_process_group("gloo", rank=rank, world_size=world)
   511	    try:
   512	        T = _train_mod()
   513	        # rank r, two accumulation micro-batches: loss = r + {0, 2} -> local mean r + 1
   514	        terms = [{"loss": torch.tensor(float(rank)), "u": torch.tensor(10.0 * rank)},
   515	                 {"loss": torch.tensor(float(rank) + 2), "u": torch.tensor(10.0 * rank)}]
   516	
   517	        def reduce_mean(t):
   518	            t = t.clone()
   519	            dist.all_reduce(t)
   520	            return t / world
   521	        q.put((rank, T.step_log_terms(terms, reduce_mean)))
   522	    finally:
   523	        dist.destroy_process_group()
   524	
   525	
   526	def test_step_log_terms_reduced_across_ranks():
   527	    import torch.multiprocessing as mp
   528	    ctx = mp.get_context("spawn")
   529	    q = ctx.Queue()
   530	    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
   531	    [p.start() for p in procs]
   532	    [p.join(180) for p in procs]
   533	    res = dict(q.get(timeout=10) for _ in procs)
   534	    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
   535	    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}
   536	
   537	
   538	# ---------------- loop_feedback: 'hidden' (default) / 'hq' / 'both' ----------------
   539	
   540	def _models_fb(mode, seed=0):
   541	    m0, _ = _models(seed)
   542	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   543	    msg = m.load_state_dict(m0.state_dict(), strict=False)
   544	    return m0, m, msg
   545	
   546	
   547	def _inputs_t(B=3, seed=2):
   548	    x, _, _, z = _inputs(B=B, seed=seed)
   549	    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
   550	    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
   551	    return x, t, r, z
   552	
   553	
   554	def test_feedback_modules_and_keys_per_mode():
   555	    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
   556	              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
   557	              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
   558	    for mode, keys in expect.items():
   559	        m0, m, msg = _models_fb(mode)
   560	        assert set(m.state_dict()) - set(m0.state_dict()) == keys
   561	        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
   562	        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
   563	        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
   564	    # default ctor == 'hidden'; non-looped model has no feedback modules
   565	    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
   566	    plain = LightningDiT(**KW)
   567	    assert plain.loop_fuse is None and plain.loop_embed is None
   568	    with pytest.raises(AssertionError):
   569	        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
   570	    with pytest.raises(AssertionError):
   571	        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
   572	
   573	
   574	@pytest.mark.parametrize("mode", ["hq", "both"])
   575	@pytest.mark.parametrize("flexible", [False, True])
   576	def test_feedback_zero_init_equivalence(mode, flexible):
   577	    m0, m, _ = _models_fb(mode)
   578	    x, t, r, z = _inputs_t()
   579	    with torch.no_grad():
   580	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   581	        f = m.forward_flexible if flexible else m
   582	        for n in (1, 2, 3, 4):
   583	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   584	
   585	
   586	@pytest.mark.parametrize("flexible", [False, True])
   587	def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
   588	    m0, m, _ = _models_fb("hq")
   589	    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
   590	    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
   591	    x, t, r, z = _inputs_t()
   592	    with torch.no_grad():
   593	        f = m.forward_flexible if flexible else m
   594	        ref = m0(x, t, r, z)
   595	        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
   596	        for n in (2, 3):
   597	            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
   598	
   599	
   600	def test_hq_fed_back_tensor_is_clean_latent_estimate():
   601	    _, m, _ = _models_fb("both")
   602	    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
   603	        nn.init.normal_(p, std=0.05)
   604	    seen = []
   605	    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
   606	    x, t, r, z = _inputs_t()
   607	    with torch.no_grad():
   608	        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   609	    assert len(seen) == 2                                # passes 2 and 3
   610	    z_t = x[:, -4:]
   611	    for k in (0, 1):
   612	        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
   613	        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)
   614	
   615	
   616	def test_feedback_gradient_only_through_last_pass():
   617	    _, m, _ = _models_fb("both")
   618	    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
   619	        nn.init.normal_(p, std=0.05)
   620	    seen = _record_block_grad_mode(m)
   621	    x, t, r, z = _inputs_t()
   622	    out = m(x, t, r, z, n_loops=3)
   623	    assert seen == [False, False, True]
   624	    out.square().mean().backward()
   625	    assert grad_ok(m.loop_embed.proj.weight.grad) and grad_ok(m.loop_fuse.weight.grad)
   626	    g_loop = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
   627	    # same as feeding pass 3 a fixed (detached) pass-2 state: nothing flows into earlier passes
   628	    m.zero_grad(set_to_none=True)
   629	    with torch.no_grad():
   630	        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
   631	    h2, u2 = passes["hidden"][-1], passes["outputs"][-1]
   632	    orig = m._feedback
   633	    m._feedback = lambda h, u, x_in, t_raw: orig(h2, u2, x_in, t_raw)
   634	    out2 = m(x, t, r, z, n_loops=2)
   635	    del m._feedback
   636	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   637	    out2.square().mean().backward()
   638	    for n, g in g_loop.items():
   639	        torch.testing.assert_close(m.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   640	
   641	
   642	def test_feedback_no_grad_respected_and_return_passes():
   643	    _, m, _ = _models_fb("hq")
   644	    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
   645	    seen = _record_block_grad_mode(m)
   646	    x, t, r, z = _inputs_t()
   647	    with torch.no_grad():
   648	        out = m(x, t, r, z, n_loops=3)
   649	    assert seen == [False, False, False] and not out.requires_grad
   650	    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   651	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   652	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
   653	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   654	    with torch.no_grad():
   655	        for k in (1, 2):
   656	            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
   657	
   658	
   659	def _reference_hidden_loop(m, x, t, r, z, n_loops):
   660	    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
   661	    x0 = m.x_embedder(x)
   662	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
   663	    c0 = m.t_block(c)
   664	    zz = m.mlp_ca(m.layer_norm(z[0]))
   665	    h = None
   666	    for _ in range(n_loops):
   667	        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
   668	        for blk in m.blocks:
   669	            a = blk(a, c0, zz, m.feat_rope)
   670	        h = a
   671	    return m.unpatchify(m.final_layer(h, c))
   672	
   673	
   674	@pytest.mark.parametrize("norm", ["none", "rms"])
   675	def test_default_hidden_mode_matches_previous_algorithm(norm):
   676	    m0, _ = _models()
   677	    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
   678	    m.load_state_dict(m0.state_dict(), strict=False)
   679	    nn.init.normal_(m.loop_fuse.weight, std=0.05)
   680	    x, t, r, z = _inputs_t()
   681	    with torch.no_grad():
   682	        for n in (1, 2, 3):
   683	            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
   684	
   685	
   686	def test_default_model_bit_identical_to_upstream_head(tmp_path):
   687	    import importlib
   688	    import shutil
   689	    import subprocess
   690	    import sys
   691	    try:
   692	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
   693	                             check=True).stdout
   694	    except Exception:
   695	        pytest.skip("git HEAD not available")
   696	    pkg = tmp_path / "upstream_models"
   697	    shutil.copytree("models", pkg)
   698	    (pkg / "lightningdit.py").write_text(src)
   699	    sys.path.insert(0, str(tmp_path))
   700	    try:
   701	        up = importlib.import_module("upstream_models.lightningdit")
   702	    finally:
   703	        sys.path.pop(0)
   704	    torch.manual_seed(0)
   705	    mu = up.LightningDiT(**KW)
   706	    for p in mu.final_layer.parameters():
   707	        nn.init.normal_(p, std=0.1)
   708	    m = LightningDiT(**KW)
   709	    m.load_state_dict(mu.state_dict(), strict=True)
   710	    assert list(m.state_dict()) == list(mu.state_dict())
   711	    x, t, r, z = _inputs_t()
   712	    with torch.no_grad():
   713	        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
   714	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
   715	
   716	
   717	def test_strict_init_per_feedback_mode():
   718	    T = _train_mod()
   719	    m0, _ = _models()
   720	    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
   721	    for mode in ("hidden", "hq", "both"):
   722	        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   723	        msg = m.load_state_dict(sd, strict=False)
   724	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
   725	        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
   726	        for other in {"hidden", "hq", "both"} - {mode}:
   727	            with pytest.raises(ValueError):
   728	                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
   729	        with pytest.raises(ValueError):
   730	            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
   731	    assert T.feedback_keys(False, "hq") == set()
   732	
   733	
   734	@pytest.mark.parametrize("mode", ["hq", "both"])
   735	def test_lr_mult_group_contains_loop_embed(mode):
   736	    T = _train_mod()
   737	    _, m, _ = _models_fb(mode)
   738	    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
   739	    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
   740	    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
   741	    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
   742	    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
   743	    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))
   744	
   745	
   746	def test_loss_set_b_with_hq_feedback_runs():
   747	    torch.manual_seed(0)
   748	    _, m, _ = _models_fb("hq")
   749	    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
   750	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   751	    log = []
   752	    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   753	                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
   754	    loss.backward()
   755	    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
   756	    assert grad_ok(m.loop_embed.proj.weight.grad)
   757	
   758	
   759	def test_all_configs_parse_with_new_default():
   760	    import glob
   761	    import yaml
   762	    T = _train_mod()
   763	    for f in sorted(glob.glob("configs/looped/*.yml")):
   764	        cfg = yaml.safe_load(open(f))
   765	        for k, v in T.LOOPED_DEFAULTS.items():
   766	            cfg.setdefault(k, v)
   767	        assert cfg["loop_feedback"] in ("hidden", "hq", "both"), f
   768	        assert cfg["loop"] or cfg["loop_feedback"] == "hidden", f
   769	        assert cfg["strict_init"] is True, f
   770	        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
   771	        if cfg["loop_fuse_lr_mult"] != 1.0:
   772	            assert cfg["loop"], f
   773	    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
   774	    assert len(outs) == len(set(outs))
   775	
   776	
   777	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
   778	
   779	def _bf16():
   780	    return torch.autocast("cpu", dtype=torch.bfloat16)
   781	
   782	
   783	_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
   784	               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]
   785	
   786	
   787	def _feedback_names(m):
   788	    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   789	
   790	
   791	def _looped(mode, norm="none"):
   792	    m0, _ = _models()
   793	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
   794	    m.load_state_dict(m0.state_dict(), strict=False)
   795	    return m
   796	
   797	
   798	@pytest.mark.parametrize("mode,norm", [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")])
   799	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   800	def test_autocast_bf16_all_gradients_present(mode, norm, n_loops):
   801	    m = _looped(mode, norm)
   802	    x, t, r, z = _inputs_t()
   803	    with _bf16():
   804	        out = m(x, t, r, z, n_loops=n_loops)
   805	    out.float().square().mean().backward()
   806	    for n in _feedback_names(m) + _GRAD_CHECK:
   807	        if n.endswith("bias") and n.startswith("loop_fuse"):
   808	            continue  # bias grad is a plain sum; checked through the weight
   809	        g = m.get_parameter(n).grad
   810	        assert grad_ok(g), (mode, norm, n_loops, n)
   811	
   812	
   813	def _cos(a, b):
   814	    a, b = a.flatten().double(), b.flatten().double()
   815	    return float(a @ b / (a.norm() * b.norm()))
   816	
   817	
   818	@pytest.mark.parametrize("n_loops", [3, 4])
   819	def test_autocast_gradients_match_fp32_direction(n_loops):
   820	    grads = {}
   821	    for amp in (False, True):
   822	        m = _looped("both")
   823	        torch.manual_seed(7)
   824	        for p in (m.loop_fuse.weight, m.loop_embed.proj.weight):
   825	            nn.init.normal_(p, std=0.02)
   826	        x, t, r, z = _inputs_t()
   827	        if amp:
   828	            with _bf16():
   829	                out = m(x, t, r, z, n_loops=n_loops)
   830	        else:
   831	            out = m(x, t, r, z, n_loops=n_loops)
   832	        out.float().square().mean().backward()
   833	        grads[amp] = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
   834	    assert set(grads[True]) == set(grads[False])
   835	    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
   836	        assert _cos(grads[True][n], grads[False][n]) > 0.98, (n, _cos(grads[True][n], grads[False][n]))
   837	
   838	
   839	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
   840	@pytest.mark.parametrize("n_loops", [3, 4])
   841	def test_loss_sets_under_autocast_train_feedback(loss_set, n_loops):
   842	    torch.manual_seed(0)
   843	    m = _looped("both")
   844	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   845	    vosr = _vosr()
   846	    dec, lpips_fn = _decoder_and_lpips()
   847	    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
   848	    gt = torch.rand(2, 3, 16, 16) * 2 - 1
   849	    decode_fn = lambda zl: dec(zl / 0.18215)
   850	    with _bf16():  # one autocast context per micro-batch, as accelerator.autocast() in the training loop
   851	        if loss_set == "A":
   852	            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, decode_fn, lpips_fn, n_loops=n_loops)
   853	        elif loss_set == "B":
   854	            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n_loops)
   855	        else:
   856	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, decode_fn, lpips_fn, n_loops=n_loops)
   857	    loss.float().backward()
   858	    for n in ["loop_fuse.weight", "loop_embed.proj.weight", "blocks.1.mlp.w12.weight", "final_layer.linear.weight"]:
   859	        g = m.get_parameter(n).grad
   860	        assert grad_ok(g), (loss_set, n_loops, n)
   861	
   862	
   863	_COMPILED_PROBE = r'''
   864	import sys, torch
   865	sys.path[:0] = ["tests", "."]
   866	import test_looped as T
   867	bad = []
   868	for mode, norm in [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]:
   869	    for n_loops in (2, 3, 4):
   870	        m = T._looped(mode, norm)
   871	        x, t, r, z = T._inputs_t()
   872	        with T._bf16():
   873	            out = m(x, t, r, z, n_loops=n_loops)
   874	        out.float().square().mean().backward()
   875	        for n in [k for k in T._feedback_names(m) if k.endswith("weight")] + T._GRAD_CHECK:
   876	            g = m.get_parameter(n).grad
   877	            if not T.grad_ok(g):
   878	                bad.append((mode, norm, n_loops, n))
   879	print("BAD", bad)
   880	sys.exit(1 if bad else 0)
   881	'''
   882	
   883	
   884	def test_autocast_gradients_with_torch_compile_cpu(tmp_path):
   885	    """Same as test_autocast_bf16_all_gradients_present, with the model's @torch.compile active
   886	    (inductor CPU backend; needs a C++ compiler). Runs in a subprocess without TORCHDYNAMO_DISABLE."""
   887	    import os
   888	    import shutil
   889	    import subprocess
   890	    import sys
   891	    if shutil.which("g++") is None:
   892	        pytest.skip("no C++ compiler for the inductor CPU backend")
   893	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
   894	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
   895	    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
   896	    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
   897	
   898	
   899	# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
   900	
   901	PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
   902	          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
   903	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
   904	MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
   905	
   906	
   907	def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
   908	    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
   909	    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
   910	    torch.manual_seed(tea_seed)
   911	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   912	    vosr = _vosr()
   913	    dec, lpips_fn = _decoder_and_lpips()
   914	    g = torch.Generator().manual_seed(seed)
   915	    lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
   916	    z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
   917	    cap = {}
   918	    orig_a, orig_u = vosr.loss_recon_onestep, vosr._rcgm_consistency
   919	
   920	    def cap_a(*a, **k):
   921	        out = orig_a(*a, **k)
   922	        cap["A"] = out[0]
   923	        return out
   924	
   925	    def cap_u(*a, **k):
   926	        cap["u"] = orig_u(*a, **k)
   927	        return cap["u"]
   928	    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
   929	    torch.manual_seed(seed)
   930	    with _bf16():
   931	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
   932	                                     lambda_recon=0.5)
   933	    loss_b = loss - 0.5 * cap["A"]
   934	    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1
   935	
   936	
   937	def _grads(term, m, names):
   938	    params = [m.get_parameter(n) for n in names]
   939	    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
   940	    return dict(zip(names, gs))
   941	
   942	
   943	def _missing(gd):
   944	    return sorted(n for n, g in gd.items() if not grad_ok(g))
   945	
   946	
   947	def _set_c_isolated_missing(mode, norm, n_loops):
   948	    m = _looped(mode, norm)
   949	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   950	    terms = _set_c_terms(m, n_loops)
   951	    bad = {}
   952	    for term in ("A", "u", "v"):
   953	        # velocity call has r = t, so r_embedder(r) * (t - r) contributes exactly zero there
   954	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
   955	        miss = _missing(_grads(terms[term], m, nm))
   956	        if miss:
   957	            bad[term] = miss
   958	    return bad
   959	
   960	
   961	@pytest.mark.parametrize("mode,norm", MODES)
   962	@pytest.mark.parametrize("n_loops", [2, 3, 4])
   963	def test_set_c_each_term_trains_every_module(mode, norm, n_loops):
   964	    bad = _set_c_isolated_missing(mode, norm, n_loops)
   965	    assert not bad, bad
   966	
   967	
   968	@pytest.mark.parametrize("mode,norm", MODES)
   969	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
   970	@pytest.mark.parametrize("pre", [None, 1, 3])
   971	def test_gradient_call_is_self_contained(mode, norm, n_loops, pre):
   972	    """A gradient call after arbitrary no-grad use of the model in the same autocast context gives the
   973	    same gradients as that call alone in a fresh context."""
   974	    m = _looped(mode, norm)
   975	    torch.manual_seed(3)
   976	    for n, p in m.named_parameters():
   977	        if n.startswith(("loop_fuse.", "loop_embed.")):
   978	            nn.init.normal_(p, std=0.02)
   979	    x, t, r, z = _inputs_t()
   980	    x2, t2, r2, z2 = _inputs_t(seed=9)
   981	    names = [n for n, _ in m.named_parameters()]
   982	
   983	    def run(pre_n):
   984	        with _bf16():
   985	            if pre_n is not None:
   986	                with torch.no_grad():
   987	                    m(x2, t2, r2, z2, n_loops=pre_n)
   988	                    m.forward_flexible(x2, t2, r2, z2, n_loops=1)
   989	            out = m(x, t, r, z, n_loops=n_loops)
   990	        return _grads(out.float().square().mean(), m, names)
   991	    alone, after = run(None), run(pre)
   992	    for n in names:
   993	        a, b = alone[n], after[n]
   994	        assert (a is None) == (b is None), n
   995	        if a is not None:
   996	            assert torch.equal(a, b), n
   997	    assert not _missing({n: alone[n] for n in PREFIX + CORE})
   998	
   999	
  1000	def test_unlooped_control_set_c_matches_upstream_head(tmp_path):
  1001	    """The un-looped control (no feedback module, so no cache clearing) gives the same set-C gradients as
  1002	    the unmodified upstream LightningDiT, and its reconstruction term reaches every prefix module."""
  1003	    import importlib
  1004	    import shutil
  1005	    import subprocess
  1006	    import sys
  1007	    try:
  1008	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
  1009	                             check=True).stdout
  1010	    except Exception:
  1011	        pytest.skip("git HEAD not available")
  1012	    pkg = tmp_path / "upstream_models_c"
  1013	    shutil.copytree("models", pkg)
  1014	    (pkg / "lightningdit.py").write_text(src)
  1015	    sys.path.insert(0, str(tmp_path))
  1016	    try:
  1017	        up = importlib.import_module("upstream_models_c.lightningdit")
  1018	    finally:
  1019	        sys.path.pop(0)
  1020	
  1021	    class NoLoops(nn.Module):  # upstream forward has no n_loops argument
  1022	        def __init__(self, m):
  1023	            super().__init__()
  1024	            self.m = m
  1025	
  1026	        def forward(self, *a, n_loops=1, **k):
  1027	            assert n_loops == 1
  1028	            return self.m(*a, **k)
  1029	
  1030	    m0, _ = _models()
  1031	    mu = up.LightningDiT(**KW)
  1032	    mu.load_state_dict(m0.state_dict(), strict=True)
  1033	    names = [n for n, _ in m0.named_parameters()]
  1034	    ours = _set_c_terms(m0, 1)
  1035	    theirs = _set_c_terms(NoLoops(mu), 1)
  1036	    for term in ("A", "u", "v", "total"):
  1037	        torch.testing.assert_close(ours[term].detach(), theirs[term].detach(), rtol=0, atol=0)
  1038	        go = _grads(ours[term], m0, names)
  1039	        gu = dict(zip(names, torch.autograd.grad(theirs[term].float(), [mu.get_parameter(n) for n in names],
  1040	                                                 retain_graph=True, allow_unused=True)))
  1041	        for n in names:
  1042	            assert (go[n] is None) == (gu[n] is None), (term, n)
  1043	            if go[n] is not None:
  1044	                assert torch.equal(go[n], gu[n]), (term, n)
  1045	    assert not _missing(_grads(ours["A"], m0, PREFIX + CORE))
  1046	
  1047	
  1048	_COMPILED_SET_C_PROBE = r'''
  1049	import sys, torch
  1050	sys.path[:0] = ["tests", "."]
  1051	import test_looped as T
  1052	torch.cuda.get_rng_state = lambda *a, **k: None   # as the _no_cuda_rng fixture (CPU only)
  1053	torch.cuda.set_rng_state = lambda *a, **k: None
  1054	bad = {}
  1055	for mode, norm in T.MODES:
  1056	    for n_loops in (2, 3, 4):
  1057	        b = T._set_c_isolated_missing(mode, norm, n_loops)
  1058	        if b:
  1059	            bad[(mode, norm, n_loops)] = b
  1060	print("BAD", bad)
  1061	sys.exit(1 if bad else 0)
  1062	'''
  1063	
  1064	
  1065	def test_set_c_isolated_terms_with_torch_compile_cpu(tmp_path):
  1066	    import os
  1067	    import shutil
  1068	    import subprocess
  1069	    import sys
  1070	    if shutil.which("g++") is None:
  1071	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1072	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1073	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1074	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_PROBE], env=env, capture_output=True, text=True,
  1075	                       timeout=2400)
  1076	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
  1077	
  1078	
  1079	def test_grad_ok_helper_rejects_none_nonfinite_and_zero():
  1080	    assert grad_ok(torch.tensor([0.0, 1e-8]))
  1081	    for bad in (None, torch.zeros(3), torch.tensor([1.0, float("nan")]), torch.tensor([float("nan")] * 2),
  1082	                torch.tensor([1.0, float("inf")]), torch.tensor([-float("inf")])):
  1083	        assert not grad_ok(bad), bad
  1084	    # a NaN gradient from a real backward is rejected (the old "None or sum == 0" check let it pass)
  1085	    _, m = _models()
  1086	    x, t, r, z = _inputs()
  1087	    out = m(x, t, r, z)
  1088	    (out.square().mean() * float("nan")).backward()
  1089	    g = m.x_embedder.proj.weight.grad
  1090	    assert g is not None and not bool(g.abs().sum() == 0) and not grad_ok(g)
  1091	
  1092	
  1093	# ---------------- T2: feedback-only training on a frozen backbone ----------------
  1094	
  1095	def test_sample_n_loops_min_depth():
  1096	    base = [sample_n_loops(42, s, 4) for s in range(2000)]
  1097	    # default unchanged: same as min_depth=1 and as the original formula integers(1, max + 1)
  1098	    assert base == [sample_n_loops(42, s, 4, 1) for s in range(2000)]
  1099	    assert base == [int(np.random.default_rng([42, s]).integers(1, 5)) for s in range(2000)]
  1100	    m2 = [sample_n_loops(42, s, 4, 2) for s in range(2000)]
  1101	    assert m2 == [sample_n_loops(42, s, 4, 2) for s in range(2000)] and set(m2) == {2, 3, 4}
  1102	    counts = np.bincount(m2, minlength=5)[2:]
  1103	    assert np.all(np.abs(counts / len(m2) - 1 / 3) < 0.04), counts
  1104	    assert all(sample_n_loops(7, s, 3, 3) == 3 for s in range(20))
  1105	
  1106	
  1107	def _cfg(**kw):
  1108	    T = _train_mod()
  1109	    d = dict(T.LOOPED_DEFAULTS)
  1110	    d.update(pretrained_ckpt="preset/x.safetensors")
  1111	    d.update(kw)
  1112	    return SimpleNamespace(**d)
  1113	
  1114	
  1115	def test_check_loop_config_fails_loudly():
  1116	    T = _train_mod()
  1117	    for ok in (_cfg(), _cfg(loop=True), _cfg(loop=True, loop_min_depth=2),
  1118	               _cfg(loop=True, train_feedback_only=True, loop_min_depth=2),
  1119	               _cfg(loop=True, train_feedback_only=True, loop_min_depth=4)):
  1120	        T.check_loop_config(ok)
  1121	    for bad in (_cfg(loop=True, train_feedback_only=True),                       # min depth 1
  1122	                _cfg(loop=False, train_feedback_only=True, loop_min_depth=2),    # not looped
  1123	                _cfg(loop=True, loop_min_depth=5),                               # min > max
  1124	                _cfg(loop=True, loop_min_depth=0),
  1125	                _cfg(loop=False, loop_min_depth=2),
  1126	                _cfg(loop=True, pretrained_ckpt=T.PRETRAINED_PLACEHOLDER)):
  1127	        with pytest.raises(ValueError):
  1128	            T.check_loop_config(bad)
  1129	
  1130	
  1131	def _frozen_setup(mode, norm="none", lr_mult=1.0):
  1132	    """Looped student initialised from an un-looped 'control', frozen except the feedback modules,
  1133	    with the optimizer and EMA exactly as train_vosr_distill.main builds them."""
  1134	    import copy
  1135	    T = _train_mod()
  1136	    m0, _ = _models()
  1137	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
  1138	    msg = m.load_state_dict(m0.state_dict(), strict=False)
  1139	    T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
  1140	    T.freeze_all_but_feedback(m)
  1141	    opt = torch.optim.AdamW(T.optimizer_params(m, 1e-3, lr_mult, feedback_only=True), lr=1e-3,
  1142	                            betas=(0.9, 0.95), weight_decay=1e-2)
  1143	    ema = copy.deepcopy(m)
  1144	    T.requires_grad(ema, False)
  1145	    return T, m, opt, ema
  1146	
  1147	
  1148	def _train_steps(T, m, opt, ema, loss_set, steps=4, amp=True):
  1149	    vosr = _vosr()
  1150	    dec, lpips_fn = _decoder_and_lpips()
  1151	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
  1152	    used = []
  1153	    for step in range(steps):
  1154	        n = sample_n_loops(42, step, 4, 2)
  1155	        used.append(n)
  1156	        g = torch.Generator().manual_seed(step)
  1157	        lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
  1158	        z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
  1159	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1160	        with ctx:
  1161	            if loss_set == "A":
  1162	                loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n)
  1163	            else:
  1164	                loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n)
  1165	        loss.float().backward()
  1166	        fb_grads = {k: p.grad for k, p in m.named_parameters() if k.startswith(T.FEEDBACK_PREFIXES)}
  1167	        assert all(grad_ok(g_) for g_ in fb_grads.values()), {k: g_ is None for k, g_ in fb_grads.items()}
  1168	        assert all(p.grad is None for k, p in m.named_parameters() if not k.startswith(T.FEEDBACK_PREFIXES))
  1169	        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
  1170	        opt.step()
  1171	        opt.zero_grad(set_to_none=True)
  1172	        T.update_ema(ema, m, 0.9)
  1173	    return used
  1174	
  1175	
  1176	@pytest.mark.parametrize("mode,norm", [("hidden", "rms"), ("hq", "none"), ("both", "none")])
  1177	@pytest.mark.parametrize("loss_set", ["A", "B"])
  1178	def test_train_feedback_only_keeps_backbone_bit_identical(mode, norm, loss_set):
  1179	    T, m, opt, ema = _frozen_setup(mode, norm)
  1180	    fb = lambda k: k.startswith(T.FEEDBACK_PREFIXES)
  1181	    # optimizer holds the feedback parameters only
  1182	    opt_ids = {id(p) for gr in opt.param_groups for p in gr["params"]}
  1183	    assert opt_ids == {id(p) for k, p in m.named_parameters() if fb(k)}
  1184	    raw0 = {k: v.clone() for k, v in m.state_dict().items()}
  1185	    ema0 = {k: v.clone() for k, v in ema.state_dict().items()}
  1186	    x, t, r, z = _inputs_t()
  1187	    with torch.no_grad():
  1188	        out1_fp32 = m(x, t, r, z, n_loops=1)
  1189	        with _bf16():
  1190	            out1_bf16 = m(x, t, r, z, n_loops=1)
  1191	    used = _train_steps(T, m, opt, ema, loss_set)
  1192	    assert set(used) <= {2, 3, 4}
  1193	    for name, sd0, sd in (("raw", raw0, m.state_dict()), ("ema", ema0, ema.state_dict())):
  1194	        for k, v in sd.items():
  1195	            if fb(k):
  1196	                assert not torch.equal(v, sd0[k]), (name, k)     # feedback trained
  1197	            else:
  1198	                assert torch.equal(v, sd0[k]), (name, k)         # backbone bit-identical
  1199	    with torch.no_grad():
  1200	        assert torch.equal(m(x, t, r, z, n_loops=1), out1_fp32)
  1201	        with _bf16():
  1202	            assert torch.equal(m(x, t, r, z, n_loops=1), out1_bf16)
  1203	        assert not torch.equal(m(x, t, r, z, n_loops=2), out1_fp32)
  1204	
  1205	
  1206	def test_train_feedback_only_lr_mult_and_requires_grad():
  1207	    T, m, opt, ema = _frozen_setup("both", lr_mult=3.0)
  1208	    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == pytest.approx(3e-3)
  1209	    assert {k for k, p in m.named_parameters() if p.requires_grad} == \
  1210	        {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}
  1211	    with pytest.raises(AssertionError):
  1212	        T.optimizer_params(_models()[0], 1e-3, 1.0, feedback_only=True)   # un-looped model
  1213	
  1214	
  1215	@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
  1216	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1217	@pytest.mark.parametrize("amp", [False, True])
  1218	def test_frozen_backbone_gradient_reaches_feedback(mode, n_loops, amp):
  1219	    T, m, _, _ = _frozen_setup(mode)
  1220	    x, t, r, z = _inputs_t()
  1221	    ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1222	    with ctx:
  1223	        out = m(x, t, r, z, n_loops=n_loops)
  1224	    out.float().square().mean().backward()
  1225	    for k, p in m.named_parameters():
  1226	        if k.startswith(T.FEEDBACK_PREFIXES):
  1227	            assert grad_ok(p.grad), k
  1228	        else:
  1229	            assert p.grad is None, k
  1230	
  1231	
  1232	def test_frozen_one_pass_step_has_no_trainable_graph():
  1233	    """Why train_feedback_only requires loop_min_depth >= 2: a 1-pass call has nothing to backprop into."""
  1234	    T, m, _, _ = _frozen_setup("hidden")
  1235	    x, t, r, z = _inputs_t()
  1236	    out = m(x, t, r, z, n_loops=1)
  1237	    assert not out.requires_grad
  1238	    with pytest.raises(RuntimeError):
  1239	        out.square().mean().backward()
  1240	
  1241	
  1242	def _ddp_frozen_worker(rank, world, port, q):
  1243	    import os
  1244	    import torch.distributed as dist
  1245	    from torch.nn.parallel import DistributedDataParallel as DDP
  1246	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
  1247	    dist.init_process_group("gloo", rank=rank, world_size=world)
  1248	    try:
  1249	        T, m, _, _ = _frozen_setup("both")
  1250	        ddp = DDP(m, find_unused_parameters=True)
  1251	        opt = torch.optim.AdamW(T.optimizer_params(ddp.module, 1e-3, 1.0, feedback_only=True), lr=1e-3)
  1252	        sd0 = {k: v.clone() for k, v in m.state_dict().items()}
  1253	        x, t, r, z = _inputs_t(seed=20 + rank)
  1254	        for step in range(3):
  1255	            opt.zero_grad(set_to_none=True)
  1256	            ddp(x, t, r, z, n_loops=sample_n_loops(42, step, 4, 2)).square().mean().backward()
  1257	            torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
  1258	            opt.step()
  1259	        frozen_same = all(torch.equal(v, sd0[k]) for k, v in m.state_dict().items()
  1260	                          if not k.startswith(T.FEEDBACK_PREFIXES))
  1261	        w = m.loop_fuse.weight.detach().clone()
  1262	        dist.all_reduce(w)
  1263	        q.put((rank, frozen_same, torch.allclose(w / world, m.loop_fuse.weight), not torch.equal(w / world, sd0["loop_fuse.weight"])))
  1264	    except Exception as e:  # noqa
  1265	        q.put((rank, "err", repr(e)[:300], None))
  1266	    finally:
  1267	        dist.destroy_process_group()
  1268	
  1269	
  1270	def test_ddp_train_feedback_only():
  1271	    import torch.multiprocessing as mp
  1272	    ctx = mp.get_context("spawn")
  1273	    q = ctx.Queue()
  1274	    procs = [ctx.Process(target=_ddp_frozen_worker, args=(r, 2, 29514, q)) for r in range(2)]
  1275	    [p.start() for p in procs]
  1276	    [p.join(180) for p in procs]
  1277	    res = sorted(q.get(timeout=10) for _ in procs)
  1278	    assert all(r[1] is True and r[2] is True and r[3] is True for r in res), res
  1279	
  1280	
  1281	def test_frozen_configs_need_pretrained_override():
  1282	    import yaml
  1283	    T = _train_mod()
  1284	    for f in ("configs/looped/A_fb_rms_frozen.yml", "configs/looped/A_fb_hq_frozen.yml"):
  1285	        cfg = yaml.safe_load(open(f))
  1286	        for k, v in T.LOOPED_DEFAULTS.items():
  1287	            cfg.setdefault(k, v)
  1288	        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
  1289	        with pytest.raises(ValueError, match="placeholder"):
  1290	            T.check_loop_config(SimpleNamespace(**cfg))
  1291	        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
  1292	        T.check_loop_config(SimpleNamespace(**cfg))
  1293	    assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
  1294	    rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
  1295	    assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"
  1296	
  1297	
  1298	# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
  1299	
  1300	FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]

codex
The commit is `234ad87`. Its production diff is small, but the correctness hinges on the full forward control flow and autocast-cache boundaries, so I’m narrowing into those exact regions and locating the prior report before evaluating the claims.
exec
/bin/bash -lc "git show 234ad87:train_vosr_distill.py | nl -ba | sed -n '360,440p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   360	        return set()
   361	    keys = set()
   362	    if loop_feedback in ('hidden', 'both'):
   363	        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
   364	    if loop_feedback in ('hq', 'both'):
   365	        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
   366	    return keys
   367	
   368	
   369	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
   370	    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
   371	    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
   372	    missing = set(missing_keys) - ROPE_BUFFERS
   373	    expected = feedback_keys(loop, loop_feedback)
   374	    if missing != expected or unexpected_keys or skipped_keys:
   375	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   376	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   377	
   378	
   379	def check_resume_ckpt(args):
   380	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   381	    resume_ckpt is not None, which silently moves the output directory."""
   382	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   383	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   384	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   385	
   386	
   387	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   388	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   389	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   390	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   391	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   392	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   393	
   394	
   395	def step_log_terms(step_terms, reduce_mean):
   396	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   397	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   398	    keys = list(step_terms[0])
   399	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   400	    return dict(zip(keys, reduce_mean(local).tolist()))
   401	
   402	
   403	def check_loop_config(args):
   404	    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
   405	    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
   406	        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
   407	    if args.loop_min_depth != 1 and not args.loop:
   408	        raise ValueError("loop_min_depth != 1 requires loop: true")
   409	    lgp = args.loop_grad_passes
   410	    if not (lgp == 'all' or (isinstance(lgp, int) and not isinstance(lgp, bool) and lgp >= 1)):
   411	        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
   412	    if lgp != 1 and not args.loop:
   413	        raise ValueError("loop_grad_passes other than 1 requires loop: true")
   414	    if args.train_feedback_only and not args.loop:
   415	        raise ValueError("train_feedback_only requires loop: true")
   416	    if args.train_feedback_only and args.loop_min_depth < 2:
   417	        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
   418	                         "parameter in the graph)")
   419	    if PRETRAINED_PLACEHOLDER in str(getattr(args, 'pretrained_ckpt', '')):
   420	        raise ValueError(f"pretrained_ckpt is the placeholder {args.pretrained_ckpt!r}: pass "
   421	                         f"--set pretrained_ckpt=<control run clean weights> at launch")
   422	
   423	
   424	def freeze_all_but_feedback(model):
   425	    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
   426	    for n, p in model.named_parameters():
   427	        p.requires_grad_(n.startswith(FEEDBACK_PREFIXES))
   428	
   429	
   430	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0, feedback_only=False):
   431	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   432	    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult.
   433	    feedback_only: the feedback parameters only (one group at lr * loop_fuse_lr_mult)."""
   434	    if feedback_only:
   435	        fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   436	        assert fuse, "train_feedback_only requires loop: true"
   437	        return [{'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   438	    if loop_fuse_lr_mult == 1.0:
   439	        return model.parameters()
   440	    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]

exec
/bin/bash -lc "git show 1f8aea1:models/lightningdit.py | nl -ba | sed -n '560,660p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   560	            torch.clear_autocast_cache()
   561	
   562	    def _loop_state(self, h, eps=1e-6):
   563	        if self.loop_state_norm == 'rms':
   564	            hf = h.float()
   565	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   566	        return h
   567	
   568	    def _feedback(self, h, u_prev, x_in, t_raw):
   569	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   570	        f = None
   571	        if self.loop_fuse is not None:
   572	            f = self.loop_fuse(self._loop_state(h))
   573	        if self.loop_embed is not None:
   574	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   575	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   576	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   577	            z_t = x_in[:, -self.out_channels:]
   578	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   579	            e = self.loop_embed(z_hat)
   580	            f = e if f is None else f + e
   581	        return f
   582	
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and self.loop_embed is not None:
   624	                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
   625	                elif self.loop_embed is not None or return_passes:
   626	                    with torch.no_grad():
   627	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   628	                if return_passes:
   629	                    hidden.append(h.detach())
   630	                    outputs.append(out.detach() if last else u_prev.detach())
   631	        if return_passes:
   632	            return out, {"hidden": hidden, "outputs": outputs}
   633	        return out
   634	    
   635	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   636	        """
   637	        Dynamically generate RoPE for variable-size inputs.
   638	
   639	        Args:
   640	            hw_seq_len: patch grid side length (H // patch_size)
   641	            device: target device
   642	            dtype: target dtype
   643	        Returns:
   644	            A temporary RoPE forward callable.
   645	        """
   646	        if not self.use_rope:
   647	            return None
   648	
   649	        half_head_dim = self.hidden_size // self.num_heads // 2
   650	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   651	
   652	        from einops import repeat
   653	        theta = 10000
   654	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   655	
   656	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   657	
   658	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   659	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   660	

exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '1280,1735p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 234ad87:models/lightningdit.py | nl -ba | sed -n '400,680p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
  1280	
  1281	def test_frozen_configs_need_pretrained_override():
  1282	    import yaml
  1283	    T = _train_mod()
  1284	    for f in ("configs/looped/A_fb_rms_frozen.yml", "configs/looped/A_fb_hq_frozen.yml"):
  1285	        cfg = yaml.safe_load(open(f))
  1286	        for k, v in T.LOOPED_DEFAULTS.items():
  1287	            cfg.setdefault(k, v)
  1288	        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
  1289	        with pytest.raises(ValueError, match="placeholder"):
  1290	            T.check_loop_config(SimpleNamespace(**cfg))
  1291	        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
  1292	        T.check_loop_config(SimpleNamespace(**cfg))
  1293	    assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
  1294	    rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
  1295	    assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"
  1296	
  1297	
  1298	# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
  1299	
  1300	FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
  1301	
  1302	
  1303	def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
  1304	    m0, _ = _models()
  1305	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
  1306	    m.load_state_dict(m0.state_dict(), strict=False)
  1307	    if seed_fb is not None:
  1308	        torch.manual_seed(seed_fb)
  1309	        for k, p in m.named_parameters():
  1310	            if k.startswith(("loop_fuse.", "loop_embed.")):
  1311	                nn.init.normal_(p, std=0.05)
  1312	    return m
  1313	
  1314	
  1315	def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
  1316	    """Hand-written unrolled loop: passes before the last n_grad run without gradient on detached inputs;
  1317	    the last n_grad passes run with gradient and pass hidden state / head output on undetached."""
  1318	    x0 = m.x_embedder(x)
  1319	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
  1320	    c0 = m.t_block(c)
  1321	    zz = m.mlp_ca(m.layer_norm(z[0]))
  1322	    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
  1323	    z_t = x[:, -4:]
  1324	    h = u = None
  1325	    for k in range(n_loops):
  1326	        g = k >= first
  1327	        with torch.set_grad_enabled(g):
  1328	            xa, ca, za = (x0, c0, zz) if g else (x0.detach(), c0.detach(), zz.detach())
  1329	            a = xa
  1330	            if h is not None:
  1331	                if m.loop_fuse is not None:
  1332	                    a = a + m.loop_fuse(m._loop_state(h))
  1333	                if m.loop_embed is not None:
  1334	                    a = a + m.loop_embed(z_t - t.view(-1, 1, 1, 1) * u)
  1335	            for blk in m.blocks:
  1336	                a = blk(a, ca, za, m.feat_rope)
  1337	            h = a
  1338	            if k < n_loops - 1 and m.loop_embed is not None:
  1339	                u = m.unpatchify(m.final_layer(h, c if g else c.detach()))
  1340	                if not g:
  1341	                    u = u.detach()
  1342	    return m.unpatchify(m.final_layer(h, c))
  1343	
  1344	
  1345	def _all_grads(m, out):
  1346	    names = [n for n, _ in m.named_parameters()]
  1347	    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1348	                                               allow_unused=True)))
  1349	
  1350	
  1351	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1352	@pytest.mark.parametrize("n_grad", [2, "all"])
  1353	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1354	def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
  1355	    m = _looped_n(mode, norm, n_grad)
  1356	    x, t, r, z = _inputs_t()
  1357	    out = m(x, t, r, z, n_loops=n_loops)
  1358	    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
  1359	    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
  1360	    g, gr = _all_grads(m, out), _all_grads(m, ref)
  1361	    for n in g:
  1362	        assert (g[n] is None) == (gr[n] is None), n
  1363	        if g[n] is not None:
  1364	            torch.testing.assert_close(g[n], gr[n], rtol=1e-5, atol=1e-7, msg=n)
  1365	    # more than one pass really carries gradient: differs from the last-pass-only gradient
  1366	    if n_loops >= 2:
  1367	        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
  1368	        fb = [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]
  1369	        assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
  1370	
  1371	
  1372	LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
  1373	
  1374	
  1375	@pytest.fixture(scope="module")
  1376	def legacy_lightningdit(tmp_path_factory):
  1377	    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
  1378	    import importlib
  1379	    import shutil
  1380	    import subprocess
  1381	    import sys
  1382	    try:
  1383	        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
  1384	                             text=True, check=True).stdout
  1385	    except Exception:
  1386	        pytest.skip(f"git revision {LEGACY_REV} not available")
  1387	    root = tmp_path_factory.mktemp("legacy")
  1388	    shutil.copytree("models", root / "legacy_models")
  1389	    (root / "legacy_models" / "lightningdit.py").write_text(src)
  1390	    sys.path.insert(0, str(root))
  1391	    try:
  1392	        mod = importlib.import_module("legacy_models.lightningdit")
  1393	    finally:
  1394	        sys.path.pop(0)
  1395	    assert "loop_grad_passes" not in src
  1396	    return mod
  1397	
  1398	
  1399	def _count_heads(m):
  1400	    calls = []
  1401	    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
  1402	    return calls
  1403	
  1404	
  1405	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1406	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1407	@pytest.mark.parametrize("explicit", [False, True])
  1408	def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
  1409	    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
  1410	    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
  1411	    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
  1412	    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
  1413	    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
  1414	    old.load_state_dict(new.state_dict(), strict=True)
  1415	    heads = {"new": _count_heads(new), "old": _count_heads(old)}
  1416	    x, t, r, z = _inputs_t()
  1417	    x2, t2, r2, z2 = _inputs_t(seed=9)
  1418	    names = [n for n, _ in new.named_parameters()]
  1419	
  1420	    def run(m, amp, rp, pre):
  1421	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1422	        rng0 = torch.get_rng_state()
  1423	        with ctx:
  1424	            if pre:
  1425	                with torch.no_grad():
  1426	                    m(x2, t2, r2, z2, n_loops=3)
  1427	            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
  1428	        out = res[0] if rp else res
  1429	        assert torch.equal(torch.get_rng_state(), rng0)
  1430	        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1431	                                                allow_unused=True)))
  1432	        return out, (res[1] if rp else None), g
  1433	
  1434	    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
  1435	                         (True, False, True)]:
  1436	        for k in heads:
  1437	            heads[k].clear()
  1438	        o_new, p_new, g_new = run(new, amp, rp, pre)
  1439	        o_old, p_old, g_old = run(old, amp, rp, pre)
  1440	        assert torch.equal(o_new, o_old), (amp, rp, pre)
  1441	        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
  1442	        if rp:
  1443	            for key in ("hidden", "outputs"):
  1444	                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
  1445	        for n in names:
  1446	            a, b = g_new[n], g_old[n]
  1447	            assert (a is None) == (b is None), (amp, rp, pre, n)
  1448	            if a is not None:
  1449	                assert torch.equal(a, b), (amp, rp, pre, n)
  1450	
  1451	
  1452	def test_loop_grad_passes_rejects_bool():
  1453	    T = _train_mod()
  1454	    for b in (True, False):
  1455	        with pytest.raises(AssertionError):
  1456	            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
  1457	        with pytest.raises(ValueError, match="loop_grad_passes"):
  1458	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
  1459	    for bad in (0, -2, 2.0, "some", None):
  1460	        with pytest.raises(ValueError):
  1461	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
  1462	    with pytest.raises(ValueError):
  1463	        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
  1464	    for ok in (1, 2, 7, "all"):
  1465	        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
  1466	    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
  1467	
  1468	
  1469	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1470	@pytest.mark.parametrize("n_grad", [2, "all"])
  1471	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1472	def test_grad_passes_bf16_match_uncached_autocast(mode, norm, n_grad, n_loops):
  1473	    """Under bf16 autocast the gradients match those computed with the autocast cache disabled (every use
  1474	    casts afresh, so no graph-less cast can be reused), are finite and non-zero, and point like fp32.
  1475	    Not bit-equal: with the cache, passes share one bf16 weight cast, so their gradient contributions are
  1476	    summed in bf16 before the fp32 cast; a lost pass would be an O(1) relative error, not O(1e-3)."""
  1477	    m = _looped_n(mode, norm, n_grad)
  1478	    x, t, r, z = _inputs_t()
  1479	    with _bf16():
  1480	        out = m(x, t, r, z, n_loops=n_loops)
  1481	    g = _all_grads(m, out)
  1482	    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
  1483	        out_nc = m(x, t, r, z, n_loops=n_loops)
  1484	    gnc = _all_grads(m, out_nc)
  1485	    assert torch.equal(out, out_nc)
  1486	    for n in g:
  1487	        assert (g[n] is None) == (gnc[n] is None), n
  1488	        if g[n] is not None and gnc[n].norm() > 0:
  1489	            rel = float((g[n] - gnc[n]).norm() / gnc[n].norm())
  1490	            assert rel < 0.02, (n, rel)
  1491	    check = PREFIX + CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed."))]
  1492	    assert not _missing({n: g[n] for n in check})
  1493	    g32 = _all_grads(m, m(x, t, r, z, n_loops=n_loops))
  1494	    for n in CORE + [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]:
  1495	        assert _cos(g[n], g32[n]) > 0.98, (n, _cos(g[n], g32[n]))
  1496	
  1497	
  1498	@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
  1499	@pytest.mark.parametrize("n_grad", [2, "all"])
  1500	def test_grad_passes_zero_init_equivalence(mode, n_grad):
  1501	    m0, _ = _models()
  1502	    m = _looped_n(mode, n_grad=n_grad, seed_fb=None)
  1503	    x, t, r, z = _inputs_t()
  1504	    with torch.no_grad():
  1505	        ref, ref_f = m0(x, t, r, z), m0.forward_flexible(x, t, r, z)
  1506	        for n in (1, 2, 3, 4):
  1507	            assert torch.equal(m(x, t, r, z, n_loops=n), ref)
  1508	            assert torch.equal(m.forward_flexible(x, t, r, z, n_loops=n), ref_f)
  1509	    out = m(x, t, r, z, n_loops=3)                     # with grad: same value too
  1510	    assert torch.equal(out.detach(), ref)
  1511	
  1512	
  1513	@pytest.mark.parametrize("n_grad,expect", [(1, [False, False, True]), (2, [False, True, True]),
  1514	                                           ("all", [True, True, True]), (5, [True, True, True])])
  1515	def test_grad_passes_grad_mode_per_pass_and_no_grad(n_grad, expect):
  1516	    m = _looped_n("both", n_grad=n_grad)
  1517	    seen = _record_block_grad_mode(m)
  1518	    x, t, r, z = _inputs_t()
  1519	    m(x, t, r, z, n_loops=3)
  1520	    assert seen == expect
  1521	    seen.clear()
  1522	    with torch.no_grad():
  1523	        out = m(x, t, r, z, n_loops=3)
  1524	    assert seen == [False] * 3 and not out.requires_grad
  1525	    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
  1526	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
  1527	
  1528	
  1529	def test_grad_passes_ctor_validation():
  1530	    for bad in (0, -1, "some", 2.0):
  1531	        with pytest.raises(AssertionError):
  1532	            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
  1533	    with pytest.raises(AssertionError):
  1534	        LightningDiT(**KW, loop_grad_passes=2)          # not looped
  1535	    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"
  1536	
  1537	
  1538	def _set_c_isolated_missing_n(mode, norm, n_loops, n_grad):
  1539	    m = _looped_n(mode, norm, n_grad, seed_fb=None)
  1540	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
  1541	    terms = _set_c_terms(m, n_loops)
  1542	    bad = {}
  1543	    for term in ("A", "u", "v"):
  1544	        nm = [n for n in names if not (term == "v" and n.startswith("r_embedder"))]
  1545	        miss = _missing(_grads(terms[term], m, nm))
  1546	        if miss:
  1547	            bad[term] = miss
  1548	    return bad
  1549	
  1550	
  1551	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1552	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1553	def test_grad_passes_two_set_c_each_term_trains_every_module(mode, norm, n_loops):
  1554	    bad = _set_c_isolated_missing_n(mode, norm, n_loops, 2)
  1555	    assert not bad, bad
  1556	
  1557	
  1558	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1559	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1560	@pytest.mark.parametrize("pre", [1, 3])
  1561	def test_grad_passes_two_call_is_self_contained(mode, norm, n_loops, pre):
  1562	    m = _looped_n(mode, norm, 2)
  1563	    x, t, r, z = _inputs_t()
  1564	    x2, t2, r2, z2 = _inputs_t(seed=9)
  1565	    names = [n for n, _ in m.named_parameters()]
  1566	
  1567	    def run(pre_n):
  1568	        with _bf16():
  1569	            if pre_n is not None:
  1570	                with torch.no_grad():
  1571	                    m(x2, t2, r2, z2, n_loops=pre_n)
  1572	            out = m(x, t, r, z, n_loops=n_loops)
  1573	        return _grads(out.float().square().mean(), m, names)
  1574	    alone, after = run(None), run(pre)
  1575	    for n in names:
  1576	        assert (alone[n] is None) == (after[n] is None), n
  1577	        if alone[n] is not None:
  1578	            assert torch.equal(alone[n], after[n]), n
  1579	
  1580	
  1581	@pytest.mark.parametrize("loss_set", ["A", "B", "C"])
  1582	@pytest.mark.parametrize("n_grad", [2, "all"])
  1583	def test_grad_passes_loss_sets_run(loss_set, n_grad):
  1584	    m = _looped_n("both", n_grad=n_grad)
  1585	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
  1586	    vosr = _vosr()
  1587	    dec, lpips_fn = _decoder_and_lpips()
  1588	    lq, hq, z = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), [torch.randn(2, 16, 32)]
  1589	    gt = torch.rand(2, 3, 16, 16) * 2 - 1
  1590	    with _bf16():
  1591	        if loss_set == "A":
  1592	            loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
  1593	        elif loss_set == "B":
  1594	            loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=4)
  1595	        else:
  1596	            loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=4)
  1597	    loss.float().backward()
  1598	    assert torch.isfinite(loss)
  1599	    for n in ["loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"] + PREFIX[:1] + CORE:
  1600	        assert grad_ok(m.get_parameter(n).grad), n
  1601	
  1602	
  1603	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1604	@pytest.mark.parametrize("n_loops", [3, 4])
  1605	def test_grad_passes_bf16_extra_pass_contribution_kept(mode, norm, n_loops):
  1606	    """The extra gradient that N = 2 adds over N = 1 (the earlier gradient-carrying pass) survives bf16
  1607	    autocast: it matches the cache-disabled computation (relative error ~0.005-0.2 from bf16 summation).
  1608	    If the cache clear sat before the last pass instead of the first gradient pass, this part would be
  1609	    lost entirely (relative error 1.0)."""
  1610	    deltas = {}
  1611	    for cache in (True, False):
  1612	        gs = {}
  1613	        for ng in (2, 1):
  1614	            m = _looped_n(mode, norm, ng)
  1615	            x, t, r, z = _inputs_t()
  1616	            with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=cache):
  1617	                o = m(x, t, r, z, n_loops=n_loops)
  1618	            gs[ng] = _all_grads(m, o)
  1619	        deltas[cache] = {n: gs[2][n] - gs[1][n] for n in ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight",
  1620	                                                          "final_layer.linear.weight"]}
  1621	    for n, du in deltas[False].items():
  1622	        dc = deltas[True][n]
  1623	        if du.norm() == 0:
  1624	            assert dc.norm() == 0, n
  1625	            continue
  1626	        rel = float((dc - du).norm() / du.norm())
  1627	        assert rel < 0.5, (n, rel)
  1628	
  1629	
  1630	_COMPILED_SET_C_N2_PROBE = r'''
  1631	import sys, torch
  1632	sys.path[:0] = ["tests", "."]
  1633	import test_looped as T
  1634	torch.cuda.get_rng_state = lambda *a, **k: None
  1635	torch.cuda.set_rng_state = lambda *a, **k: None
  1636	bad = {}
  1637	for mode, norm in T.FB_MODES:
  1638	    for n_loops in (2, 3, 4):
  1639	        b = T._set_c_isolated_missing_n(mode, norm, n_loops, 2)
  1640	        if b:
  1641	            bad[(mode, norm, n_loops)] = b
  1642	print("BAD", bad)
  1643	sys.exit(1 if bad else 0)
  1644	'''
  1645	
  1646	
  1647	def test_grad_passes_two_set_c_with_torch_compile_cpu(tmp_path):
  1648	    import os
  1649	    import shutil
  1650	    import subprocess
  1651	    import sys
  1652	    if shutil.which("g++") is None:
  1653	        pytest.skip("no C++ compiler for the inductor CPU backend")
  1654	    env = {k: v for k, v in os.environ.items() if k != "TORCHDYNAMO_DISABLE"}
  1655	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
  1656	    p = subprocess.run([sys.executable, "-c", _COMPILED_SET_C_N2_PROBE], env=env, capture_output=True, text=True,
  1657	                       timeout=2400)
  1658	    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
  1659	
  1660	
  1661	def test_bp2_config():
  1662	    import yaml
  1663	    T = _train_mod()
  1664	    cfg = yaml.safe_load(open("configs/looped/A_loop_rms_bp2.yml"))
  1665	    base = yaml.safe_load(open("configs/looped/A_loop_rms.yml"))
  1666	    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
  1667	    assert cfg["train_batch_size"] * cfg["gradient_accumulation_steps"] == 32
  1668	    assert cfg["train_batch_size"] * 2 == base["train_batch_size"]
  1669	    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
  1670	    for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
  1671	        assert cfg[k] == base[k], k
  1672	
  1673	
  1674	# ---------------- BP-01: return_passes diagnostics must not break gradients (eager bf16) ----------------
  1675	
  1676	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1677	@pytest.mark.parametrize("n_grad", [1, 2, "all"])
  1678	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1679	def test_return_passes_keeps_gradients_bf16(mode, norm, n_grad, n_loops):
  1680	    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
  1681	    and feedback parameter a finite non-zero gradient equal to the same call without return_passes."""
  1682	    m = _looped_n(mode, norm, n_grad)
  1683	    x, t, r, z = _inputs_t()
  1684	    names = [n for n, _ in m.named_parameters()]
  1685	    grads = {}
  1686	    for rp in (False, True):
  1687	        with _bf16():
  1688	            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
  1689	        out = res[0] if rp else res
  1690	        grads[rp] = _grads(out.float().square().mean(), m, names)
  1691	        if rp:
  1692	            assert len(res[1]["outputs"]) == n_loops and all(not v.requires_grad for v in res[1]["outputs"])
  1693	    heads = [n for n in names if n.startswith("final_layer.")]
  1694	    must = heads + PREFIX + CORE + [n for n in names if n.startswith(("loop_fuse.", "loop_embed."))]
  1695	    for n in must:
  1696	        assert grad_ok(grads[True][n]), n
  1697	    for n in names:
  1698	        a, b = grads[False][n], grads[True][n]
  1699	        assert (a is None) == (b is None), n
  1700	        if a is not None:
  1701	            assert torch.equal(a, b), n

 succeeded in 0ms:
   400	        )
   401	
   402	        self.blocks = nn.ModuleList([
   403	            LightningDiTBlock(hidden_size, 
   404	                     num_heads, 
   405	                     mlp_ratio=mlp_ratio, 
   406	                     use_qknorm=use_qknorm, 
   407	                     use_swiglu=use_swiglu, 
   408	                     use_rmsnorm=use_rmsnorm,
   409	                     wo_shift=wo_shift,
   410	                     z_dims=z_dims,
   411	                     num_fused_layers=num_fused_layers,
   412	                     encdim_ratio=encdim_ratio,
   413	                     ) for _ in range(depth)
   414	        ])
   415	        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels, use_rmsnorm=use_rmsnorm)
   416	
   417	        self.z_dims = z_dims
   418	        if self.z_dims is not None:
   419	            self.num_fused_layers = num_fused_layers
   420	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   421	            approx_gelu = lambda: nn.GELU(approximate="tanh")
   422	            self.layer_norm = nn.LayerNorm(self.z_dims)
   423	            self.mlp_ca = Mlp(
   424	                in_features=self.z_dims,
   425	                hidden_features=hidden_size * encdim_ratio,
   426	                out_features=hidden_size,
   427	                act_layer=approx_gelu,
   428	                drop=0
   429	            )
   430	            
   431	        self.auxiliary_time_cond = auxiliary_time_cond
   432	        if auxiliary_time_cond:
   433	            self.r_embedder = TimestepEmbedder(hidden_size)
   434	        else:
   435	            self.r_embedder = None
   436	
   437	        # Looping: zero-initialised Linear(D, D) that feeds the previous pass's final hidden
   438	        # state back into the anchor tokens. Absent by default (exactly upstream).
   439	        # loop_feedback (only with loop_fuse=True, which enables looping): 'hidden' feeds the last hidden
   440	        # state through loop_fuse; 'hq' feeds the previous pass's clean-latent estimate through loop_embed
   441	        # (a patch embedding of the latent); 'both' adds the two. All feedback modules are zero-initialised.
   442	        assert loop_feedback in ('hidden', 'hq', 'both'), loop_feedback
   443	        assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
   444	        self.loop_feedback = loop_feedback
   445	        # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
   446	        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and not isinstance(loop_grad_passes, bool)
   447	                                             and loop_grad_passes >= 1), loop_grad_passes
   448	        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
   449	        self.loop_grad_passes = loop_grad_passes
   450	        self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
   451	        self.loop_embed = (PatchEmbed(input_size, patch_size, out_channels, hidden_size, bias=True, strict_img_size=False)
   452	                           if loop_fuse and loop_feedback != 'hidden' else None)
   453	        # 'rms': fed-back state is RMS-normalised per token (no parameters) before loop_fuse.
   454	        assert loop_state_norm in ('none', 'rms'), loop_state_norm
   455	        self.loop_state_norm = loop_state_norm
   456	
   457	        self.initialize_weights()
   458	        if self.loop_fuse is not None:
   459	            nn.init.zeros_(self.loop_fuse.weight)
   460	            nn.init.zeros_(self.loop_fuse.bias)
   461	        if self.loop_embed is not None:
   462	            nn.init.zeros_(self.loop_embed.proj.weight)
   463	            nn.init.zeros_(self.loop_embed.proj.bias)
   464	
   465	    def initialize_weights(self):
   466	        # Initialize transformer layers:
   467	        def _basic_init(module):
   468	            if isinstance(module, nn.Linear):
   469	                torch.nn.init.xavier_uniform_(module.weight)
   470	                if module.bias is not None:
   471	                    nn.init.constant_(module.bias, 0)
   472	        self.apply(_basic_init)
   473	
   474	        # Initialize (and freeze) pos_embed by sin-cos embedding:
   475	        # pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
   476	        # self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
   477	
   478	        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
   479	        w = self.x_embedder.proj.weight.data
   480	        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
   481	        nn.init.constant_(self.x_embedder.proj.bias, 0)
   482	
   483	        # Initialize label embedding table:
   484	        # nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)
   485	
   486	        # Initialize timestep embedding MLP:
   487	        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
   488	        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
   489	        if self.auxiliary_time_cond:
   490	            nn.init.normal_(self.r_embedder.mlp[0].weight, std=0.02)
   491	            nn.init.normal_(self.r_embedder.mlp[2].weight, std=0.02)
   492	
   493	
   494	        nn.init.normal_(self.t_block[1].weight, std=0.02)
   495	
   496	        # Zero-out output layers:
   497	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
   498	        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
   499	        nn.init.constant_(self.final_layer.linear.weight, 0)
   500	        nn.init.constant_(self.final_layer.linear.bias, 0)
   501	
   502	    def unpatchify(self, x):
   503	        """
   504	        x: (N, T, patch_size**2 * C)
   505	        imgs: (N, H, W, C)
   506	        """
   507	        c = self.out_channels
   508	        p = self.x_embedder.patch_size[0]
   509	        h = w = int(x.shape[1] ** 0.5)
   510	        assert h * w == x.shape[1]
   511	
   512	        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
   513	        x = torch.einsum('nhwpqc->nchpwq', x)
   514	        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
   515	        return imgs
   516	
   517	    def enable_fused_attn(self):
   518	        for block in self.blocks:
   519	            block.attn.fused_attn = True
   520	            block.cross_attn.fused_attn = True
   521	            
   522	    
   523	    def disable_fused_attn(self):
   524	        for block in self.blocks:
   525	            block.attn.fused_attn = False
   526	            block.cross_attn.fused_attn = False
   527	
   528	    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   529	        """
   530	        Forward pass of LightningDiT.
   531	        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
   532	        t: (N,) tensor of diffusion timesteps
   533	        r: (N,) tensor of auxiliary timesteps (shortcut endpoint)
   534	        """
   535	
   536	        self._fresh_autocast_casts()
   537	        x_in = x
   538	        x = self.x_embedder(x)
   539	        t_raw = t                                                        # (N,) save raw timestep
   540	        t = self.t_embedder(t)                                          # (N, D)
   541	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   542	        c = t + r                                                        # (N, D)
   543	
   544	        c0 = self.t_block(c)
   545	
   546	        if self.z_dims is not None:
   547	            z = z[0]
   548	            z = self.layer_norm(z)  
   549	            z = self.mlp_ca(z)  
   550	
   551	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   552	
   553	    def _fresh_autocast_casts(self):
   554	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   555	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   556	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   557	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   558	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   559	                and torch.is_grad_enabled() and _autocast_active()):
   560	            torch.clear_autocast_cache()
   561	
   562	    def _loop_state(self, h, eps=1e-6):
   563	        if self.loop_state_norm == 'rms':
   564	            hf = h.float()
   565	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   566	        return h
   567	
   568	    def _feedback(self, h, u_prev, x_in, t_raw):
   569	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   570	        f = None
   571	        if self.loop_fuse is not None:
   572	            f = self.loop_fuse(self._loop_state(h))
   573	        if self.loop_embed is not None:
   574	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   575	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   576	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   577	            z_t = x_in[:, -self.out_channels:]
   578	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   579	            e = self.loop_embed(z_hat)
   580	            f = e if f is None else f + e
   581	        return f
   582	
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
   624	                    # graph kept into the next gradient pass (hq/both). When only return_passes needs it
   625	                    # (hidden mode) the head still runs with grad: a no-grad head here, after the first-carry
   626	                    # clear, would cache graph-less head casts that the final head then reuses. Its output
   627	                    # only goes to the detached outputs list, so it adds no gradient.
   628	                    u_prev = self.unpatchify(self.final_layer(h, c))
   629	                elif self.loop_embed is not None or return_passes:
   630	                    with torch.no_grad():
   631	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   632	                if return_passes:
   633	                    hidden.append(h.detach())
   634	                    outputs.append(out.detach() if last else u_prev.detach())
   635	        if return_passes:
   636	            return out, {"hidden": hidden, "outputs": outputs}
   637	        return out
   638	    
   639	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   640	        """
   641	        Dynamically generate RoPE for variable-size inputs.
   642	
   643	        Args:
   644	            hw_seq_len: patch grid side length (H // patch_size)
   645	            device: target device
   646	            dtype: target dtype
   647	        Returns:
   648	            A temporary RoPE forward callable.
   649	        """
   650	        if not self.use_rope:
   651	            return None
   652	
   653	        half_head_dim = self.hidden_size // self.num_heads // 2
   654	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   655	
   656	        from einops import repeat
   657	        theta = 10000
   658	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   659	
   660	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   661	
   662	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   663	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   664	
   665	        from .pos_embed import broadcat
   666	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   667	
   668	        freqs_cos = freqs.cos().view(-1, freqs.shape[-1]).to(dtype)
   669	        freqs_sin = freqs.sin().view(-1, freqs.shape[-1]).to(dtype)
   670	
   671	        def dynamic_rope_fn(t_input):
   672	            from .pos_embed import rotate_half
   673	            return t_input * freqs_cos + rotate_half(t_input) * freqs_sin
   674	
   675	        return dynamic_rope_fn
   676	
   677	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   678	        """
   679	        Forward pass that supports variable input sizes.
   680	        Unlike the standard forward, this dynamically generates RoPE

exec
/bin/bash -lc "git show 423bdd1:models/lightningdit.py | nl -ba | sed -n '540,650p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   540	        if self.z_dims is not None:
   541	            z = z[0]
   542	            z = self.layer_norm(z)  
   543	            z = self.mlp_ca(z)  
   544	
   545	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   546	
   547	    def _fresh_autocast_casts(self):
   548	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   549	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   550	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   551	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   552	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   553	                and torch.is_grad_enabled() and _autocast_active()):
   554	            torch.clear_autocast_cache()
   555	
   556	    def _loop_state(self, h, eps=1e-6):
   557	        if self.loop_state_norm == 'rms':
   558	            hf = h.float()
   559	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   560	        return h
   561	
   562	    def _feedback(self, h, u_prev, x_in, t_raw):
   563	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   564	        f = None
   565	        if self.loop_fuse is not None:
   566	            f = self.loop_fuse(self._loop_state(h))
   567	        if self.loop_embed is not None:
   568	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   569	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   570	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   571	            z_t = x_in[:, -self.out_channels:]
   572	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   573	            e = self.loop_embed(z_hat)
   574	            f = e if f is None else f + e
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   617	                    outputs.append(out.detach() if last else u_prev)
   618	        if return_passes:
   619	            return out, {"hidden": hidden, "outputs": outputs}
   620	        return out
   621	    
   622	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   623	        """
   624	        Dynamically generate RoPE for variable-size inputs.
   625	
   626	        Args:
   627	            hw_seq_len: patch grid side length (H // patch_size)
   628	            device: target device
   629	            dtype: target dtype
   630	        Returns:
   631	            A temporary RoPE forward callable.
   632	        """
   633	        if not self.use_rope:
   634	            return None
   635	
   636	        half_head_dim = self.hidden_size // self.num_heads // 2
   637	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   638	
   639	        from einops import repeat
   640	        theta = 10000
   641	        freqs = 1. / (theta ** (torch.arange(0, half_head_dim, 2, device=device)[:(half_head_dim // 2)].float() / half_head_dim))
   642	
   643	        t = torch.arange(hw_seq_len, device=device).float() / hw_seq_len * pt_seq_len
   644	
   645	        freqs = torch.einsum('..., f -> ... f', t, freqs)
   646	        freqs = repeat(freqs, '... n -> ... (n r)', r=2)
   647	
   648	        from .pos_embed import broadcat
   649	        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim=-1)
   650	

exec
/bin/bash -lc "rg --files /mnt/sde/hyunbin/LoopedVOSR | rg 'gate2_bptt_r1_out\\.md"'$'"'" in /mnt/sde/hyunbin/LoopedVOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR/project/reviews/gate2_bptt_r1_out.md

exec
/bin/bash -lc "sed -n '1,280p' project/reviews/gate2_bptt_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a2687b-77c4-7403-8fb3-424f5f8952cb
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You have passed the training side, the evaluation side, and the feedback feature with its autocast gradient fix. This review covers ONE new commit that changes the reviewed loop routine. Verify everything against the code; do not take the author's word for anything.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (git branch `looped`). The commit under review is the one whose subject starts with "Add gradient through the last N passes (loop_grad_passes)"; find it with `git log --oneline -6` and review `git show <sha>`. Files in it: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/A_loop_rms_bp2.yml`, `tests/test_looped.py`. It sits on top of two other unreviewed-at-dispatch commits (feedback-only training; evaluation diagnostics) that have their own reviews running; judge THIS commit's diff, reading file contents at the commit with `git show <sha>:<path>`, and ignore the working tree, which may hold later edits. Specification: `project/plan.md` section 11.16 ("Gradient through the last two passes") and 11.13 (the autocast gradient bug and its fix). Earlier reports: `project/reviews/`, in particular `gate2_feedback_r{1,2,3}_out.md`.

## What the commit claims to do
- New model option `loop_grad_passes` (constructor argument, config key recorded in args.json). Default 1 is the reviewed behaviour, claimed bit-identical in outputs and gradients. With an integer N >= 2, or the string `all`, the last N passes of a call ("carry" passes) run with gradient on undetached anchor, conditioning and DINOv2 tokens, and the state handed from one carry pass to the next is NOT detached: the hidden state, and in `hq`/`both` mode the head output of a carry pass and the clean-latent estimate z_t - t*u built from it. Earlier passes stay gradient-free with detached inputs. An enclosing no_grad is still respected. `return_passes` still returns detached tensors.
- The autocast-cache clear that used to sit before the final pass now sits before the FIRST carry pass (when that is not pass 0); the entry clear at the start of every gradient call is unchanged. Claim: every gradient call remains self-contained for any N.
- Config `A_loop_rms_bp2.yml` = `A_loop_rms.yml` with `loop_grad_passes: 2`, per-card micro-batch halved and accumulation doubled so the global batch stays 32.
- Tests: gradients for N = 2 and `all` equal a hand-written unrolled reference in fp32 for every parameter (hidden with and without RMS, hq, both; depths 2-4); N = 1 bit-identical to the default; under bf16 autocast the output equals a cache-disabled run and gradients are close to it; the extra gradient contributed by the second carry pass is preserved under bf16; zero-init equivalence; per-pass grad modes; the isolated-term and self-contained-call tests at N = 2; a compiled CPU probe.

## What to hunt for
- Correctness of the gradient for N >= 2: is the dependence of pass k+1 on pass k differentiated through every path that exists in the forward computation (hidden state through `loop_fuse` and through RMS normalisation; in hq/both the head output, the estimate, and `loop_embed`; the shared anchor and conditioning) and through nothing that should be cut? Does the hand-written reference in the tests really implement the intended unroll independently of the code under test, or does it share the code path so that both could be wrong together?
- The default: any change at N = 1 in values, gradients, number of head evaluations, RNG, or the autocast behaviour you passed in the previous review (re-check the "self-contained gradient call" property at N = 1 against the previous implementation).
- The moved clear: for N >= 2 can any carry pass use a cast cached under no_grad, in any feedback mode, at any depth, in sets A, B and C with their real call order, with gradient accumulation and DDP, and when combined with feedback-only training (frozen backbone) where some passes have gradient enabled but no requires-grad inputs? Is a clear needed in any case where the condition is false?
- The head on carry passes in hq/both: gradient flows through the head parameters via the fed-back estimate; is that intended and tested, and does it interact with `@torch.compile` (grad-mode variants, recompile limit of 8) in a way that could fail or silently fall back to eager in a real run?
- Memory and the config: does `A_loop_rms_bp2.yml` differ from `A_loop_rms.yml` only in the intended keys, and is its global batch really 32 under the 4-GPU layout?
- Interaction with `train_feedback_only`, `loop_min_depth`, `loop_fuse_lr_mult`, `strict_init`, checkpoint loading (a checkpoint trained with N = 2 is an ordinary looped state dict), and the evaluation loader, which rejects unknown args.json keys containing "loop" (the key is training-only; the loader change is in a separate commit and is not under review here, but say if evaluation of such a run would be wrong rather than merely refused).
- Tests that pass vacuously, including whether the bf16 comparisons would detect a misplaced clear in every mode (the author says the hq mode needs the "extra contribution" test for that).

## How to report
Quote file:line at the commit. No style or naming remarks. For each finding: id (BP-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2B-R1-VERDICT-V5H9:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll anchor the review to the target commit, read the specification and prior feedback reports, then inspect the commit snapshots—not the working tree. I’ll also run focused tests where the environment permits, with special attention to the autocast cache boundary and the independence of the reference unroll.
exec
/bin/bash -lc "git log --oneline -6 && git status --short --branch && git rev-parse --show-toplevel && rg -n \"11\\.13|11\\.16\" project/plan.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 4ms:
1f8aea1 Add gradient through the last N passes (loop_grad_passes)
430994f Add per-pass correction diagnostics, measured feedback magnitude and paired-gain analysis
423bdd1 Add feedback-only training on a frozen backbone; harden gradient tests
7b07779 plan: integrate external design review (paired gains, diagnostics, frozen-control and two-pass experiments)
415c6ed plan: record repository setup and conventions
bf17245 Add project plan, code review log and server scripts
## looped...origin/main [ahead 3]
 M eval_looped.py
 A looped_eval/ocr_analyze.py
 A looped_eval/ocr_common.py
 A looped_eval/ocr_regions.py
 A looped_eval/ocr_tair.py
 M looped_eval/pipeline.py
 A looped_eval/tair/launch.py
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827563_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827622_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_828073_crop_1.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827563_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827622_crop_0.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_828073_crop_1.json
 A tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv
 A tests/fixtures/tair/abcnet_samtext_lv1/run.log
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_827563_crop_0.json
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_827622_crop_0.json
 A tests/fixtures/tair/testr_samtext_lv1/details/sa_828073_crop_1.json
 A tests/fixtures/tair/testr_samtext_lv1/details/summary.csv
 A tests/fixtures/tair/testr_samtext_lv1/run.log
 M tests/test_eval_mech.py
 A tests/test_eval_ocr.py
?? project/reviews/gate2_bptt_r1_out.md
?? project/reviews/gate2_bptt_r1_prompt.md
?? project/reviews/gate2_diag_r1_out.md
?? project/reviews/gate2_diag_r1_prompt.md
?? project/reviews/gate2_frozen_r1_out.md
?? project/reviews/gate2_frozen_r1_prompt.md
/mnt/sde/hyunbin/LoopedVOSR/VOSR
334:> **Superseded for the two loop rows (see 11.13).** A gradient bug meant the feedback layer was trained only on 2-pass steps in both looped runs. The control and released-student rows stand. The loop rows and the three loop bullets below are kept as a record of what was measured, not as evidence about looping.
365:> **Partly superseded (see 11.13).** The layer sizes below were measured on runs where the feedback layer was updated on about a quarter of the steps only. The scale mismatch (state RMS 13 against 0.33) stands. The reading of the growth as optimizer noise and the 'neutral' label do not.
386:### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)
427:### 11.16 External design review (Astra) and what it changes (2026-12-12)

exec
/bin/bash -lc "sed -n '386,490p' project/plan.md && for f in project/reviews/gate2_feedback_r1_out.md project/reviews/gate2_feedback_r2_out.md project/reviews/gate2_feedback_r3_out.md; do echo \"FILE "'$f"; sed -n '"'1,260p' \""'$f"; done' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
### 11.13 Gradient bug in the looped try-runs, and its fix (found 2026-12-11 22:37 KST)

- **Bug (Codex finding FB-01, reproduced independently on CPU):** training runs under bf16 autocast, which caches the cast of each weight on first use. In a 3- or 4-pass step the feedback layer is first used in a no-gradient pass, so its cached cast carries no graph and the final pass reuses it. The feedback layer received a gradient only on 2-pass steps, about a quarter of all steps. With the compile decorators on, as in the real runs, blocks, head and embedders kept their gradients (checked on CPU with the inductor backend; CUDA check pending).
- **Why the earlier reviews and tests missed it:** none ran under autocast.
- **Effect:** both looped try-runs (`A_loop`, `A_loop_rms`) are invalid as evidence about looping. Unaffected: the control `A_c1`, the released-student baselines, all of stage 0, and the scale-mismatch measurement.
- **Fix:** a looped model clears the autocast cache at the start of every gradient call and again before the final pass, making each gradient call self-contained. The un-looped control never clears and stays bit-identical to upstream. The second clear alone was not enough: in set C the reconstruction call after set B's no-gradient rollouts lost its gradient to the embedders and the DINOv2 projection (Codex round 2).
- **Tests:** 134 in `tests/test_looped.py`, including per-term isolation for set C, bit-identical gradients after a prior no-gradient call, and negative controls. `tests/gpu_feedback_grad_check.py` runs the real loss sequences on GPU and must pass before any looped run.
- **Housekeeping:** the two compromised runs are renamed `runs/A_loop_tryrun_gradbug` and `runs/A_loop_rms_tryrun_gradbug` (logs kept, checkpoints deleted with the user's approval), and their evaluations moved to `eval/tryrun_20261211_gradbug/`.
- **Consequence for the pilot:** every looped arm starts from scratch. Rerun both the plain and the normalised loop on set A: their comparison was the main thing the try-runs seemed to show and it is no longer supported.

### 11.14 Feedback-variant review and the Sunday runbook (written 2026-12-11 23:25 KST)

**Review:** the `loop_feedback` feature (modes `hidden`, `hq`, `both`) and the gradient fix **passed Codex at round 3**, 23:21 KST. Outputs in `reviews/gate2_feedback_r{1,2,3}_out.md`. A diff of the reviewed tree is saved as `reviews/snapshot_tree_reviewed_*.diff`. Not yet run on a GPU: the `hq` and `both` modes, the gradient fix on CUDA, the rewritten `tests/gpu_feedback_grad_check.py`, the edited `stage0/teacher_gap.py`.

**State when the GPUs went to lipforcing (21:10 KST):** nothing of ours on any GPU. Control `A_c1` stopped at step 1936 with checkpoints 1000 and 1500 (2-GPU layout, resumed twice). `prune_ckpts.sh watch` may still be running (CPU only, harmless).

**When lipforcing sends the all-clear (expected Sun 2026-12-13, 10:00–12:00 KST):**

1. Confirm all eight cards are empty (`nvidia-smi`), then tell the `lipforcing` session which cards we take and for how long. It keeps full priority: on any release request run `release_gpus.sh <indices|all>` and confirm.
2. GPU checks, one card, from `VOSR/` with `PYTHONPATH=. TORCH_HOME=$PWD/preset/ckpts/torch_cache` (about 10 minutes). All must pass before any looped run:
   - `python tests/gpu_feedback_grad_check.py`
   - `python tests/gpu_zero_fuse_equiv.py`
   - `python stage0/assert_equivalence.py --loop_feedback hq` and `--loop_feedback both`
   - first `A_loop_hq` steps with `TORCH_LOGS=recompiles`, to confirm no recompile-limit hit, plus step time and peak memory.
3. Set A stage, four cards per run, same seed, uninterrupted, so every looped arm is paired with the control. Launch as in 11.8/T's report: `torchrun --nproc_per_node=4 --master_port <unique> train_vosr_distill.py --config configs/looped/<name>.yml --set checkpointing_steps=500`. About 3.5 hours per pair of runs.
   - Wave 1: `A_c1` (fresh, into a new output folder; keep tonight's unpaired run as is) and `A_loop_rms`.
   - Wave 2: `A_loop_hq` and `A_loop_rms_lr3`.
   - Wave 3: `A_loop` (plain) alongside `B_c1`.
4. At every 1000-step checkpoint: `eval_looped.py` on raw and EMA weights with `--diagnostics`, plus the feedback layer's norm. Use the first 300 SA-Text lv2 images for tracking; the locked full protocol (four deciding sets, seeds 0 1 2) only at step 5000.
5. Pick the feedback variant for sets B and C from the set A stage. Then `B_loop`, `C_c1`, `C_loop`. Rough total for everything: 130 GPU-hours of training, about 17 hours on eight cards, plus about 4 hours of full evaluation.
6. Rerun with reviewed code before quoting: `stage0/teacher_gap.py` (new default weak strength 0.1), `stage0/block_probe.py` (adain), the released student on Real-Text.
7. Report to the user after the pilot, or earlier if a stop rule fires (section 8, as amended in 11.4).

### 11.15 Repository (2026-12-12)

- **Remote:** `git@github.com-paulcho:paulcho98/LoopedVOSR.git` (private), default branch `main`. Local branch `looped` tracks it. Tag `upstream-base` marks VOSR commit `516f292`; `git diff upstream-base` is the whole project diff. Remote `upstream` is `cswry/VOSR`.
- **Layout:** the repository root is the VOSR code tree. The plan, the review log and the server scripts live under `project/`; the old paths `/mnt/sde/hyunbin/LoopedVOSR/{plan.md,reviews,release_gpus.sh,prune_ckpts.sh}` are symlinks into it.
- **Identity:** repo-local `user.name paulcho98`. The machine's global git identity and `gh` logins belong to other people and must not be used. No attribution trailers in commits.
- **Convention:** commit after each reviewed change and after each stage's results are written into this file, and push. Reviews from now on diff against the last reviewed commit, not against `upstream-base`.
- **Not tracked:** weights, datasets, the environment, run and evaluation outputs. Before making the repository public: add change notices to the three modified upstream files (Apache-2.0), and remove server paths and scheduling notes from this file and the review transcripts.

### 11.16 External design review (Astra) and what it changes (2026-12-12)

Accepted after discussion with the user. Nothing here changes the decision rule in 11.4.

**Framing.** The objective lets the model ignore the loop (feedback at zero is a valid solution) while the backbone improves by ordinary fine-tuning. The primary quantity is therefore the same-checkpoint gain between pass counts, measured per image with the same noise.

**Analysis**
- Report three gains separately: fine-tuning (control minus released), recurrent (K passes minus 1 pass, same weights), total (looped at K minus control).
- Report the recurrent gain per interval: 1→2, 2→4, 4→8, 8→16, and 1→4. Gains confined to 1→2 mean two-pass self-conditioning, not iterative refinement; falling numbers at 8 and 16 mean instability.
- Statistics: average over the three noise seeds within an image, then bootstrap over source images (several crops share one source image; SA-Text lv1–3 are the same crops at three levels). This does not cover training-run variance.
- Diagnostics per pass transition, in latent space and on a small decoded subset, split into text and non-text regions: update size `r = |Δ|/|e|`, alignment `a = cos(e, Δ)`, and the exact relative error reduction `G = 2ra − r²`. Also the measured feedback magnitude relative to the anchor, with its spatial distribution.
- OCR as a secondary analysis: recognition inside ground-truth text regions; character error rate, word accuracy, and wrong/right transitions between pass counts; stratified by text height in the LQ image, length, and degradation level. Recogniser to be chosen.

**Experiments added**
- **Frozen control plus feedback** (central): freeze the 5,000-step control and train only the feedback modules, depths 2–4. Pass 1 is then exactly the control, so the recurrent gain is the total gain with no run-to-run noise. Freezing the released student would be confounded: under set A the feedback path would absorb the 1.8 dB fine-tuning gain. A null here is a lower bound, since the backbone cannot adapt. If positive, add a parameter-matched single-pass adapter as a control for "extra trainable capacity".
- **Gradient through the last two passes** on the normalised hidden-state loop, global batch unchanged. LoopMap reports last-pass-only within one point of full unrolling; for output feedback the stop-gradient is the natural design.

**Deferred**
- HQ − LQ residual feedback. It is not a reparametrisation of output feedback (my first claim was wrong: absorbing the LQ term into the shared input embedding would also change pass 1), but it is close, and it is only worth an arm if frozen output feedback shows gains.
- Feedback shuffling (correct, zero, shuffled, magnitude-matched random): run once any loop's output measurably depends on the pass count, including harmfully.
- Observation-consistency error across passes: only on a diagnostic set built with a replayable, seeded degradation. The existing lv1–3 inputs cannot be used; their degradation parameters are unknown.
- The 3× learning-rate arm drops below the two experiments above.

**GPU order:** checks; fresh control with normalised loop; output feedback with plain loop; frozen control plus feedback (hidden and output variants); two-pass gradient; then sets B and C as the results direct.
FILE project/reviews/gate2_feedback_r1_out.md
OpenAI Codex v0.175.0
--------
workdir: /mnt/sde/hyunbin/LoopedVOSR
model: gpt-5.6-sol
provider: openai
approval: on-request
sandbox: read-only
reasoning effort: xhigh
reasoning summaries: none
session id: 01a26544-63c4-7d71-b908-b7965a43c2ef
--------
user
You are the independent, adversarial code reviewer for the "Looped VOSR" experiment. You reviewed and passed the training side (round 2) and the evaluation side (round 4) earlier today. Since then the author (a different model family) added one feature across both sides: selectable loop feedback. Review that feature and check it did not break what you passed. Be skeptical and concrete; verify everything against the code on disk.

Repository: /mnt/sde/hyunbin/LoopedVOSR/VOSR (upstream = HEAD 516f292; nothing is committed, so `git diff HEAD` plus the new files is the whole project diff). Files touched by this feature: `models/lightningdit.py`, `train_vosr_distill.py`, `configs/looped/*.yml` (new: `A_loop_hq.yml`, `A_loop_rms_lr3.yml`), `tests/test_looped.py`, `looped_eval/pipeline.py`, `eval_looped.py`, `stage0/assert_equivalence.py`, `tests/test_eval_core.py`. Your earlier reports are in /mnt/sde/hyunbin/LoopedVOSR/reviews/ (`gate2_train_r{1,2}_out.md`, `gate2_eval_r{1,2,3,4}_out.md`). Specification: /mnt/sde/hyunbin/LoopedVOSR/plan.md sections 5.1, 5.2 and 11 (11.12 describes this feature and why it exists).

## The feature
`LightningDiT(..., loop_fuse=True, loop_feedback='hidden'|'hq'|'both')`; `loop_fuse=True` still means "looping enabled".
- `hidden` (default): unchanged behaviour. Pass k > 1 input = x0 + loop_fuse(state(h_{k-1})), where `state` is identity or per-token RMS normalisation (`loop_state_norm`).
- `hq`: no `loop_fuse` module. After each non-final pass the head is run (no grad, detached inputs) to get u_{k-1}; the clean-latent estimate z_hat = z_t - t * u_{k-1} is formed per sample (z_t = the noisy-latent half of the model input, i.e. the last `out_channels` channels of `cat([lq, z_t], dim=1)`), and pass k input = x0 + loop_embed(z_hat). `loop_embed` is a zero-initialised patch embedding (latent channels -> hidden size, same patch size as `x_embedder`). The use of t rather than (t - r) is deliberate: the fed-back tensor is always a clean-latent estimate; for the one-step case (t=1, r=0) it equals the plan's formula.
- `both`: the two terms added.
- Only the last pass carries gradient; an enclosing no_grad is respected; `n_loops > 1` raises unless a feedback module exists; with zero-initialised feedback every mode equals the un-looped model for any `n_loops`; the default path computes no extra head.
- Training script: `loop_feedback` config key (default `hidden`, recorded in args.json); `strict_init` expects exactly the mode's feedback keys as missing; `loop_fuse_lr_mult` now applies to all `loop_fuse.*` and `loop_embed.*` parameters; DDP `find_unused_parameters=True` for every looped run.
- Evaluation loader: the mode is inferred from which of `loop_fuse.*` / `loop_embed.*` are in the weights, cross-checked against args.json (`loop`, `loop_feedback`), loading stays strict, `model.is_looped` replaces the old has-loop_fuse guards, and `stage0/assert_equivalence.py` takes `--loop_feedback`.

## What to hunt for
1. Correctness of `hq`/`both`: is z_t the right slice of the input for every caller (training losses in vosr.py for sets A, B, C; `sample_onestep` with n_steps > 1; the evaluation pipeline; `forward` and `forward_flexible`)? Is t broadcast per sample correctly, with the right dtype under bf16 autocast? Is the head for non-final passes really gradient-free, and can gradient leak into earlier passes through z_hat, x0, c or the detached inputs? Does the last pass keep every gradient path it should have (x_embedder, time embedders, DINOv2 projection, loop_embed, loop_fuse)? Any shape, channel-count or patch-size assumption that breaks for `forward_flexible` at non-default resolution?
2. Zero-init equivalence in every mode; anything that makes the default `hidden` path differ from what you passed (state-dict keys and order, outputs, gradients, RNG consumption, number of head evaluations).
3. Interaction with the `@torch.compile` decorators: the head is now called on non-final passes. Reason about recompilation and say what you expect; it could not be run on a GPU.
4. Training script: `strict_init` per mode, the optimizer parameter groups (default multiplier 1.0 must still build the same single group so earlier checkpoints resume), EMA and checkpoint contents, DDP unused parameters on n_loops == 1 steps for the new module, args.json contents.
5. Evaluation loader: any way a checkpoint of one mode is built as another mode or as an un-looped model, any way feedback weights are silently dropped or left at zero, any disagreement between args.json and weights that is not caught, strictness, `n_loops > 1` guards, diagnostics, and whether the manifest/resume logic you passed is affected.
6. Configs: do `A_loop_hq.yml` and `A_loop_rms_lr3.yml` implement exactly their arm and differ from `A_loop.yml` / `A_loop_rms.yml` only in the intended keys and output directory?
7. Tests that pass vacuously, in particular the claims "the fed-back tensor equals z_t - t*u_prev" and "gradient reaches loop_embed only through the last pass".

## How to report
Quote file:line. No style, naming or refactoring remarks. For each finding: id (FB-01, ...), severity (BLOCKER = wrong numbers or a broken arm; MAJOR = likely to mislead or fail in a real run; MINOR = worth fixing, does not change conclusions), evidence, a concrete failure scenario, and the smallest fix. Most severe first. Under "Verified correct", one line each for the important things you checked and found right. Under "Regressions against previously passed behaviour" say "none" or list them.

Finish with a final line that begins with the token `G2F-R1-VERDICT-Z5C8:` followed by a space and exactly one word, PASS or FINDINGS.

warning: Codex could not find bubblewrap on PATH. Install bubblewrap with your OS package manager. See the sandbox prerequisites: https://developers.openai.com/codex/concepts/sandboxing#prerequisites. Codex will use the bundled bubblewrap in the meantime.
codex
I’ll audit the feature against the cited specification and earlier gate reports, then run focused tests and inspect the surrounding training/evaluation call paths. I’ll keep the review read-only and report only concrete behavioral findings with file:line evidence.
exec
/bin/bash -lc "pwd && git status --short && git rev-parse HEAD && git diff --stat HEAD && git diff --name-status HEAD && rg --files . | sed -n '1,240p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
/mnt/sde/hyunbin/LoopedVOSR/VOSR
 A configs/looped/A_c1.yml
 A configs/looped/A_loop.yml
 A configs/looped/A_loop_hq.yml
 A configs/looped/A_loop_rms.yml
 A configs/looped/A_loop_rms_lr3.yml
 A configs/looped/B_c1.yml
 A configs/looped/B_loop.yml
 A configs/looped/C_c1.yml
 A configs/looped/C_loop.yml
 A configs/looped/satext_train_dataset.txt
 A eval_looped.py
 A looped_eval/__init__.py
 A looped_eval/data.py
 A looped_eval/metrics.py
 A looped_eval/noise.py
 A looped_eval/pipeline.py
 A looped_eval/summarize.py
 M models/lightningdit.py
 A stage0/assert_equivalence.py
 A stage0/block_probe.py
 A stage0/common.py
 A stage0/crosscheck_upstream.py
 A stage0/repeat_skip.py
 A stage0/repro_variants.py
 A stage0/teacher_gap.py
 A tests/gpu_zero_fuse_equiv.py
 A tests/test_eval_core.py
 A tests/test_looped.py
 A tools/make_satext_list.py
 M train_vosr_distill.py
 M vosr.py
516f292b99cf23c76fdc33351e86dc4f97711fe8
 configs/looped/A_c1.yml                 | 117 +++++
 configs/looped/A_loop.yml               | 117 +++++
 configs/looped/A_loop_hq.yml            | 118 +++++
 configs/looped/A_loop_rms.yml           | 118 +++++
 configs/looped/A_loop_rms_lr3.yml       | 119 +++++
 configs/looped/B_c1.yml                 | 117 +++++
 configs/looped/B_loop.yml               | 117 +++++
 configs/looped/C_c1.yml                 | 117 +++++
 configs/looped/C_loop.yml               | 117 +++++
 configs/looped/satext_train_dataset.txt |   1 +
 eval_looped.py                          | 271 +++++++++++
 looped_eval/__init__.py                 |   1 +
 looped_eval/data.py                     |  49 ++
 looped_eval/metrics.py                  |  69 +++
 looped_eval/noise.py                    |  21 +
 looped_eval/pipeline.py                 | 276 ++++++++++++
 looped_eval/summarize.py                |  26 ++
 models/lightningdit.py                  | 120 +++--
 stage0/assert_equivalence.py            |  90 ++++
 stage0/block_probe.py                   |  75 ++++
 stage0/common.py                        |  99 ++++
 stage0/crosscheck_upstream.py           |  76 ++++
 stage0/repeat_skip.py                   |  74 +++
 stage0/repro_variants.py                |  65 +++
 stage0/teacher_gap.py                   | 103 +++++
 tests/gpu_zero_fuse_equiv.py            |  52 +++
 tests/test_eval_core.py                 | 531 ++++++++++++++++++++++
 tests/test_looped.py                    | 769 ++++++++++++++++++++++++++++++++
 tools/make_satext_list.py               |  22 +
 train_vosr_distill.py                   | 178 +++++++-
 vosr.py                                 |  59 ++-
 31 files changed, 4031 insertions(+), 53 deletions(-)
A	configs/looped/A_c1.yml
A	configs/looped/A_loop.yml
A	configs/looped/A_loop_hq.yml
A	configs/looped/A_loop_rms.yml
A	configs/looped/A_loop_rms_lr3.yml
A	configs/looped/B_c1.yml
A	configs/looped/B_loop.yml
A	configs/looped/C_c1.yml
A	configs/looped/C_loop.yml
A	configs/looped/satext_train_dataset.txt
A	eval_looped.py
A	looped_eval/__init__.py
A	looped_eval/data.py
A	looped_eval/metrics.py
A	looped_eval/noise.py
A	looped_eval/pipeline.py
A	looped_eval/summarize.py

exec
/bin/bash -lc "git show 423bdd1:models/lightningdit.py | nl -ba | sed -n '570,630p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '1298,1468p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
  1298	# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
  1299	
  1300	FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
  1301	
  1302	
  1303	def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
  1304	    m0, _ = _models()
  1305	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
  1306	    m.load_state_dict(m0.state_dict(), strict=False)
  1307	    if seed_fb is not None:
  1308	        torch.manual_seed(seed_fb)
  1309	        for k, p in m.named_parameters():
  1310	            if k.startswith(("loop_fuse.", "loop_embed.")):
  1311	                nn.init.normal_(p, std=0.05)
  1312	    return m
  1313	
  1314	
  1315	def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):
  1316	    """Hand-written unrolled loop: passes before the last n_grad run without gradient on detached inputs;
  1317	    the last n_grad passes run with gradient and pass hidden state / head output on undetached."""
  1318	    x0 = m.x_embedder(x)
  1319	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
  1320	    c0 = m.t_block(c)
  1321	    zz = m.mlp_ca(m.layer_norm(z[0]))
  1322	    first = n_loops - (n_loops if n_grad == "all" else min(n_grad, n_loops))
  1323	    z_t = x[:, -4:]
  1324	    h = u = None
  1325	    for k in range(n_loops):
  1326	        g = k >= first
  1327	        with torch.set_grad_enabled(g):
  1328	            xa, ca, za = (x0, c0, zz) if g else (x0.detach(), c0.detach(), zz.detach())
  1329	            a = xa
  1330	            if h is not None:
  1331	                if m.loop_fuse is not None:
  1332	                    a = a + m.loop_fuse(m._loop_state(h))
  1333	                if m.loop_embed is not None:
  1334	                    a = a + m.loop_embed(z_t - t.view(-1, 1, 1, 1) * u)
  1335	            for blk in m.blocks:
  1336	                a = blk(a, ca, za, m.feat_rope)
  1337	            h = a
  1338	            if k < n_loops - 1 and m.loop_embed is not None:
  1339	                u = m.unpatchify(m.final_layer(h, c if g else c.detach()))
  1340	                if not g:
  1341	                    u = u.detach()
  1342	    return m.unpatchify(m.final_layer(h, c))
  1343	
  1344	
  1345	def _all_grads(m, out):
  1346	    names = [n for n, _ in m.named_parameters()]
  1347	    return dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1348	                                               allow_unused=True)))
  1349	
  1350	
  1351	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1352	@pytest.mark.parametrize("n_grad", [2, "all"])
  1353	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1354	def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
  1355	    m = _looped_n(mode, norm, n_grad)
  1356	    x, t, r, z = _inputs_t()
  1357	    out = m(x, t, r, z, n_loops=n_loops)
  1358	    ref = _unrolled_reference(m, x, t, r, z, n_loops, n_grad)
  1359	    torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)
  1360	    g, gr = _all_grads(m, out), _all_grads(m, ref)
  1361	    for n in g:
  1362	        assert (g[n] is None) == (gr[n] is None), n
  1363	        if g[n] is not None:
  1364	            torch.testing.assert_close(g[n], gr[n], rtol=1e-5, atol=1e-7, msg=n)
  1365	    # more than one pass really carries gradient: differs from the last-pass-only gradient
  1366	    if n_loops >= 2:
  1367	        g1 = _all_grads(m, _unrolled_reference(m, x, t, r, z, n_loops, 1))
  1368	        fb = [n for n in g if n.startswith(("loop_fuse.", "loop_embed.")) and n.endswith("weight")]
  1369	        assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
  1370	
  1371	
  1372	LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
  1373	
  1374	
  1375	@pytest.fixture(scope="module")
  1376	def legacy_lightningdit(tmp_path_factory):
  1377	    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
  1378	    import importlib
  1379	    import shutil
  1380	    import subprocess
  1381	    import sys
  1382	    try:
  1383	        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
  1384	                             text=True, check=True).stdout
  1385	    except Exception:
  1386	        pytest.skip(f"git revision {LEGACY_REV} not available")
  1387	    root = tmp_path_factory.mktemp("legacy")
  1388	    shutil.copytree("models", root / "legacy_models")
  1389	    (root / "legacy_models" / "lightningdit.py").write_text(src)
  1390	    sys.path.insert(0, str(root))
  1391	    try:
  1392	        mod = importlib.import_module("legacy_models.lightningdit")
  1393	    finally:
  1394	        sys.path.pop(0)
  1395	    assert "loop_grad_passes" not in src
  1396	    return mod
  1397	
  1398	
  1399	def _count_heads(m):
  1400	    calls = []
  1401	    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
  1402	    return calls
  1403	
  1404	
  1405	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1406	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1407	@pytest.mark.parametrize("explicit", [False, True])
  1408	def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
  1409	    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
  1410	    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
  1411	    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
  1412	    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
  1413	    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
  1414	    old.load_state_dict(new.state_dict(), strict=True)
  1415	    heads = {"new": _count_heads(new), "old": _count_heads(old)}
  1416	    x, t, r, z = _inputs_t()
  1417	    x2, t2, r2, z2 = _inputs_t(seed=9)
  1418	    names = [n for n, _ in new.named_parameters()]
  1419	
  1420	    def run(m, amp, rp, pre):
  1421	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1422	        rng0 = torch.get_rng_state()
  1423	        with ctx:
  1424	            if pre:
  1425	                with torch.no_grad():
  1426	                    m(x2, t2, r2, z2, n_loops=3)
  1427	            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
  1428	        out = res[0] if rp else res
  1429	        assert torch.equal(torch.get_rng_state(), rng0)
  1430	        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1431	                                                allow_unused=True)))
  1432	        return out, (res[1] if rp else None), g
  1433	
  1434	    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
  1435	                         (True, False, True)]:
  1436	        for k in heads:
  1437	            heads[k].clear()
  1438	        o_new, p_new, g_new = run(new, amp, rp, pre)
  1439	        o_old, p_old, g_old = run(old, amp, rp, pre)
  1440	        assert torch.equal(o_new, o_old), (amp, rp, pre)
  1441	        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
  1442	        if rp:
  1443	            for key in ("hidden", "outputs"):
  1444	                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
  1445	        for n in names:
  1446	            a, b = g_new[n], g_old[n]
  1447	            assert (a is None) == (b is None), (amp, rp, pre, n)
  1448	            if a is not None:
  1449	                assert torch.equal(a, b), (amp, rp, pre, n)
  1450	
  1451	
  1452	def test_loop_grad_passes_rejects_bool():
  1453	    T = _train_mod()
  1454	    for b in (True, False):
  1455	        with pytest.raises(AssertionError):
  1456	            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
  1457	        with pytest.raises(ValueError, match="loop_grad_passes"):
  1458	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
  1459	    for bad in (0, -2, 2.0, "some", None):
  1460	        with pytest.raises(ValueError):
  1461	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
  1462	    with pytest.raises(ValueError):
  1463	        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
  1464	    for ok in (1, 2, 7, "all"):
  1465	        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
  1466	    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
  1467	
  1468	

 succeeded in 0ms:
   570	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   571	            z_t = x_in[:, -self.out_channels:]
   572	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   573	            e = self.loop_embed(z_hat)
   574	            f = e if f is None else f + e
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   617	                    outputs.append(out.detach() if last else u_prev)
   618	        if return_passes:
   619	            return out, {"hidden": hidden, "outputs": outputs}
   620	        return out
   621	    
   622	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   623	        """
   624	        Dynamically generate RoPE for variable-size inputs.
   625	
   626	        Args:
   627	            hw_seq_len: patch grid side length (H // patch_size)
   628	            device: target device
   629	            dtype: target dtype
   630	        Returns:

exec
/bin/bash -lc "git show 1f8aea1:models/lightningdit.py | nl -ba | sed -n '583,638p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 234ad87:models/lightningdit.py | nl -ba | sed -n '583,638p;677,750p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git diff 1f8aea1 234ad87 --check && git diff --numstat 1f8aea1 234ad87 -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and self.loop_embed is not None:
   624	                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
   625	                elif self.loop_embed is not None or return_passes:
   626	                    with torch.no_grad():
   627	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   628	                if return_passes:
   629	                    hidden.append(h.detach())
   630	                    outputs.append(out.detach() if last else u_prev.detach())
   631	        if return_passes:
   632	            return out, {"hidden": hidden, "outputs": outputs}
   633	        return out
   634	    
   635	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   636	        """
   637	        Dynamically generate RoPE for variable-size inputs.
   638	

 succeeded in 0ms:
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
   624	                    # graph kept into the next gradient pass (hq/both). When only return_passes needs it
   625	                    # (hidden mode) the head still runs with grad: a no-grad head here, after the first-carry
   626	                    # clear, would cache graph-less head casts that the final head then reuses. Its output
   627	                    # only goes to the detached outputs list, so it adds no gradient.
   628	                    u_prev = self.unpatchify(self.final_layer(h, c))
   629	                elif self.loop_embed is not None or return_passes:
   630	                    with torch.no_grad():
   631	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   632	                if return_passes:
   633	                    hidden.append(h.detach())
   634	                    outputs.append(out.detach() if last else u_prev.detach())
   635	        if return_passes:
   636	            return out, {"hidden": hidden, "outputs": outputs}
   637	        return out
   638	    
   677	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   678	        """
   679	        Forward pass that supports variable input sizes.
   680	        Unlike the standard forward, this dynamically generates RoPE
   681	        to accommodate the current input resolution.
   682	        """
   683	        N, C, H, W = x.shape
   684	        assert H == W, "forward_flexible currently only supports square inputs"
   685	
   686	        current_hw_seq_len = H // self.patch_size
   687	
   688	        self._fresh_autocast_casts()
   689	        x_in = x
   690	        x = self.x_embedder(x)   # (N, T, D)
   691	        t_raw = t   
   692	        t = self.t_embedder(t)                                          # (N, D)
   693	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   694	        c = t + r                                                        # (N, D)
   695	
   696	        c0 = self.t_block(c)
   697	
   698	        if self.z_dims is not None and z is not None:
   699	            z = z[0]
   700	            z = self.layer_norm(z)  
   701	            z = self.mlp_ca(z)
   702	
   703	        if self.use_rope:
   704	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   705	            if current_hw_seq_len != train_hw_seq_len:
   706	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   707	            else:
   708	                feat_rope = self.feat_rope
   709	        else:
   710	            feat_rope = None
   711	
   712	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   713	
   714	  
   715	
   716	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   717	    """
   718	    Interpolate 2D positional embeddings via bicubic resize.
   719	    pos_embed: [1, old_H*old_W, D]
   720	    new_size: (new_H, new_W)
   721	    old_size: (old_H, old_W)
   722	    """
   723	    if new_size == old_size:
   724	        return pos_embed
   725	
   726	    old_H, old_W = old_size
   727	    new_H, new_W = new_size
   728	    D = pos_embed.shape[-1]
   729	
   730	    pos_embed_2d = pos_embed.reshape(1, old_H, old_W, D).permute(0, 3, 1, 2)
   731	
   732	    pos_embed_new = F.interpolate(
   733	        pos_embed_2d,
   734	        size=(new_H, new_W),
   735	        mode='bicubic',
   736	        align_corners=False
   737	    )
   738	
   739	    pos_embed_new = pos_embed_new.permute(0, 2, 3, 1).reshape(1, new_H * new_W, D)
   740	
   741	    return pos_embed_new
   742	
   743	def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
   744	    """
   745	    grid_size: int of the grid height and width
   746	    return:
   747	    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
   748	    """
   749	    grid_h = np.arange(grid_size, dtype=np.float32)
   750	    grid_w = np.arange(grid_size, dtype=np.float32)

 exited 2 in 0ms:
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv:1: trailing whitespace.
+sample,precision,recall,hmean,det_only_precision,det_only_recall,det_only_hmean,avg_ned,num_gt_care,num_det_care,detCorrect,detOnlyCorrect
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv:2: trailing whitespace.
+sa_827563_crop_0,0.0,0.0,0,0.0,0.0,0,0.0,2,2,0,0
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv:3: trailing whitespace.
+sa_827622_crop_0,0.0,0.0,0,0.0,0.0,0,0.0,1,1,0,0
tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv:4: trailing whitespace.
+sa_828073_crop_1,0.0,0.0,0,1.0,1.0,1.0,0.16666666666666663,1,1,0,1
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv:1: trailing whitespace.
+sample,precision,recall,hmean,det_only_precision,det_only_recall,det_only_hmean,avg_ned,num_gt_care,num_det_care,detCorrect,detOnlyCorrect
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv:2: trailing whitespace.
+sa_827563_crop_0,0.0,0.0,0,0.0,0.0,0,0.0,2,2,0,0
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv:3: trailing whitespace.
+sa_827622_crop_0,0.0,0.0,0,0.0,0.0,0,0.0,1,1,0,0
tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv:4: trailing whitespace.
+sa_828073_crop_1,0.0,0.0,0,1.0,1.0,1.0,0.33333333333333337,1,1,0,1
tests/fixtures/tair/testr_samtext_lv1/details/summary.csv:1: trailing whitespace.
+sample,precision,recall,hmean,det_only_precision,det_only_recall,det_only_hmean,avg_ned,num_gt_care,num_det_care,detCorrect,detOnlyCorrect
tests/fixtures/tair/testr_samtext_lv1/details/summary.csv:2: trailing whitespace.
+sa_827563_crop_0,0.0,0.0,0,0.0,0.0,0,0.0,2,1,0,0
tests/fixtures/tair/testr_samtext_lv1/details/summary.csv:3: trailing whitespace.
+sa_827622_crop_0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1,1,1,1
tests/fixtures/tair/testr_samtext_lv1/details/summary.csv:4: trailing whitespace.
+sa_828073_crop_1,0.0,0.0,0,1.0,1.0,1.0,0.6666666666666667,1,1,0,1

exec
/bin/bash -lc 'tail -n 180 project/reviews/gate2_bptt_r1_out.md' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	loop_state_norm: rms
   114	loop_grad_passes: 2
   115	lambda_recon: 0.5
   116	inloop_eval: false
   117	step_log: step_log.jsonl
   118	save_full_state: true
   119	strict_init: true

codex
## Findings

### BP-01 — MINOR — Eager bf16 diagnostics can remove final-head gradients

Evidence: the autocast cache is cleared only before the first carry pass at [models/lightningdit.py:607](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:607). In hidden-feedback mode, `return_passes=True` subsequently evaluates a non-final diagnostic head under `no_grad` at [models/lightningdit.py:625](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:625), repopulating the cache with graphless head casts. The final head at [models/lightningdit.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:620) reuses them.

A CPU eager-bf16 probe at depths three with `loop_grad_passes=2` and `all` gave:

```text
return_passes=False: final_layer gradients present
return_passes=True:  final_layer.linear and adaLN gradients None
```

The test at [tests/test_looped.py:1445](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1445) checks only that returned tensors are detached, without autocast or backward.

Concrete failure scenario: a hidden-feedback gradient call requests per-pass diagnostics under bf16 with compilation disabled or after a compile fallback. The output remains correct and backbone/feedback gradients survive, but every final-head parameter silently receives no gradient. Current training never requests `return_passes`, and a CPU-Inductor probe retained the gradients, so the bp2 arm itself is unaffected.

Smallest fix: before the final pass, clear again when a hidden-mode diagnostic head ran after the first-carry clear. Add an eager-bf16 backward test combining `loop_grad_passes >= 2` and `return_passes=True`.

### BP-02 — MINOR — YAML `true` is silently accepted as one gradient pass

Evidence: validation uses `isinstance(loop_grad_passes, int)` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). In Python, `bool` is an `int`, so YAML `loop_grad_passes: true` is accepted and behaves as `1`. The invalid-input test at [tests/test_looped.py:1449](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1449) omits booleans.

Concrete failure scenario: an operator treats the option as an enable/disable flag and writes `true`; training silently remains last-pass-only while `args.json` misleadingly records `true`.

Smallest fix: require `type(loop_grad_passes) is int`, or explicitly reject `bool`, and add `True`/`False` validation cases.

### BP-03 — MINOR — The claimed N=1 regression test compares the new implementation with itself

Evidence: [tests/test_looped.py:1375](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1375) constructs one model with the default and another with explicit `1`; both necessarily store the same value and execute the same new routine. Comparisons at [tests/test_looped.py:1382](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1382) cannot detect a regression against the parent commit.

Concrete failure scenario: removing or misplacing the N=1 cache clear would break the reviewed behavior but both sides would fail identically and the test would pass.

Smallest fix: compare against an independent legacy-N=1 reference or the parent implementation, covering outputs, all parameter gradients, head-call count, RNG, and bf16 self-contained-call behavior.

## Verified correct

- The N≥2 graph carries hidden state through `loop_fuse`, RMS normalization, and—in HQ/both—through the intermediate head, clean estimate, and `loop_embed`; earlier state is graphless and shared anchor/conditioning/DINO tensors remain live.
- The handwritten reference independently spells out the unroll, detachment boundary, HQ estimate, and intermediate head at [tests/test_looped.py:1315](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1315); it shares only the model’s leaf modules and RMS helper.
- Entry clearing remains before every parametrized prefix, and the first-carry clear is correct for ordinary A/B/C calls, accumulation, DDP, all feedback modes, and feedback-only training.
- N=1 source behavior is unchanged in values, gradients, head count, RNG, and cache-clear placement despite BP-03’s ineffective test.
- Enclosing `no_grad` is respected, and returned pass tensors are detached at [models/lightningdit.py:628](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:628).
- Intermediate HQ heads intentionally contribute parameter and input-path gradients; the compiled block/head variants remain below the recompile limit. A focused CPU-Inductor probe succeeded.
- `loop_grad_passes` adds no state-dict keys; strict initialization, LR groups, EMA, checkpoint resume, `loop_min_depth`, and frozen-backbone handling remain compatible.
- The bp2 config differs from `A_loop_rms.yml` only in its description, batch/accumulation, output directory, and new option. Four GPUs use `2/card × 4 accumulation × 4 cards = 32`.
- At commit `1f8aea1`, evaluation safely refuses the recorded key through `looped_eval/pipeline.py:132-135`; it does not evaluate with wrong numbers. Treating it as training-only is correct because inference runs under `no_grad`.
- Ten representative focused tests passed, including fp32 references, bf16 cached-versus-uncached gradients, HQ isolated contribution, self-contained calls, and config arithmetic.

## Regressions against previously passed behaviour

None in the previously reviewed N=1 path. BP-01 is confined to the new N≥2 gradient path.

G2B-R1-VERDICT-V5H9: FINDINGS
tokens used
133,742
## Findings

### BP-01 — MINOR — Eager bf16 diagnostics can remove final-head gradients

Evidence: the autocast cache is cleared only before the first carry pass at [models/lightningdit.py:607](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:607). In hidden-feedback mode, `return_passes=True` subsequently evaluates a non-final diagnostic head under `no_grad` at [models/lightningdit.py:625](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:625), repopulating the cache with graphless head casts. The final head at [models/lightningdit.py:620](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:620) reuses them.

A CPU eager-bf16 probe at depths three with `loop_grad_passes=2` and `all` gave:

```text
return_passes=False: final_layer gradients present
return_passes=True:  final_layer.linear and adaLN gradients None
```

The test at [tests/test_looped.py:1445](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1445) checks only that returned tensors are detached, without autocast or backward.

Concrete failure scenario: a hidden-feedback gradient call requests per-pass diagnostics under bf16 with compilation disabled or after a compile fallback. The output remains correct and backbone/feedback gradients survive, but every final-head parameter silently receives no gradient. Current training never requests `return_passes`, and a CPU-Inductor probe retained the gradients, so the bp2 arm itself is unaffected.

Smallest fix: before the final pass, clear again when a hidden-mode diagnostic head ran after the first-carry clear. Add an eager-bf16 backward test combining `loop_grad_passes >= 2` and `return_passes=True`.

### BP-02 — MINOR — YAML `true` is silently accepted as one gradient pass

Evidence: validation uses `isinstance(loop_grad_passes, int)` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). In Python, `bool` is an `int`, so YAML `loop_grad_passes: true` is accepted and behaves as `1`. The invalid-input test at [tests/test_looped.py:1449](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1449) omits booleans.

Concrete failure scenario: an operator treats the option as an enable/disable flag and writes `true`; training silently remains last-pass-only while `args.json` misleadingly records `true`.

Smallest fix: require `type(loop_grad_passes) is int`, or explicitly reject `bool`, and add `True`/`False` validation cases.

### BP-03 — MINOR — The claimed N=1 regression test compares the new implementation with itself

Evidence: [tests/test_looped.py:1375](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1375) constructs one model with the default and another with explicit `1`; both necessarily store the same value and execute the same new routine. Comparisons at [tests/test_looped.py:1382](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1382) cannot detect a regression against the parent commit.

Concrete failure scenario: removing or misplacing the N=1 cache clear would break the reviewed behavior but both sides would fail identically and the test would pass.

Smallest fix: compare against an independent legacy-N=1 reference or the parent implementation, covering outputs, all parameter gradients, head-call count, RNG, and bf16 self-contained-call behavior.

## Verified correct

- The N≥2 graph carries hidden state through `loop_fuse`, RMS normalization, and—in HQ/both—through the intermediate head, clean estimate, and `loop_embed`; earlier state is graphless and shared anchor/conditioning/DINO tensors remain live.
- The handwritten reference independently spells out the unroll, detachment boundary, HQ estimate, and intermediate head at [tests/test_looped.py:1315](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1315); it shares only the model’s leaf modules and RMS helper.
- Entry clearing remains before every parametrized prefix, and the first-carry clear is correct for ordinary A/B/C calls, accumulation, DDP, all feedback modes, and feedback-only training.
- N=1 source behavior is unchanged in values, gradients, head count, RNG, and cache-clear placement despite BP-03’s ineffective test.
- Enclosing `no_grad` is respected, and returned pass tensors are detached at [models/lightningdit.py:628](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:628).
- Intermediate HQ heads intentionally contribute parameter and input-path gradients; the compiled block/head variants remain below the recompile limit. A focused CPU-Inductor probe succeeded.
- `loop_grad_passes` adds no state-dict keys; strict initialization, LR groups, EMA, checkpoint resume, `loop_min_depth`, and frozen-backbone handling remain compatible.
- The bp2 config differs from `A_loop_rms.yml` only in its description, batch/accumulation, output directory, and new option. Four GPUs use `2/card × 4 accumulation × 4 cards = 32`.
- At commit `1f8aea1`, evaluation safely refuses the recorded key through `looped_eval/pipeline.py:132-135`; it does not evaluate with wrong numbers. Treating it as training-only is correct because inference runs under `no_grad`.
- Ten representative focused tests passed, including fp32 references, bf16 cached-versus-uncached gradients, HQ isolated contribution, self-contained calls, and config arithmetic.

## Regressions against previously passed behaviour

None in the previously reviewed N=1 path. BP-01 is confined to the new N≥2 gradient path.

G2B-R1-VERDICT-V5H9: FINDINGS

codex
So far, the production branch behaves as intended in source: for `N=1` the new condition is unreachable on non-final passes, while for `N≥2` it only changes hidden-mode diagnostic heads whose tensors are detached from the returned loss graph. I’m now checking the two harder cases: frozen-backbone execution (where grad mode can be on without any live trainable path yet) and reentrant checkpointing, which can internally run module forwards under `no_grad`.
exec
/bin/bash -lc 'git rev-parse HEAD && git status --short -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py && git diff --exit-code 234ad87 -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
234ad879f098e8fbe3db3409ee63204741140038

exec
/bin/bash -lc "git show 234ad87:models/lightningdit.py | nl -ba | sed -n '250,400p;675,718p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   250	        self.attn = Attention(
   251	            hidden_size,
   252	            num_heads=num_heads,
   253	            qkv_bias=True,
   254	            qk_norm=use_qknorm,
   255	            use_rmsnorm=use_rmsnorm,
   256	            **block_kwargs
   257	        )
   258	        
   259	        # Initialize MLP layer
   260	        mlp_hidden_dim = int(hidden_size * mlp_ratio)
   261	        approx_gelu = lambda: nn.GELU(approximate="tanh")
   262	        if use_swiglu:
   263	            # here we did not use SwiGLU from xformers because it is not compatible with torch.compile for now.
   264	            self.mlp = SwiGLUFFN(hidden_size, int(2/3 * mlp_hidden_dim))
   265	        else:
   266	            self.mlp = Mlp(
   267	                in_features=hidden_size,
   268	                hidden_features=mlp_hidden_dim,
   269	                act_layer=approx_gelu,
   270	                drop=0
   271	            )
   272	
   273	
   274	        self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size**0.5)
   275	
   276	        self.z_dims = z_dims
   277	        if self.z_dims is not None:
   278	            # self.num_fused_layers = num_fused_layers
   279	            # self.layer_weights = nn.Parameter(torch.zeros(num_fused_layers))
   280	            # approx_gelu = lambda: nn.GELU(approximate="tanh")
   281	            # self.layer_norm = nn.LayerNorm(self.z_dims)
   282	            # self.mlp_ca = Mlp(
   283	            #     in_features=self.z_dims,
   284	            #     hidden_features=hidden_size * encdim_ratio,
   285	            #     out_features=hidden_size,
   286	            #     act_layer=approx_gelu,
   287	            #     drop=0
   288	            # )
   289	
   290	            self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm)
   291	            # self.cross_attn = MultiHeadCrossAttention(d_model=hidden_size, num_heads=num_heads, qk_norm=use_qknorm, **block_kwargs)
   292	
   293	    @torch.compile
   294	    def forward(self, x, c, z=None, feat_rope=None):
   295	        B, N, C = x.shape
   296	
   297	        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
   298	            self.scale_shift_table[None] + c.reshape(B, 6, -1)
   299	        ).chunk(6, dim=1)
   300	
   301	        x = x + gate_msa * self.attn(modulate_adasin(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
   302	        if self.z_dims is not None:
   303	            x = x + self.cross_attn(x, z)
   304	        x = x + gate_mlp * self.mlp(modulate_adasin(self.norm2(x), shift_mlp, scale_mlp))
   305	
   306	        return x
   307	
   308	class FinalLayer(nn.Module):
   309	    """
   310	    The final layer of LightningDiT.
   311	    """
   312	    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
   313	        super().__init__()
   314	        if not use_rmsnorm:
   315	            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   316	        else:
   317	            self.norm_final = RMSNorm(hidden_size)
   318	        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
   319	        self.adaLN_modulation = nn.Sequential(
   320	            nn.SiLU(),
   321	            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
   322	        )
   323	    @torch.compile
   324	    def forward(self, x, c):
   325	        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
   326	        x = modulate(self.norm_final(x), shift, scale)
   327	        x = self.linear(x)
   328	        return x
   329	
   330	
   331	def _detach(z):
   332	    return z.detach() if torch.is_tensor(z) else z
   333	
   334	
   335	def _autocast_active():
   336	    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
   337	
   338	
   339	class LightningDiT(nn.Module):
   340	    """
   341	    Diffusion model with a Transformer backbone.
   342	    """
   343	    def __init__(
   344	        self,
   345	        input_size=32,
   346	        patch_size=2,
   347	        in_channels=32,
   348	        out_channels=32,
   349	        hidden_size=1152,
   350	        depth=28,
   351	        num_heads=16,
   352	        mlp_ratio=4.0,
   353	        learn_sigma=False,
   354	        use_qknorm=False,
   355	        use_swiglu=False,
   356	        use_rope=False,
   357	        use_rmsnorm=False,
   358	        wo_shift=False,
   359	        use_checkpoint=False,
   360	        z_dims=None,
   361	        encdim_ratio=2, 
   362	        num_fused_layers=1,
   363	        auxiliary_time_cond=False,
   364	        loop_fuse=False,
   365	        loop_state_norm='none',
   366	        loop_feedback='hidden',
   367	        loop_grad_passes=1,
   368	    ):
   369	        super().__init__()
   370	        self.learn_sigma = learn_sigma
   371	        self.in_channels = in_channels  # lq + zt
   372	        self.out_channels = out_channels
   373	        self.patch_size = patch_size
   374	        self.num_heads = num_heads
   375	        self.use_rope = use_rope
   376	        self.use_rmsnorm = use_rmsnorm
   377	        self.depth = depth
   378	        self.hidden_size = hidden_size
   379	        self.use_checkpoint = use_checkpoint
   380	        self.x_embedder = PatchEmbed(input_size, patch_size, self.in_channels, hidden_size, bias=True, strict_img_size=False)
   381	        self.t_embedder = TimestepEmbedder(hidden_size)
   382	        num_patches = self.x_embedder.num_patches
   383	        # Will use fixed sin-cos embedding:
   384	        # self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)
   385	
   386	        # use rotary position encoding, borrow from EVA
   387	        if self.use_rope:
   388	            half_head_dim = hidden_size // num_heads // 2
   389	            hw_seq_len = input_size // patch_size
   390	            self.feat_rope = VisionRotaryEmbeddingFast(
   391	                dim=half_head_dim,
   392	                pt_seq_len=hw_seq_len,
   393	            )
   394	        else:
   395	            self.feat_rope = None
   396	
   397	        self.t_block = nn.Sequential(
   398	            nn.SiLU(),
   399	            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
   400	        )
   675	        return dynamic_rope_fn
   676	
   677	    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
   678	        """
   679	        Forward pass that supports variable input sizes.
   680	        Unlike the standard forward, this dynamically generates RoPE
   681	        to accommodate the current input resolution.
   682	        """
   683	        N, C, H, W = x.shape
   684	        assert H == W, "forward_flexible currently only supports square inputs"
   685	
   686	        current_hw_seq_len = H // self.patch_size
   687	
   688	        self._fresh_autocast_casts()
   689	        x_in = x
   690	        x = self.x_embedder(x)   # (N, T, D)
   691	        t_raw = t   
   692	        t = self.t_embedder(t)                                          # (N, D)
   693	        r = self.r_embedder(r)*(t_raw-r).unsqueeze(-1) if self.r_embedder is not None else 0    # (N, D)
   694	        c = t + r                                                        # (N, D)
   695	
   696	        c0 = self.t_block(c)
   697	
   698	        if self.z_dims is not None and z is not None:
   699	            z = z[0]
   700	            z = self.layer_norm(z)  
   701	            z = self.mlp_ca(z)
   702	
   703	        if self.use_rope:
   704	            train_hw_seq_len = self.x_embedder.img_size[0] // self.patch_size
   705	            if current_hw_seq_len != train_hw_seq_len:
   706	                feat_rope = self._get_dynamic_rope(current_hw_seq_len, x.device, x.dtype)
   707	            else:
   708	                feat_rope = self.feat_rope
   709	        else:
   710	            feat_rope = None
   711	
   712	        return self._loop_blocks_and_head(x, c0, c, z, feat_rope, n_loops, return_passes, x_in, t_raw)
   713	
   714	  
   715	
   716	def interpolate_pos_embed_2d(pos_embed, new_size, old_size):
   717	    """
   718	    Interpolate 2D positional embeddings via bicubic resize.

exec
/bin/bash -lc 'git diff --name-status 423bdd1 234ad87 -- models && git diff --name-status 1f8aea1 234ad87' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
M	models/lightningdit.py
M	eval_looped.py
M	looped_eval/analyze.py
M	looped_eval/mech.py
A	looped_eval/ocr_analyze.py
A	looped_eval/ocr_common.py
A	looped_eval/ocr_regions.py
A	looped_eval/ocr_tair.py
M	looped_eval/pipeline.py
A	looped_eval/tair/launch.py
M	models/lightningdit.py
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827563_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_827622_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/sa_828073_crop_1.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/lexicon/summary.csv
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827563_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_827622_crop_0.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/sa_828073_crop_1.json
A	tests/fixtures/tair/abcnet_samtext_lv1/details/non_lexicon/summary.csv
A	tests/fixtures/tair/abcnet_samtext_lv1/run.log
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_827563_crop_0.json
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_827622_crop_0.json
A	tests/fixtures/tair/testr_samtext_lv1/details/sa_828073_crop_1.json
A	tests/fixtures/tair/testr_samtext_lv1/details/summary.csv
A	tests/fixtures/tair/testr_samtext_lv1/run.log
M	tests/test_eval_mech.py
A	tests/test_eval_ocr.py
M	tests/test_looped.py
M	train_vosr_distill.py

exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '1,180p;300,430p;1288,1315p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	"""CPU unit tests for the looped LightningDiT, the loop-aware losses and the loop-count sampler.
     2	Run from the VOSR dir:
     3	  CUDA_VISIBLE_DEVICES="" TORCHDYNAMO_DISABLE=1 PYTHONPATH=. python -m pytest -q tests/test_looped.py
     4	"""
     5	import random
     6	from types import SimpleNamespace
     7	
     8	import numpy as np
     9	import pytest
    10	import torch
    11	import torch.nn as nn
    12	
    13	from models.lightningdit import LightningDiT
    14	from models.light_decoder import LightDecoder
    15	from vosr import VOSR, sample_n_loops
    16	
    17	KW = dict(input_size=8, patch_size=2, in_channels=8, out_channels=4, hidden_size=64, depth=2, num_heads=4,
    18	          z_dims=32, encdim_ratio=1, auxiliary_time_cond=True, use_qknorm=True, use_swiglu=True,
    19	          use_rope=True, use_rmsnorm=True)
    20	
    21	
    22	def grad_ok(g):
    23	    """A gradient is present: not None, every value finite, and not all zero (NaN/inf fail)."""
    24	    return g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum() > 0)
    25	
    26	
    27	@pytest.fixture(autouse=True)
    28	def _no_cuda_rng(monkeypatch):
    29	    # the RCGM loss saves/restores the CUDA RNG state; make that a no-op on CPU
    30	    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **k: None)
    31	    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda *a, **k: None)
    32	
    33	
    34	def _models(seed=0):
    35	    torch.manual_seed(seed)
    36	    m0 = LightningDiT(**KW)
    37	    # give the zero-initialised head non-zero weights so outputs depend on the blocks
    38	    for p in m0.final_layer.parameters():
    39	        nn.init.normal_(p, std=0.1)
    40	    m1 = LightningDiT(**KW, loop_fuse=True)
    41	    m1.load_state_dict(m0.state_dict(), strict=False)
    42	    return m0, m1
    43	
    44	
    45	def _inputs(B=2, seed=1):
    46	    g = torch.Generator().manual_seed(seed)
    47	    x = torch.randn(B, 8, 8, 8, generator=g)
    48	    t = torch.rand(B, generator=g)
    49	    r = torch.rand(B, generator=g) * t
    50	    z = [torch.randn(B, 16, 32, generator=g)]
    51	    return x, t, r, z
    52	
    53	
    54	def test_default_model_has_no_loop_fuse_and_upstream_keys():
    55	    m0, m1 = _models()
    56	    assert m0.loop_fuse is None
    57	    assert not any(k.startswith("loop_fuse") for k in m0.state_dict())
    58	    assert set(m1.state_dict()) - set(m0.state_dict()) == {"loop_fuse.weight", "loop_fuse.bias"}
    59	    assert torch.count_nonzero(m1.loop_fuse.weight) == 0 and torch.count_nonzero(m1.loop_fuse.bias) == 0
    60	
    61	
    62	def test_upstream_state_dict_load_missing_keys():
    63	    m0, _ = _models()
    64	    looped = LightningDiT(**KW, loop_fuse=True)
    65	    msg = looped.load_state_dict(m0.state_dict(), strict=False)
    66	    assert sorted(msg.missing_keys) == ["loop_fuse.bias", "loop_fuse.weight"] and not msg.unexpected_keys
    67	    plain = LightningDiT(**KW)
    68	    msg = plain.load_state_dict(m0.state_dict(), strict=False)
    69	    assert not msg.missing_keys and not msg.unexpected_keys
    70	
    71	
    72	@pytest.mark.parametrize("flexible", [False, True])
    73	def test_zero_fuse_equivalence(flexible):
    74	    m0, m1 = _models()
    75	    m0.eval(), m1.eval()
    76	    x, t, r, z = _inputs()
    77	    with torch.no_grad():
    78	        f0 = m0.forward_flexible if flexible else m0.forward
    79	        f1 = m1.forward_flexible if flexible else m1.forward
    80	        ref = f0(x, t, r, z)
    81	        for n in (1, 2, 3, 4, 8):
    82	            assert torch.equal(f1(x, t, r, z, n_loops=n), ref)
    83	
    84	
    85	@pytest.mark.parametrize("flexible", [False, True])
    86	def test_nonzero_fuse_changes_output_only_for_two_or_more_loops(flexible):
    87	    m0, m1 = _models()
    88	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
    89	    nn.init.normal_(m1.loop_fuse.bias, std=0.1)
    90	    x, t, r, z = _inputs()
    91	    with torch.no_grad():
    92	        f1 = m1.forward_flexible if flexible else m1.forward
    93	        ref = m0(x, t, r, z)
    94	        assert torch.equal(f1(x, t, r, z, n_loops=1), ref)
    95	        for n in (2, 3):
    96	            assert (f1(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
    97	
    98	
    99	def test_n_loops_without_loop_fuse_raises():
   100	    m0, _ = _models()
   101	    x, t, r, z = _inputs()
   102	    with pytest.raises(ValueError):
   103	        m0(x, t, r, z, n_loops=2)
   104	    with pytest.raises(ValueError):
   105	        m0.forward_flexible(x, t, r, z, n_loops=2)
   106	
   107	
   108	def _record_block_grad_mode(model):
   109	    seen = []
   110	    blk = model.blocks[0]
   111	    orig = blk.forward
   112	
   113	    def wrapped(*a, **k):
   114	        seen.append(torch.is_grad_enabled())
   115	        return orig(*a, **k)
   116	    blk.forward = wrapped
   117	    return seen
   118	
   119	
   120	@pytest.mark.parametrize("use_checkpoint", [False, True])
   121	def test_gradient_only_through_last_pass(use_checkpoint):
   122	    _, m1 = _models()
   123	    m1.use_checkpoint = use_checkpoint
   124	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   125	    seen = _record_block_grad_mode(m1)
   126	    x, t, r, z = _inputs()
   127	    out = m1(x, t, r, z, n_loops=3)
   128	    # checkpoint(use_reentrant=True) runs the block forward under no_grad, then re-runs it in backward
   129	    if not use_checkpoint:
   130	        assert seen == [False, False, True]
   131	    else:
   132	        assert seen == [False, False, False]
   133	    out.square().mean().backward()
   134	    if use_checkpoint:
   135	        assert seen[-1] is True  # recomputation in backward happens for the last pass only
   136	        assert len(seen) == 4
   137	    assert grad_ok(m1.loop_fuse.weight.grad)
   138	    assert grad_ok(m1.x_embedder.proj.weight.grad)
   139	
   140	    # the gradient equals that of a manual "previous passes detached" computation
   141	    g_loop = {n: p.grad.clone() for n, p in m1.named_parameters() if p.grad is not None}
   142	    m1.zero_grad(set_to_none=True)
   143	    with torch.no_grad():
   144	        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
   145	    h_prev = passes["hidden"][-1]
   146	    orig_fuse = m1.loop_fuse.forward
   147	    calls = []
   148	
   149	    def fuse_from_fixed_h(h):
   150	        calls.append(1)
   151	        return orig_fuse(h_prev)
   152	    m1.loop_fuse.forward = fuse_from_fixed_h
   153	    out2 = m1(x, t, r, z, n_loops=2)  # pass 2 input = x0 + loop_fuse(h_prev of the 3-loop run)
   154	    m1.loop_fuse.forward = orig_fuse
   155	    torch.testing.assert_close(out2, out.detach(), rtol=0, atol=1e-6)
   156	    out2.square().mean().backward()
   157	    for n, g in g_loop.items():
   158	        torch.testing.assert_close(m1.get_parameter(n).grad, g, rtol=1e-5, atol=1e-7)
   159	
   160	
   161	def test_no_grad_respected():
   162	    _, m1 = _models()
   163	    seen = _record_block_grad_mode(m1)
   164	    x, t, r, z = _inputs()
   165	    with torch.no_grad():
   166	        out = m1(x, t, r, z, n_loops=3)
   167	    assert seen == [False, False, False] and not out.requires_grad
   168	
   169	
   170	def test_return_passes():
   171	    _, m1 = _models()
   172	    nn.init.normal_(m1.loop_fuse.weight, std=0.1)
   173	    x, t, r, z = _inputs()
   174	    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
   175	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   176	    assert all(not h.requires_grad for h in passes["hidden"] + passes["outputs"])
   177	    assert out.requires_grad
   178	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   179	    with torch.no_grad():
   180	        for k in (1, 2):
   300	    assert grad_ok(student.blocks[0].attn.qkv.weight.grad)
   301	    assert all(p.grad is None for p in dec.parameters())
   302	    assert student.loop_fuse.weight.grad is None   # unused at n_loops == 1
   303	
   304	
   305	# ---------------- loop-count sampler ----------------
   306	
   307	def test_sampler_deterministic_uniform_and_isolated():
   308	    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
   309	    a = [sample_n_loops(42, s, 4) for s in range(4000)]
   310	    b = [sample_n_loops(42, s, 4) for s in range(4000)]
   311	    assert a == b
   312	    assert random.getstate() == st[0]
   313	    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
   314	               for x, y in zip(np.random.get_state(), st[1]))
   315	    assert torch.equal(torch.get_rng_state(), st[2])
   316	    assert set(a) == {1, 2, 3, 4}
   317	    counts = np.bincount(a, minlength=5)[1:]
   318	    assert np.all(np.abs(counts / len(a) - 0.25) < 0.03), counts
   319	    assert [sample_n_loops(43, s, 4) for s in range(200)] != a[:200]
   320	    assert all(sample_n_loops(42, s, 1) == 1 for s in range(50))
   321	
   322	
   323	
   324	# ---------------- DDP: loop_fuse unused on n_loops == 1 steps ----------------
   325	
   326	def _ddp_worker(rank, world, port, find_unused, q):
   327	    import os
   328	    import torch.distributed as dist
   329	    from torch.nn.parallel import DistributedDataParallel as DDP
   330	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   331	    dist.init_process_group("gloo", rank=rank, world_size=world)
   332	    try:
   333	        torch.manual_seed(0)
   334	        m = DDP(LightningDiT(**KW, loop_fuse=True), find_unused_parameters=find_unused)
   335	        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
   336	        x, t, r, z = _inputs(seed=10 + rank)
   337	        for step in range(4):
   338	            n = sample_n_loops(42, step, 2)  # same on every rank
   339	            opt.zero_grad(set_to_none=True)
   340	            m(x, t, r, z, n_loops=n).square().mean().backward()
   341	            opt.step()
   342	        w = m.module.loop_fuse.weight.detach().clone()
   343	        dist.all_reduce(w)
   344	        q.put((rank, "ok", torch.allclose(w / world, m.module.loop_fuse.weight)))
   345	    except Exception as e:  # noqa
   346	        q.put((rank, "err", repr(e)[:200]))
   347	    finally:
   348	        dist.destroy_process_group()
   349	
   350	
   351	def test_ddp_unused_loop_fuse_with_find_unused_parameters():
   352	    import torch.multiprocessing as mp
   353	    seq = [sample_n_loops(42, s, 2) for s in range(4)]
   354	    assert 1 in seq and 2 in seq  # the run exercises both an unused and a used loop_fuse step
   355	    ctx = mp.get_context("spawn")
   356	    q = ctx.Queue()
   357	    procs = [ctx.Process(target=_ddp_worker, args=(r, 2, 29511, True, q)) for r in range(2)]
   358	    [p.start() for p in procs]
   359	    [p.join(120) for p in procs]
   360	    res = sorted(q.get(timeout=10) for _ in procs)
   361	    assert all(s == "ok" and same for _, s, same in res), res
   362	
   363	
   364	# ---------------- loop_state_norm / loop_fuse_lr_mult ----------------
   365	
   366	def _models_rms(seed=0):
   367	    m0, _ = _models(seed)
   368	    m_rms = LightningDiT(**KW, loop_fuse=True, loop_state_norm="rms")
   369	    m_rms.load_state_dict(m0.state_dict(), strict=False)
   370	    return m0, m_rms
   371	
   372	
   373	@pytest.mark.parametrize("flexible", [False, True])
   374	def test_rms_zero_fuse_equivalence(flexible):
   375	    m0, m_rms = _models_rms()
   376	    x, t, r, z = _inputs()
   377	    with torch.no_grad():
   378	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   379	        f = m_rms.forward_flexible if flexible else m_rms
   380	        for n in (1, 2, 4):
   381	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   382	
   383	
   384	def test_rms_changes_output_only_with_nonzero_fuse_and_two_or_more_loops():
   385	    _, m_none = _models()
   386	    _, m_rms = _models_rms()
   387	    for m in (m_none, m_rms):
   388	        torch.manual_seed(5)
   389	        nn.init.normal_(m.loop_fuse.weight, std=0.1)
   390	        nn.init.normal_(m.loop_fuse.bias, std=0.1)
   391	    x, t, r, z = _inputs()
   392	    with torch.no_grad():
   393	        assert torch.equal(m_rms(x, t, r, z, n_loops=1), m_none(x, t, r, z, n_loops=1))
   394	        for n in (2, 3):
   395	            assert (m_rms(x, t, r, z, n_loops=n) - m_none(x, t, r, z, n_loops=n)).abs().max() > 1e-4
   396	        # the fused input is the RMS-normalised state
   397	        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
   398	        h = p["hidden"][0]
   399	        hn = m_rms._loop_state(h)
   400	        torch.testing.assert_close(hn.pow(2).mean(-1), torch.ones_like(hn[..., 0]), rtol=1e-4, atol=1e-4)
   401	        assert torch.equal(m_none._loop_state(h), h)
   402	    with pytest.raises(AssertionError):
   403	        LightningDiT(**KW, loop_fuse=True, loop_state_norm="layer")
   404	
   405	
   406	def test_rms_gradient_only_last_pass():
   407	    _, m = _models_rms()
   408	    nn.init.normal_(m.loop_fuse.weight, std=0.1)
   409	    seen = _record_block_grad_mode(m)
   410	    x, t, r, z = _inputs()
   411	    m(x, t, r, z, n_loops=3).square().mean().backward()
   412	    assert seen == [False, False, True]
   413	    assert grad_ok(m.loop_fuse.weight.grad)
   414	
   415	
   416	def test_optimizer_param_groups():
   417	    from train_vosr_distill import optimizer_params
   418	    _, m = _models()
   419	    # default: exactly model.parameters() -> one group, as upstream
   420	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 1.0), lr=2e-5)
   421	    assert len(opt.param_groups) == 1 and len(opt.param_groups[0]["params"]) == len(list(m.parameters()))
   422	    opt = torch.optim.AdamW(optimizer_params(m, 2e-5, 0.1), lr=2e-5)
   423	    assert len(opt.param_groups) == 2
   424	    assert opt.param_groups[0]["lr"] == 2e-5 and opt.param_groups[1]["lr"] == pytest.approx(2e-6)
   425	    ids = {id(p) for p in opt.param_groups[1]["params"]}
   426	    assert ids == {id(m.loop_fuse.weight), id(m.loop_fuse.bias)}
   427	    assert len(opt.param_groups[0]["params"]) + 2 == len(list(m.parameters()))
   428	    # the scheduler scales each group from its own base lr
   429	    from diffusers.optimization import get_scheduler
   430	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
  1288	        assert cfg["train_feedback_only"] is True and cfg["loop_min_depth"] == 2 and cfg["loop"] is True
  1289	        with pytest.raises(ValueError, match="placeholder"):
  1290	            T.check_loop_config(SimpleNamespace(**cfg))
  1291	        cfg["pretrained_ckpt"] = "/mnt/sdf/hyunbin/LoopedVOSR/runs/A_c1/x/clean_weights/ema_model.safetensors"
  1292	        T.check_loop_config(SimpleNamespace(**cfg))
  1293	    assert yaml.safe_load(open("configs/looped/A_fb_hq_frozen.yml"))["loop_feedback"] == "hq"
  1294	    rms = yaml.safe_load(open("configs/looped/A_fb_rms_frozen.yml"))
  1295	    assert rms.get("loop_feedback", "hidden") == "hidden" and rms["loop_state_norm"] == "rms"
  1296	
  1297	
  1298	# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
  1299	
  1300	FB_MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
  1301	
  1302	
  1303	def _looped_n(mode, norm="none", n_grad=1, seed_fb=3):
  1304	    m0, _ = _models()
  1305	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
  1306	    m.load_state_dict(m0.state_dict(), strict=False)
  1307	    if seed_fb is not None:
  1308	        torch.manual_seed(seed_fb)
  1309	        for k, p in m.named_parameters():
  1310	            if k.startswith(("loop_fuse.", "loop_embed.")):
  1311	                nn.init.normal_(p, std=0.05)
  1312	    return m
  1313	
  1314	
  1315	def _unrolled_reference(m, x, t, r, z, n_loops, n_grad):

exec
/bin/bash -lc "rg -n \"check_loop_config\\(|LOOPED_DEFAULTS|loop_grad_passes|use_checkpoint\" train_vosr_distill.py models/lightningdit.py configs/looped tests/test_looped.py" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
tests/test_looped.py:120:@pytest.mark.parametrize("use_checkpoint", [False, True])
tests/test_looped.py:121:def test_gradient_only_through_last_pass(use_checkpoint):
tests/test_looped.py:123:    m1.use_checkpoint = use_checkpoint
tests/test_looped.py:129:    if not use_checkpoint:
tests/test_looped.py:134:    if use_checkpoint:
tests/test_looped.py:461:    assert T.LOOPED_DEFAULTS["strict_init"] is False
tests/test_looped.py:765:        for k, v in T.LOOPED_DEFAULTS.items():
tests/test_looped.py:1109:    d = dict(T.LOOPED_DEFAULTS)
tests/test_looped.py:1120:        T.check_loop_config(ok)
tests/test_looped.py:1128:            T.check_loop_config(bad)
tests/test_looped.py:1286:        for k, v in T.LOOPED_DEFAULTS.items():
tests/test_looped.py:1290:            T.check_loop_config(SimpleNamespace(**cfg))
tests/test_looped.py:1292:        T.check_loop_config(SimpleNamespace(**cfg))
tests/test_looped.py:1298:# ---------------- T3: gradient through the last N passes (loop_grad_passes) ----------------
tests/test_looped.py:1305:    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm, loop_grad_passes=n_grad)
tests/test_looped.py:1372:LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
tests/test_looped.py:1395:    assert "loop_grad_passes" not in src
tests/test_looped.py:1452:def test_loop_grad_passes_rejects_bool():
tests/test_looped.py:1456:            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
tests/test_looped.py:1457:        with pytest.raises(ValueError, match="loop_grad_passes"):
tests/test_looped.py:1458:            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
tests/test_looped.py:1461:            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
tests/test_looped.py:1463:        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
tests/test_looped.py:1465:        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
tests/test_looped.py:1466:    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
tests/test_looped.py:1532:            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=bad)
tests/test_looped.py:1534:        LightningDiT(**KW, loop_grad_passes=2)          # not looped
tests/test_looped.py:1535:    assert LightningDiT(**KW, loop_fuse=True, loop_grad_passes="all").loop_grad_passes == "all"
tests/test_looped.py:1666:    assert cfg["loop_grad_passes"] == 2 and cfg["loop_state_norm"] == "rms" and cfg["loop"] is True
tests/test_looped.py:1669:    assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
models/lightningdit.py:359:        use_checkpoint=False,
models/lightningdit.py:367:        loop_grad_passes=1,
models/lightningdit.py:379:        self.use_checkpoint = use_checkpoint
models/lightningdit.py:446:        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and not isinstance(loop_grad_passes, bool)
models/lightningdit.py:447:                                             and loop_grad_passes >= 1), loop_grad_passes
models/lightningdit.py:448:        assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
models/lightningdit.py:449:        self.loop_grad_passes = loop_grad_passes
models/lightningdit.py:587:        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
models/lightningdit.py:595:        use_checkpoint = self.use_checkpoint
models/lightningdit.py:599:        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
models/lightningdit.py:615:                    if use_checkpoint:
train_vosr_distill.py:345:LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
train_vosr_distill.py:348:                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
train_vosr_distill.py:403:def check_loop_config(args):
train_vosr_distill.py:409:    lgp = args.loop_grad_passes
train_vosr_distill.py:411:        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
train_vosr_distill.py:413:        raise ValueError("loop_grad_passes other than 1 requires loop: true")
train_vosr_distill.py:456:    for k, v in LOOPED_DEFAULTS.items():
train_vosr_distill.py:461:    check_loop_config(args)
train_vosr_distill.py:624:        loop_grad_passes=args.loop_grad_passes,
configs/looped/A_loop_rms_bp2.yml:1:# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
configs/looped/A_loop_rms_bp2.yml:114:loop_grad_passes: 2

exec
/bin/bash -lc "git show 234ad87:configs/looped/A_loop_rms.yml | nl -ba | sed -n '1,130p'; git show 234ad87:configs/looped/A_loop_rms_bp2.yml | nl -ba | sed -n '1,130p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
     1	# Looped VOSR pilot, run A_loop_rms: fine-tune VOSR_0.5B_os, loss set A, looped (n_loops ~ U{1..4} per step), fed-back state RMS-normalised (plan 5.2).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 16   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 4/card x accumulation 2 = 32. One card: --set train_batch_size=4 gradient_accumulation_steps=8 (micro-batch 8 OOMs in the decoder+LPIPS backward)
    14	gradient_accumulation_steps: 2
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	loop_state_norm: rms
   114	lambda_recon: 0.5
   115	inloop_eval: false
   116	step_log: step_log.jsonl
   117	save_full_state: true
   118	strict_init: true
     1	# Looped VOSR, run A_loop_rms_bp2: A_loop_rms (loss set A, hidden feedback RMS-normalised, n_loops ~ U{1..4}) with gradient through the last 2 passes (loop_grad_passes: 2).
     2	# Generated from configs/train_yml/one_step/VOSR_0.5B.yml; only the keys below the marker and the
     3	# dataset/steps/ckpt/ema/output keys differ.
     4	train_dataset_config: configs/looped/satext_train_dataset.txt
     5	suffix: ''
     6	
     7	test_lq_dir: preset/datasets/RealSR/test_LR
     8	test_gt_dir: preset/datasets/RealSR/test_HR
     9	test_upscale: 4
    10	
    11	infer_steps: 1
    12	resolution: 512
    13	train_batch_size: 8   # GLOBAL per micro-step (divided by #processes). 4 GPUs: 2/card x accumulation 4 = 32 (half of A_loop_rms per card: activations of 2 passes are kept). One card: --set train_batch_size=2 gradient_accumulation_steps=16
    14	gradient_accumulation_steps: 4
    15	dataloader_num_workers: 8
    16	
    17	# Model configuration
    18	
    19	patch_size: 2
    20	mlp_ratio: 4
    21	use_qknorm: True
    22	use_swiglu: True
    23	use_rope: True
    24	use_rmsnorm: True
    25	wo_shift: False
    26	
    27	dim: 1024
    28	depth: 28
    29	num_heads: 16
    30	
    31	use_8bit_adam: False
    32	
    33	
    34	ae_type: sd2
    35	ae_path: preset/ckpts/stable-diffusion-2-1-base
    36	lwdecoder_path: preset/ckpts/sd21_lwdecoder.pth
    37	
    38	
    39	# Training configuration
    40	learning_rate: 2.0e-5
    41	max_train_steps: 5000
    42	checkpointing_steps: 2500
    43	inference_steps: 5000
    44	adam_beta1: 0.9
    45	adam_beta2: 0.95
    46	adam_weight_decay: 1.0e-2
    47	adam_epsilon: 1.0e-08
    48	max_grad_norm: 1.0
    49	lr_scheduler: constant_with_warmup 
    50	lr_warmup_steps: 0
    51	lr_num_cycles: 1
    52	
    53	use_ema: True
    54	mixed_precision: bf16
    55	tracker_project_name: vosr
    56	seed: 42
    57	ema_decay: 0.999
    58	
    59	time_dist: ['uniform', 0, 1.0]
    60	
    61	
    62	
    63	cfg_ratio: 0.1
    64	cfg_scale: 0.5
    65	
    66	teacher_ckpt: preset/ckpts/VOSR_0.5B_ms/checkpoints/ema_model.safetensors
    67	
    68	
    69	
    70	weak_cond_strength_aelq: 0.1
    71	weak_cond_strength_aelq_list: [0.05, 0.25]
    72	
    73	
    74	
    75	cond_strength_aelq_list: [5, 1]
    76	
    77	
    78	dinov2_size: 448
    79	enc_type: dinov2b
    80	enc_dim: 768
    81	layer_dinov2b_list: [8] # [2,5,8,11]
    82	
    83	interp_type: lin
    84	
    85	u_weight: 1.0
    86	a: 1.0
    87	b: 1.0
    88	
    89	use_pos: False
    90	train_steps: 2
    91	encdim_ratio: 3
    92	t_start: 0
    93	t_end: 1
    94	resume_ckpt: ~
    95	pretrained_ckpt: preset/ckpts/VOSR_0.5B_os/checkpoints/ema_model.safetensors
    96	distill_type: rcgm # shortcut, rcgm
    97	
    98	# logging
    99	logging_dir: logs
   100	output_dir: /mnt/sdf/hyunbin/LoopedVOSR/runs/A_loop_rms_bp2
   101	report_to: none
   102	
   103	
   104	
   105	
   106	dataset_type: txt
   107	shuffle_buffer: 2000
   108	
   109	# ---- Looped VOSR keys ----
   110	loss_set: A
   111	loop: true
   112	loop_max_depth: 4
   113	loop_state_norm: rms
   114	loop_grad_passes: 2
   115	lambda_recon: 0.5
   116	inloop_eval: false
   117	step_log: step_log.jsonl
   118	save_full_state: true
   119	strict_init: true

exec
/bin/bash -lc "git show 234ad87:train_vosr_distill.py | nl -ba | sed -n '335,475p;590,640p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   335	                dataset_path, repeat = parts[0], 1
   336	            elif len(parts) == 2:
   337	                dataset_path, repeat = parts[0], int(parts[1])
   338	            else:
   339	                raise ValueError(f"Invalid line format: {line}")
   340	            txt_paths.append(dataset_path)
   341	            probs.append(repeat)
   342	    return txt_paths, probs
   343	
   344	
   345	LOOPED_DEFAULTS = dict(loss_set='B', loop=False, loop_max_depth=4, lambda_recon=0.5,
   346	                       inloop_eval=True, step_log=None, save_full_state=True,
   347	                       loop_state_norm='none', loop_fuse_lr_mult=1.0, strict_init=False, loop_feedback='hidden',
   348	                       train_feedback_only=False, loop_min_depth=1, loop_grad_passes=1)
   349	PRETRAINED_PLACEHOLDER = '__SET_AT_LAUNCH__'  # configs whose pretrained_ckpt must come from --set
   350	
   351	ROPE_BUFFERS = {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}  # skipped by the loader on purpose
   352	
   353	
   354	FEEDBACK_PREFIXES = ('loop_fuse.', 'loop_embed.')  # parameters of the loop feedback modules
   355	
   356	
   357	def feedback_keys(loop, loop_feedback='hidden'):
   358	    """State-dict keys of the feedback modules a student built with (loop, loop_feedback) has."""
   359	    if not loop:
   360	        return set()
   361	    keys = set()
   362	    if loop_feedback in ('hidden', 'both'):
   363	        keys |= {'loop_fuse.weight', 'loop_fuse.bias'}
   364	    if loop_feedback in ('hq', 'both'):
   365	        keys |= {'loop_embed.proj.weight', 'loop_embed.proj.bias'}
   366	    return keys
   367	
   368	
   369	def check_strict_init(missing_keys, unexpected_keys, skipped_keys, loop, loop_feedback='hidden'):
   370	    """strict_init: a looped student misses exactly its feedback modules' keys, a control misses
   371	    nothing (rope buffers excluded); no unexpected or skipped keys in either case."""
   372	    missing = set(missing_keys) - ROPE_BUFFERS
   373	    expected = feedback_keys(loop, loop_feedback)
   374	    if missing != expected or unexpected_keys or skipped_keys:
   375	        raise ValueError(f"strict_init: pretrained load mismatch: missing={sorted(missing)} expected={sorted(expected)} "
   376	                         f"unexpected={list(unexpected_keys)} skipped={list(skipped_keys)}")
   377	
   378	
   379	def check_resume_ckpt(args):
   380	    """Our configs (strict_init) must auto-resume: upstream appends '_resume' to exp_name whenever
   381	    resume_ckpt is not None, which silently moves the output directory."""
   382	    if args.strict_init and getattr(args, 'resume_ckpt', None) is not None:
   383	        raise ValueError("resume_ckpt is set (adds '_resume' to the output dir). To resume, leave resume_ckpt "
   384	                         "unset and rerun the identical command: the latest checkpoint is found automatically.")
   385	
   386	
   387	def resume_event(step, resume_path, num_processes, local_batch_size, args):
   388	    return {"resumed_from_step": int(step), "resume_path": str(resume_path), "unix_time": time.time(),
   389	            "time": time.strftime('%Y-%m-%d %H:%M:%S %Z'), "num_processes": int(num_processes),
   390	            "local_batch_size": int(local_batch_size), "train_batch_size": args.train_batch_size,
   391	            "gradient_accumulation_steps": args.gradient_accumulation_steps,
   392	            "global_batch_per_optimizer_step": int(local_batch_size) * int(num_processes) * args.gradient_accumulation_steps}
   393	
   394	
   395	def step_log_terms(step_terms, reduce_mean):
   396	    """Mean of each logged term over this process's accumulation micro-batches, then over processes
   397	    (reduce_mean: one collective on a stacked, detached tensor; called on every rank)."""
   398	    keys = list(step_terms[0])
   399	    local = torch.stack([torch.stack([d[k].detach().float() for d in step_terms]).mean() for k in keys])
   400	    return dict(zip(keys, reduce_mean(local).tolist()))
   401	
   402	
   403	def check_loop_config(args):
   404	    """Fail loudly on inconsistent loop keys (train_feedback_only, loop_min_depth, placeholder ckpt)."""
   405	    if not 1 <= args.loop_min_depth <= args.loop_max_depth:
   406	        raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
   407	    if args.loop_min_depth != 1 and not args.loop:
   408	        raise ValueError("loop_min_depth != 1 requires loop: true")
   409	    lgp = args.loop_grad_passes
   410	    if not (lgp == 'all' or (isinstance(lgp, int) and not isinstance(lgp, bool) and lgp >= 1)):
   411	        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
   412	    if lgp != 1 and not args.loop:
   413	        raise ValueError("loop_grad_passes other than 1 requires loop: true")
   414	    if args.train_feedback_only and not args.loop:
   415	        raise ValueError("train_feedback_only requires loop: true")
   416	    if args.train_feedback_only and args.loop_min_depth < 2:
   417	        raise ValueError("train_feedback_only requires loop_min_depth >= 2 (a 1-pass step has no trainable "
   418	                         "parameter in the graph)")
   419	    if PRETRAINED_PLACEHOLDER in str(getattr(args, 'pretrained_ckpt', '')):
   420	        raise ValueError(f"pretrained_ckpt is the placeholder {args.pretrained_ckpt!r}: pass "
   421	                         f"--set pretrained_ckpt=<control run clean weights> at launch")
   422	
   423	
   424	def freeze_all_but_feedback(model):
   425	    """train_feedback_only: only loop_fuse.* / loop_embed.* stay trainable."""
   426	    for n, p in model.named_parameters():
   427	        p.requires_grad_(n.startswith(FEEDBACK_PREFIXES))
   428	
   429	
   430	def optimizer_params(model, lr, loop_fuse_lr_mult=1.0, feedback_only=False):
   431	    """Parameters for the optimizer: model.parameters() exactly as upstream when the multiplier is 1,
   432	    else two groups with the feedback modules (loop_fuse.*, loop_embed.*) at lr * loop_fuse_lr_mult.
   433	    feedback_only: the feedback parameters only (one group at lr * loop_fuse_lr_mult)."""
   434	    if feedback_only:
   435	        fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   436	        assert fuse, "train_feedback_only requires loop: true"
   437	        return [{'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   438	    if loop_fuse_lr_mult == 1.0:
   439	        return model.parameters()
   440	    fuse = [p for n, p in model.named_parameters() if n.startswith(FEEDBACK_PREFIXES)]
   441	    assert fuse, "loop_fuse_lr_mult != 1 requires loop: true"
   442	    rest = [p for n, p in model.named_parameters() if not n.startswith(FEEDBACK_PREFIXES)]
   443	    return [{'params': rest}, {'params': fuse, 'lr': lr * loop_fuse_lr_mult}]
   444	
   445	
   446	def main(config_path, overrides=()):
   447	    
   448	    
   449	    # Load configuration
   450	    import os
   451	    from argparse import Namespace
   452	    config = load_config(config_path)
   453	    for kv in overrides:  # --set key=value (value parsed as YAML)
   454	        k, v = kv.split('=', 1)
   455	        config[k] = yaml.safe_load(v)
   456	    for k, v in LOOPED_DEFAULTS.items():
   457	        config.setdefault(k, v)
   458	    assert config['loss_set'] in ('A', 'B', 'C'), config['loss_set']
   459	    args = Namespace(**config)
   460	    check_resume_ckpt(args)
   461	    check_loop_config(args)
   462	    args.report_to = normalize_report_to(getattr(args, "report_to", None))
   463	
   464	
   465	
   466	    if args.train_dataset_config is not None:
   467	        txt_paths, probs = load_dataset_config(args.train_dataset_config)
   468	        args.train_dataset_txt_paths_list = txt_paths
   469	        args.train_dataset_prob_paths_list = probs
   470	
   471	    weak_cond_strength_aelq = f'{args.weak_cond_strength_aelq_list[0]}-{args.weak_cond_strength_aelq_list[1]}'
   472	    cfg_param = f's{args.cfg_scale}-r{args.cfg_ratio}-wc{weak_cond_strength_aelq}'
   473	
   474	    if args.time_dist[0] == 'uniform':
   475	        td = 'uni'
   590	        if accelerator.is_main_process:
   591	            print(f'=======> Loaded teacher weights from {tea_ckpt_path}')
   592	    
   593	    if model_tea is not None:
   594	        model_tea = model_tea.to(accelerator.device)
   595	        model_tea.eval()
   596	        requires_grad(model_tea, False)
   597	
   598	    if accelerator.is_main_process and model_tea is not None:
   599	        tea_total_params = sum(p.numel() for p in model_tea.parameters())
   600	        logger.info(f"===========> Teacher parameters: {tea_total_params} ({tea_total_params / 1e9:.3f} B)")
   601	
   602	    # Student: with auxiliary_time_cond
   603	    model = LightningDiT(
   604	        input_size=args.resolution // 8,
   605	        patch_size=args.patch_size,
   606	        in_channels=2*base_channel,
   607	        out_channels=base_channel,
   608	        hidden_size=args.dim,
   609	        depth=args.depth,
   610	        num_heads=args.num_heads,
   611	        mlp_ratio=args.mlp_ratio,
   612	        z_dims=args.enc_dim,
   613	        encdim_ratio=args.encdim_ratio,
   614	        auxiliary_time_cond=True,
   615	        use_qknorm=args.use_qknorm,
   616	        use_swiglu=args.use_swiglu,
   617	        use_rope=args.use_rope,
   618	        use_rmsnorm=args.use_rmsnorm,
   619	        wo_shift=args.wo_shift,
   620	        num_fused_layers=len(args.layer_dinov2b_list), 
   621	        loop_fuse=args.loop,
   622	        loop_state_norm=args.loop_state_norm,
   623	        loop_feedback=args.loop_feedback,
   624	        loop_grad_passes=args.loop_grad_passes,
   625	    )
   626	    if args.train_feedback_only:  # before the optimizer and the EMA copy are built
   627	        freeze_all_but_feedback(model)
   628	
   629	    # Sets A/C: frozen light decoder (as in inference_vosr_onestep.py) and LPIPS-VGG loss.
   630	    # Built before set_seed, so their init-time RNG draws do not affect data/noise pairing.
   631	    decode_fn = lpips_loss_fn = None
   632	    if args.loss_set in ('A', 'C'):
   633	        assert args.ae_type == 'sd2', "loss sets A/C use the SD2 light decoder"
   634	        from models.light_decoder import LightDecoder
   635	        lw_ckpt = torch.load(getattr(args, 'lwdecoder_path', 'preset/ckpts/sd21_lwdecoder.pth'), map_location="cpu")
   636	        dec_config = lw_ckpt["config"]
   637	        light_decoder = LightDecoder(
   638	            in_channels=dec_config["in_channels"],
   639	            out_channels=dec_config["out_channels"],
   640	            block_out_channels=tuple(dec_config["block_out_channels"]),

exec
/bin/bash -lc "git diff 1f8aea1 234ad87 -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py | sed -n '1,320p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
diff --git a/models/lightningdit.py b/models/lightningdit.py
index 71fcb60..65b25f4 100644
--- a/models/lightningdit.py
+++ b/models/lightningdit.py
@@ -443,8 +443,8 @@ class LightningDiT(nn.Module):
         assert loop_fuse or loop_feedback == 'hidden', "loop_feedback other than 'hidden' requires loop_fuse=True"
         self.loop_feedback = loop_feedback
         # How many of the last passes of a call carry gradient: an int >= 1, or 'all'. 1 = only the last.
-        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and loop_grad_passes >= 1), \
-            loop_grad_passes
+        assert loop_grad_passes == 'all' or (isinstance(loop_grad_passes, int) and not isinstance(loop_grad_passes, bool)
+                                             and loop_grad_passes >= 1), loop_grad_passes
         assert loop_fuse or loop_grad_passes == 1, "loop_grad_passes other than 1 requires loop_fuse=True"
         self.loop_grad_passes = loop_grad_passes
         self.loop_fuse = nn.Linear(hidden_size, hidden_size) if loop_fuse and loop_feedback != 'hq' else None
@@ -620,8 +620,12 @@ class LightningDiT(nn.Module):
                 if last:
                     x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
                     out = self.unpatchify(x)                  # (N, out_channels, H, W)
-                elif carry and grad_enabled and self.loop_embed is not None:
-                    u_prev = self.unpatchify(self.final_layer(h, c))   # graph kept into the next gradient pass
+                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
+                    # graph kept into the next gradient pass (hq/both). When only return_passes needs it
+                    # (hidden mode) the head still runs with grad: a no-grad head here, after the first-carry
+                    # clear, would cache graph-less head casts that the final head then reuses. Its output
+                    # only goes to the detached outputs list, so it adds no gradient.
+                    u_prev = self.unpatchify(self.final_layer(h, c))
                 elif self.loop_embed is not None or return_passes:
                     with torch.no_grad():
                         u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
diff --git a/tests/test_looped.py b/tests/test_looped.py
index ae4142d..532b5d9 100644
--- a/tests/test_looped.py
+++ b/tests/test_looped.py
@@ -1369,21 +1369,101 @@ def test_grad_passes_match_unrolled_reference(mode, norm, n_grad, n_loops):
         assert any(not torch.allclose(g[n], g1[n]) for n in fb + ["blocks.1.mlp.w12.weight"])
 
 
+LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
+
+
+@pytest.fixture(scope="module")
+def legacy_lightningdit(tmp_path_factory):
+    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
+    import importlib
+    import shutil
+    import subprocess
+    import sys
+    try:
+        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
+                             text=True, check=True).stdout
+    except Exception:
+        pytest.skip(f"git revision {LEGACY_REV} not available")
+    root = tmp_path_factory.mktemp("legacy")
+    shutil.copytree("models", root / "legacy_models")
+    (root / "legacy_models" / "lightningdit.py").write_text(src)
+    sys.path.insert(0, str(root))
+    try:
+        mod = importlib.import_module("legacy_models.lightningdit")
+    finally:
+        sys.path.pop(0)
+    assert "loop_grad_passes" not in src
+    return mod
+
+
+def _count_heads(m):
+    calls = []
+    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
+    return calls
+
+
 @pytest.mark.parametrize("mode,norm", FB_MODES)
 @pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
-def test_grad_passes_one_is_bit_identical_to_default(mode, norm, n_loops):
-    m_def = _looped_n(mode, norm)                                    # ctor default
-    m1 = _looped_n(mode, norm, 1)
-    m1.load_state_dict(m_def.state_dict())
+@pytest.mark.parametrize("explicit", [False, True])
+def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
+    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
+    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
+    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
+    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
+    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
+    old.load_state_dict(new.state_dict(), strict=True)
+    heads = {"new": _count_heads(new), "old": _count_heads(old)}
     x, t, r, z = _inputs_t()
-    for amp in (False, True):
+    x2, t2, r2, z2 = _inputs_t(seed=9)
+    names = [n for n, _ in new.named_parameters()]
+
+    def run(m, amp, rp, pre):
         ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
+        rng0 = torch.get_rng_state()
         with ctx:
-            o_def, o1 = m_def(x, t, r, z, n_loops=n_loops), m1(x, t, r, z, n_loops=n_loops)
-        assert torch.equal(o_def, o1)
-        gd, g1 = _all_grads(m_def, o_def), _all_grads(m1, o1)
-        for n in gd:
-            assert (gd[n] is None) == (g1[n] is None) and (gd[n] is None or torch.equal(gd[n], g1[n])), n
+            if pre:
+                with torch.no_grad():
+                    m(x2, t2, r2, z2, n_loops=3)
+            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
+        out = res[0] if rp else res
+        assert torch.equal(torch.get_rng_state(), rng0)
+        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
+                                                allow_unused=True)))
+        return out, (res[1] if rp else None), g
+
+    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
+                         (True, False, True)]:
+        for k in heads:
+            heads[k].clear()
+        o_new, p_new, g_new = run(new, amp, rp, pre)
+        o_old, p_old, g_old = run(old, amp, rp, pre)
+        assert torch.equal(o_new, o_old), (amp, rp, pre)
+        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
+        if rp:
+            for key in ("hidden", "outputs"):
+                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
+        for n in names:
+            a, b = g_new[n], g_old[n]
+            assert (a is None) == (b is None), (amp, rp, pre, n)
+            if a is not None:
+                assert torch.equal(a, b), (amp, rp, pre, n)
+
+
+def test_loop_grad_passes_rejects_bool():
+    T = _train_mod()
+    for b in (True, False):
+        with pytest.raises(AssertionError):
+            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
+        with pytest.raises(ValueError, match="loop_grad_passes"):
+            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
+    for bad in (0, -2, 2.0, "some", None):
+        with pytest.raises(ValueError):
+            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
+    with pytest.raises(ValueError):
+        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
+    for ok in (1, 2, 7, "all"):
+        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
+    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
 
 
 @pytest.mark.parametrize("mode,norm", FB_MODES)
@@ -1589,3 +1669,33 @@ def test_bp2_config():
     assert T.LOOPED_DEFAULTS["loop_grad_passes"] == 1
     for k in set(base) - {"train_batch_size", "gradient_accumulation_steps", "output_dir"}:
         assert cfg[k] == base[k], k
+
+
+# ---------------- BP-01: return_passes diagnostics must not break gradients (eager bf16) ----------------
+
+@pytest.mark.parametrize("mode,norm", FB_MODES)
+@pytest.mark.parametrize("n_grad", [1, 2, "all"])
+@pytest.mark.parametrize("n_loops", [2, 3, 4])
+def test_return_passes_keeps_gradients_bf16(mode, norm, n_grad, n_loops):
+    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
+    and feedback parameter a finite non-zero gradient equal to the same call without return_passes."""
+    m = _looped_n(mode, norm, n_grad)
+    x, t, r, z = _inputs_t()
+    names = [n for n, _ in m.named_parameters()]
+    grads = {}
+    for rp in (False, True):
+        with _bf16():
+            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
+        out = res[0] if rp else res
+        grads[rp] = _grads(out.float().square().mean(), m, names)
+        if rp:
+            assert len(res[1]["outputs"]) == n_loops and all(not v.requires_grad for v in res[1]["outputs"])
+    heads = [n for n in names if n.startswith("final_layer.")]
+    must = heads + PREFIX + CORE + [n for n in names if n.startswith(("loop_fuse.", "loop_embed."))]
+    for n in must:
+        assert grad_ok(grads[True][n]), n
+    for n in names:
+        a, b = grads[False][n], grads[True][n]
+        assert (a is None) == (b is None), n
+        if a is not None:
+            assert torch.equal(a, b), n
diff --git a/train_vosr_distill.py b/train_vosr_distill.py
index 067f008..7d138ec 100644
--- a/train_vosr_distill.py
+++ b/train_vosr_distill.py
@@ -406,6 +406,11 @@ def check_loop_config(args):
         raise ValueError(f"need 1 <= loop_min_depth ({args.loop_min_depth}) <= loop_max_depth ({args.loop_max_depth})")
     if args.loop_min_depth != 1 and not args.loop:
         raise ValueError("loop_min_depth != 1 requires loop: true")
+    lgp = args.loop_grad_passes
+    if not (lgp == 'all' or (isinstance(lgp, int) and not isinstance(lgp, bool) and lgp >= 1)):
+        raise ValueError(f"loop_grad_passes must be an int >= 1 or 'all', got {lgp!r}")
+    if lgp != 1 and not args.loop:
+        raise ValueError("loop_grad_passes other than 1 requires loop: true")
     if args.train_feedback_only and not args.loop:
         raise ValueError("train_feedback_only requires loop: true")
     if args.train_feedback_only and args.loop_min_depth < 2:

exec
/bin/bash -lc 'rg -n "gradient_checkpoint|use_checkpoint" train_vosr_distill.py configs models | head -80' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
models/qwenimage_vae2d.py:261:    _supports_gradient_checkpointing = False
models/lightningdit.py:359:        use_checkpoint=False,
models/lightningdit.py:379:        self.use_checkpoint = use_checkpoint
models/lightningdit.py:595:        use_checkpoint = self.use_checkpoint
models/lightningdit.py:615:                    if use_checkpoint:

exec
/bin/bash -lc "env CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py -k 'return_passes_keeps_gradients_bf16 or grad_passes_one_matches_legacy_implementation or loop_grad_passes_rejects_bool'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 210ms:
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pytest/__main__.py", line 9, in <module>
    raise SystemExit(pytest.console_main())
                     ~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 201, in console_main
    code = main()
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 156, in main
    config = _prepareconfig(args, plugins)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 341, in _prepareconfig
    config = pluginmanager.hook.pytest_cmdline_parse(
        pluginmanager=pluginmanager, args=args
    )
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/helpconfig.py", line 105, in pytest_cmdline_parse
    config = yield
             ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 103, in _multicall
    res = hook_impl.function(*args)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1140, in pytest_cmdline_parse
    self.parse(args)
    ~~~~~~~~~~^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1494, in parse
    self._preparse(args, addopts=addopts)
    ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/config/__init__.py", line 1398, in _preparse
    self.hook.pytest_load_initial_conftests(
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^
        early_config=self, args=args, parser=self._parser
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_hooks.py", line 513, in __call__
    return self._hookexec(self.name, self._hookimpls.copy(), kwargs, firstresult)
           ~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_manager.py", line 120, in _hookexec
    return self._inner_hookexec(hook_name, methods, kwargs, firstresult)
           ~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 139, in _multicall
    raise exception.with_traceback(exception.__traceback__)
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 122, in _multicall
    teardown.throw(exception)  # type: ignore[union-attr]
    ~~~~~~~~~~~~~~^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/warnings.py", line 151, in pytest_load_initial_conftests
    return (yield)
            ^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/pluggy/_callers.py", line 98, in _multicall
    next(function_gen)  # first yield
    ~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 151, in pytest_load_initial_conftests
    capman.start_global_capturing()
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 753, in start_global_capturing
    self._global_capturing = _get_multicapture(self._method)
                             ~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 694, in _get_multicapture
    return MultiCapture(in_=FDCapture(0), out=FDCapture(1), err=FDCapture(2))
                                              ~~~~~~~~~^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/site-packages/_pytest/capture.py", line 473, in __init__
    TemporaryFile(buffering=0),
    ~~~~~~~~~~~~~^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 631, in TemporaryFile
    prefix, suffix, dir, output_type = _sanitize_params(prefix, suffix, dir)
                                       ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 126, in _sanitize_params
    dir = gettempdir()
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 315, in gettempdir
    return _os.fsdecode(_gettempdir())
                        ~~~~~~~~~~~^^
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 308, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/home/cvlab20/anaconda3/lib/python3.13/tempfile.py", line 223, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
                            "No usable temporary directory found in %s" %
                            dirlist)
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc "env CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python -m pytest -q -p no:cacheprovider tests/test_looped.py -k 'return_passes_keeps_gradients_bf16 or grad_passes_one_matches_legacy_implementation or loop_grad_passes_rejects_bool'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
codex
The focused suite is now running against the exact target files (they match `HEAD=234ad87` with no relevant working-tree differences). The initial sandbox attempt failed only because pytest could not create a temporary file; the approved rerun is active.
 exited 2 in 4491ms:

==================================== ERRORS ====================================
____________________ ERROR collecting tests/test_looped.py _____________________
ImportError while importing test module '/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py'.
Hint: make sure your test modules/packages have valid Python names.
Traceback:
/home/cvlab20/anaconda3/lib/python3.13/importlib/__init__.py:88: in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
tests/test_looped.py:13: in <module>
    from models.lightningdit import LightningDiT
models/lightningdit.py:24: in <module>
    from .rmsnorm import RMSNorm
models/rmsnorm.py:8: in <module>
    import fairscale.nn.model_parallel.initialize as fs_init
E   ModuleNotFoundError: No module named 'fairscale'
=============================== warnings summary ===============================
../../../../../home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63
  /home/cvlab20/anaconda3/lib/python3.13/site-packages/torch/cuda/__init__.py:63: FutureWarning: The pynvml package is deprecated. Please install nvidia-ml-py instead. If you did not install pynvml directly, please report this to the maintainers of the package that installed pynvml for you.
    import pynvml  # type: ignore[import]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
ERROR tests/test_looped.py
!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!
1 warning, 1 error in 3.30s

exec
/bin/bash -lc 'rg -n "pytest|python.*test_looped|conda|fairscale" project/reviews/gate2_bptt_r1_out.md | tail -80' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
4698:/home/cvlab20/anaconda3/envs/gr00t_n17
4699:/home/cvlab20/anaconda3/envs/hb_ar
4700:/home/cvlab20/anaconda3/envs/je_cosmos
4701:/home/cvlab20/anaconda3/envs/je_leisaac
4702:/home/cvlab20/anaconda3/envs/kubric
4703:/home/cvlab20/anaconda3/envs/lagernvs
4704:/home/cvlab20/anaconda3/envs/lagernvs_eb
4705:/home/cvlab20/anaconda3/envs/mgld-vsr
4706:/home/cvlab20/anaconda3/envs/movies_eb
4707:/home/cvlab20/anaconda3/envs/mvgenmaster_yeji
4708:/home/cvlab20/anaconda3/envs/mvr
4709:/home/cvlab20/anaconda3/envs/neoverse_eb
4710:/home/cvlab20/anaconda3/envs/nopo4d_eb
4711:/home/cvlab20/anaconda3/envs/pho_cosmos
4712:/home/cvlab20/anaconda3/envs/pho_dit4sr
4713:/home/cvlab20/anaconda3/envs/pho_fmri_eeg
4714:/home/cvlab20/anaconda3/envs/pho_mvr
4715:/home/cvlab20/anaconda3/envs/pho_robocasa
4716:/home/cvlab20/anaconda3/envs/pho_tair
4717:/home/cvlab20/anaconda3/envs/pho_unit
4718:/home/cvlab20/anaconda3/envs/rae
4719:/home/cvlab20/anaconda3/envs/re10k
4720:/home/cvlab20/anaconda3/envs/reflex
4721:/home/cvlab20/anaconda3/envs/robocasa_bench
4722:/home/cvlab20/anaconda3/envs/robotwin_bench
4723:/home/cvlab20/anaconda3/envs/robust_vggt
4724:/home/cvlab20/anaconda3/envs/self_forcing
4725:/home/cvlab20/anaconda3/envs/som
4726:/home/cvlab20/anaconda3/envs/sonjooho
4727:/home/cvlab20/anaconda3/envs/synth_distractor_bproc
4728:/home/cvlab20/anaconda3/envs/trackcraft3r
4729:/home/cvlab20/anaconda3/envs/vbench
4730:/home/cvlab20/anaconda3/envs/vggt
4731:/home/cvlab20/anaconda3/envs/vggt4d
4732:/home/cvlab20/anaconda3/envs/vggt_yeji
4733:/home/cvlab20/anaconda3/envs/vggt_yeji_facescape
4734:/home/cvlab20/anaconda3/envs/videophy
4735:/home/cvlab20/anaconda3/envs/vidqual
4736:/home/cvlab20/anaconda3/envs/waft
4867:tests/test_looped.py:120:@pytest.mark.parametrize("use_checkpoint", [False, True])
5217:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'grad_passes and not torch_compile' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5249:   568	    with pytest.raises(AssertionError):
5251:   570	    with pytest.raises(AssertionError):
5255:   574	@pytest.mark.parametrize("mode", ["hq", "both"])
5256:   575	@pytest.mark.parametrize("flexible", [False, True])
5267:   586	@pytest.mark.parametrize("flexible", [False, True])
5355:   674	@pytest.mark.parametrize("norm", ["none", "rms"])
5376:   695	        pytest.skip("git HEAD not available")
5408:   727	            with pytest.raises(ValueError):
5410:   729	        with pytest.raises(ValueError):
5424:   892	        pytest.skip("no C++ compiler for the inductor CPU backend")
5493:   961	@pytest.mark.parametrize("mode,norm", MODES)
5494:   962	@pytest.mark.parametrize("n_loops", [2, 3, 4])
5500:   968	@pytest.mark.parametrize("mode,norm", MODES)
5501:   969	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
5502:   970	@pytest.mark.parametrize("pre", [None, 1, 3])
5543:  1011	        pytest.skip("git HEAD not available")
5603:  1071	        pytest.skip("no C++ compiler for the inductor CPU backend")
5654:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest --collect-only -q tests/test_looped.py -k 'grad_passes_match_unrolled_reference or grad_passes_bf16_match_uncached_autocast or grad_passes_bf16_extra_pass_contribution_kept or grad_passes_two_call_is_self_contained or bp2_config'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5749:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-2-hidden-rms]' 'tests/test_looped.py::test_grad_passes_match_unrolled_reference[4-all-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-2-hq-none]' 'tests/test_looped.py::test_grad_passes_bf16_match_uncached_autocast[4-all-hidden-rms]' 'tests/test_looped.py::test_grad_passes_two_call_is_self_contained[3-4-both-none]' 'tests/test_looped.py::test_grad_passes_bf16_extra_pass_contribution_kept[4-hq-none]' tests/test_looped.py::test_bp2_config --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5754:project/reviews/gate2_feedback_r3_out.md:2725:   887	        pytest.skip("no C++ compiler for the inductor CPU backend")
5758:project/reviews/gate2_feedback_r3_out.md:2904:  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
5834:project/reviews/gate2_feedback_r3_out.md:4973:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'set_c_each_term_trains_every_module or gradient_call_is_self_contained or unlooped_control_set_c_matches_upstream_head' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5835:project/reviews/gate2_feedback_r3_out.md:5289:/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'autocast_gradients_with_torch_compile_cpu or set_c_isolated_terms_with_torch_compile_cpu' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5852:project/reviews/gate2_feedback_r3_out.md:5867:/bin/bash -lc "CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'zero_fuse_equivalence or feedback_zero_init_equivalence or default_hidden_mode_matches_previous_algorithm or default_model_bit_identical_to_upstream_head or sampler_deterministic_uniform_and_isolated' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
5856:project/reviews/gate2_feedback_r3_out.md:6088:  1066	        pytest.skip("no C++ compiler for the inductor CPU backend")
5965:-    assert M.masked_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)
5966:+    assert M.weighted_correction_stats(tgt, est, mask)['G'][0][0] == pytest.approx(full['G'][0][0], rel=1e-12)
5982:+        assert st['r'][0][0] == pytest.approx((sdd / see) ** 0.5, rel=1e-12)
5983:+        assert st['a'][0][0] == pytest.approx(sed / (see * sdd) ** 0.5, rel=1e-12)
5984:+        assert st['G'][0][0] == pytest.approx((see - s_next) / see, rel=1e-12)
6001:+            with pytest.raises(RuntimeError):
6003:+        with pytest.raises(RuntimeError, match='sampled output'):
6038:+    with pytest.raises(SystemExit):
6051:+        with pytest.raises(SystemExit, match='annotations_sha256'):
6066:     with pytest.raises(SystemExit, match="'diagnostics'"):
6095:+        with pytest.raises(ValueError, match='no known source form'):
6126:     assert r['mean'] == pytest.approx(2.0) and r['n_units'] == 3 and r['n_clusters'] == 2 and r['n_seeds'] == 2
6128:     assert get[('L: 1->2 passes', 'satext_lv1', 'lpips')]['mean'] == pytest.approx(0.1)  # oriented
6138: @pytest.mark.parametrize('break_how', ['color_fix', 'rows', 'pairs', 'seed'])

exec
/bin/bash -lc 'git status --short -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc 'ls -1 /home/cvlab20/anaconda3/envs 2>/dev/null; ls -1 /mnt/sde/hyunbin 2>/dev/null | head -40; command -v conda || true' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
4dgt_eb
NEF
TESTR_tair
VideoReward
abcnet_tair
ai504
anyflow_sf
c4g_eb
cl_BCI
cl_easi3r
cl_multinerf
cl_mvinpainter
cl_restormer
cl_spotless
cl_vgtw
cotracker3
cvr-eval
cvr-gen
da3
depthcues
desplat
dynpose_v2d
etc
fmri_py311
gam-libero
gard-dfrecon
gaussian_splatting
gr00t_n17
hb_ar
je_cosmos
je_leisaac
kubric
lagernvs
lagernvs_eb
mgld-vsr
movies_eb
mvgenmaster_yeji
mvr
neoverse_eb
nopo4d_eb
pho_cosmos
pho_dit4sr
pho_fmri_eeg
pho_mvr
pho_robocasa
pho_tair
pho_unit
rae
re10k
reflex
robocasa_bench
robotwin_bench
robust_vggt
self_forcing
som
sonjooho
synth_distractor_bproc
trackcraft3r
vbench
vggt
vggt4d
vggt_yeji
vggt_yeji_facescape
videophy
vidqual
waft
AR
LoopedVOSR
Multi-Frame-Prediction
ProxyVerse-15K
Wan_Acceleration_runs
code_as_pixels
lipforcing
lipforcing_review.tar.gz
spec_video_backup
spec_video_deliverables
spec_video_eval
/home/cvlab20/anaconda3/bin/conda

exec
/bin/bash -lc "env TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider tests/test_looped.py -k 'return_passes_keeps_gradients_bf16 or grad_passes_one_matches_legacy_implementation or loop_grad_passes_rejects_bool'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '430,620p;1088,1245p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "sed -n '5120,5290p' project/reviews/gate2_bptt_r1_out.md" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 15ms:
   312	    def __init__(self, hidden_size, patch_size, out_channels, use_rmsnorm=False):
   313	        super().__init__()
   314	        if not use_rmsnorm:
   315	            self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
   316	        else:
   317	            self.norm_final = RMSNorm(hidden_size)
   318	        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
   319	        self.adaLN_modulation = nn.Sequential(
   320	            nn.SiLU(),
   321	            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
   322	        )
   323	    @torch.compile
   324	    def forward(self, x, c):
   325	        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
   326	        x = modulate(self.norm_final(x), shift, scale)
   327	        x = self.linear(x)
   328	        return x
   329	
   330	
   331	def _detach(z):
   332	    return z.detach() if torch.is_tensor(z) else z
   333	
   334	
   335	def _autocast_active():
   336	    return torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu')
   337	
   338	
   339	class LightningDiT(nn.Module):
   340	    """
   575	        return f
   576	
   577	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   578	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   579	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   580	        last pass (and, without gradient, on earlier passes when the feedback or return_passes needs it).
   581	        Only the last pass carries gradient; an enclosing no_grad is respected."""
   582	        n_loops = int(n_loops)
   583	        if n_loops < 1:
   584	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   585	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   586	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   587	        use_checkpoint = self.use_checkpoint
   588	        grad_enabled = torch.is_grad_enabled()
   589	        hidden, outputs = [], []
   590	        h = u_prev = None
   591	        for k in range(n_loops):
   592	            last = (k == n_loops - 1)
   593	            # Non-last passes see detached inputs: numerically identical, and they then hit the same
   594	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   595	            xa, ca, za = (x0, c0, z) if last else (x0.detach(), c0.detach(), _detach(z))
   596	            if last and k > 0 and grad_enabled and _autocast_active():
   597	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   598	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   599	                # reusing them here would cut those weights out of backward. Re-cast for the last pass.
   600	                torch.clear_autocast_cache()
   601	            with torch.set_grad_enabled(grad_enabled and last):
   602	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   603	                for block in self.blocks:
   604	                    if use_checkpoint:
   605	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   606	                    else:
   607	                        x = block(x, ca, za, feat_rope)
   608	                h = x
   609	                if last:
   610	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   611	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   612	                elif self.loop_embed is not None or return_passes:
   613	                    with torch.no_grad():
   614	                        u_prev = self.unpatchify(self.final_layer(h, c.detach())).detach()
   615	                if return_passes:
   616	                    hidden.append(h.detach())
   617	                    outputs.append(out.detach() if last else u_prev)
   618	        if return_passes:
   619	            return out, {"hidden": hidden, "outputs": outputs}
   620	        return out
   621	    
   622	    def _get_dynamic_rope(self, hw_seq_len, device, dtype):
   623	        """
   624	        Dynamically generate RoPE for variable-size inputs.
   625	
   626	        Args:
   627	            hw_seq_len: patch grid side length (H // patch_size)
   628	            device: target device
   629	            dtype: target dtype
   630	        Returns:
   631	            A temporary RoPE forward callable.
   632	        """
   633	        if not self.use_rope:
   634	            return None
   635	
   636	        half_head_dim = self.hidden_size // self.num_heads // 2
   637	        pt_seq_len = self.x_embedder.img_size[0] // self.patch_size
   638	
   639	        from einops import repeat
   640	        theta = 10000

exec
/bin/bash -lc "TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q tests/test_looped.py -k 'grad_passes and not torch_compile' --disable-warnings" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '540,730p'; git show 1f8aea1:tests/test_looped.py | nl -ba | sed -n '880,1110p'; git diff --check 1f8aea1"'^ 1f8aea1' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 2 in 0ms:
   540	def _models_fb(mode, seed=0):
   541	    m0, _ = _models(seed)
   542	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   543	    msg = m.load_state_dict(m0.state_dict(), strict=False)
   544	    return m0, m, msg
   545	
   546	
   547	def _inputs_t(B=3, seed=2):
   548	    x, _, _, z = _inputs(B=B, seed=seed)
   549	    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
   550	    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
   551	    return x, t, r, z
   552	
   553	
   554	def test_feedback_modules_and_keys_per_mode():
   555	    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
   556	              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
   557	              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
   558	    for mode, keys in expect.items():
   559	        m0, m, msg = _models_fb(mode)
   560	        assert set(m.state_dict()) - set(m0.state_dict()) == keys
   561	        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
   562	        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
   563	        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
   564	    # default ctor == 'hidden'; non-looped model has no feedback modules
   565	    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
   566	    plain = LightningDiT(**KW)
   567	    assert plain.loop_fuse is None and plain.loop_embed is None
   568	    with pytest.raises(AssertionError):
   569	        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
   570	    with pytest.raises(AssertionError):
   571	        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
   572	
   573	
   574	@pytest.mark.parametrize("mode", ["hq", "both"])
   575	@pytest.mark.parametrize("flexible", [False, True])
   576	def test_feedback_zero_init_equivalence(mode, flexible):
   577	    m0, m, _ = _models_fb(mode)
   578	    x, t, r, z = _inputs_t()
   579	    with torch.no_grad():
   580	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   581	        f = m.forward_flexible if flexible else m
   582	        for n in (1, 2, 3, 4):
   583	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   584	
   585	
   586	@pytest.mark.parametrize("flexible", [False, True])
   587	def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
   588	    m0, m, _ = _models_fb("hq")
   589	    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
   590	    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
   591	    x, t, r, z = _inputs_t()
   592	    with torch.no_grad():
   593	        f = m.forward_flexible if flexible else m
   594	        ref = m0(x, t, r, z)
   595	        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
   596	        for n in (2, 3):
   597	            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
   598	
   599	
   600	def test_hq_fed_back_tensor_is_clean_latent_estimate():
   601	    _, m, _ = _models_fb("both")
   602	    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
   603	        nn.init.normal_(p, std=0.05)
   604	    seen = []
   605	    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
   606	    x, t, r, z = _inputs_t()
   607	    with torch.no_grad():
   608	        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   609	    assert len(seen) == 2                                # passes 2 and 3

 succeeded in 24ms:
   430	    sch = get_scheduler("constant_with_warmup", optimizer=opt, num_warmup_steps=0, num_training_steps=10)
   431	    sch.step()
   432	    assert sch.get_last_lr() == pytest.approx([2e-5, 2e-6])
   433	    m0, _ = _models()
   434	    with pytest.raises(AssertionError):
   435	        optimizer_params(m0, 2e-5, 0.1)
   436	
   437	
   438	# ---------------- review round 1: strict_init, resume guard/event, reduced step log ----------------
   439	
   440	def _train_mod():
   441	    import train_vosr_distill
   442	    return train_vosr_distill
   443	
   444	
   445	def test_strict_init_both_ways():
   446	    T = _train_mod()
   447	    rope = ["feat_rope.freqs_cos", "feat_rope.freqs_sin"]
   448	    fuse = ["loop_fuse.weight", "loop_fuse.bias"]
   449	    T.check_strict_init(rope + fuse, [], [], loop=True)          # looped: exactly loop_fuse.* missing
   450	    T.check_strict_init(rope, [], [], loop=False)                # control: nothing missing
   451	    rembed = ["r_embedder.mlp.0.weight", "r_embedder.mlp.0.bias", "r_embedder.mlp.2.weight", "r_embedder.mlp.2.bias"]
   452	    for missing, unexpected, skipped, loop in [
   453	            (rope, [], [], True),                    # looped but loop_fuse came from the checkpoint
   454	            (rope + fuse, [], [], False),            # control missing loop_fuse
   455	            (rope + rembed, [], [], False),          # upstream config: ms weights into the student
   456	            (rope + fuse + rembed, [], [], True),
   457	            (rope, ["x"], [], False), (rope, [], ["teacher_only.w"], False)]:
   458	        with pytest.raises(ValueError):
   459	            T.check_strict_init(missing, unexpected, skipped, loop)
   460	    # default (strict_init false) is upstream's permissive load: the check is not called at all
   461	    assert T.LOOPED_DEFAULTS["strict_init"] is False
   462	
   463	
   464	def test_strict_init_against_real_state_dicts():
   465	    T = _train_mod()
   466	    m0, _ = _models()
   467	    sd = m0.state_dict()
   468	    for loop in (False, True):
   469	        target = LightningDiT(**KW, loop_fuse=loop)
   470	        msg = target.load_state_dict({k: v for k, v in sd.items() if "rope" not in k}, strict=False)
   471	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], loop)
   472	
   473	
   474	def test_resume_guard():
   475	    T = _train_mod()
   476	    ns = SimpleNamespace
   477	    T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=None))           # our configs: auto-resume
   478	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt="x/ckpt"))      # upstream behaviour untouched
   479	    T.check_resume_ckpt(ns(strict_init=False, resume_ckpt=""))
   480	    for v in ("", "/some/checkpoint-00002500"):
   481	        with pytest.raises(ValueError, match="rerun the identical command"):
   482	            T.check_resume_ckpt(ns(strict_init=True, resume_ckpt=v))
   483	
   484	
   485	def test_resume_event_record():
   486	    import json
   487	    T = _train_mod()
   488	    args = SimpleNamespace(train_batch_size=32, gradient_accumulation_steps=1)
   489	    rec = T.resume_event(2500, "/r/checkpoints/checkpoint-00002500", 4, 8, args)
   490	    json.dumps(rec)
   491	    assert rec["resumed_from_step"] == 2500 and rec["num_processes"] == 4 and rec["local_batch_size"] == 8
   492	    assert rec["global_batch_per_optimizer_step"] == 32 and rec["train_batch_size"] == 32
   493	    assert "unix_time" in rec and rec["resume_path"].endswith("checkpoint-00002500")
   494	
   495	
   496	def test_step_log_terms_single_process():
   497	    T = _train_mod()
   498	    terms = [{"loss": torch.tensor(1.0, requires_grad=True) * 1, "v_loss": torch.tensor(0.5)},
   499	             {"loss": torch.tensor(3.0), "v_loss": torch.tensor(1.5)}]
   500	    st = (torch.get_rng_state(), random.getstate())
   501	    out = T.step_log_terms(terms, lambda t: t.clone())
   502	    assert out == {"loss": 2.0, "v_loss": 1.0}
   503	    assert torch.equal(torch.get_rng_state(), st[0]) and random.getstate() == st[1]
   504	
   505	
   506	def _reduce_worker(rank, world, port, q):
   507	    import os
   508	    import torch.distributed as dist
   509	    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
   510	    dist.init_process_group("gloo", rank=rank, world_size=world)
   511	    try:
   512	        T = _train_mod()
   513	        # rank r, two accumulation micro-batches: loss = r + {0, 2} -> local mean r + 1
   514	        terms = [{"loss": torch.tensor(float(rank)), "u": torch.tensor(10.0 * rank)},
   515	                 {"loss": torch.tensor(float(rank) + 2), "u": torch.tensor(10.0 * rank)}]
   516	
   517	        def reduce_mean(t):
   518	            t = t.clone()
   519	            dist.all_reduce(t)
   520	            return t / world
   521	        q.put((rank, T.step_log_terms(terms, reduce_mean)))
   522	    finally:
   523	        dist.destroy_process_group()
   524	
   525	
   526	def test_step_log_terms_reduced_across_ranks():
   527	    import torch.multiprocessing as mp
   528	    ctx = mp.get_context("spawn")
   529	    q = ctx.Queue()
   530	    procs = [ctx.Process(target=_reduce_worker, args=(r, 2, 29513, q)) for r in range(2)]
   531	    [p.start() for p in procs]
   532	    [p.join(180) for p in procs]
   533	    res = dict(q.get(timeout=10) for _ in procs)
   534	    # global mean of local means: ((0+1) + (1+1)) / 2 = 1.5 ; u: (0 + 10) / 2 = 5
   535	    assert res[0] == res[1] == {"loss": 1.5, "u": 5.0}
   536	
   537	
   538	# ---------------- loop_feedback: 'hidden' (default) / 'hq' / 'both' ----------------
   539	
   540	def _models_fb(mode, seed=0):
   541	    m0, _ = _models(seed)
   542	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   543	    msg = m.load_state_dict(m0.state_dict(), strict=False)
   544	    return m0, m, msg
   545	
   546	
   547	def _inputs_t(B=3, seed=2):
   548	    x, _, _, z = _inputs(B=B, seed=seed)
   549	    t = torch.tensor([1.0, 0.6, 0.25])[:B]          # different t per sample
   550	    r = torch.tensor([0.0, 0.3, 0.25])[:B]          # incl. r > 0 and r == t
   551	    return x, t, r, z
   552	
   553	
   554	def test_feedback_modules_and_keys_per_mode():
   555	    expect = {"hidden": {"loop_fuse.weight", "loop_fuse.bias"},
   556	              "hq": {"loop_embed.proj.weight", "loop_embed.proj.bias"},
   557	              "both": {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}}
   558	    for mode, keys in expect.items():
   559	        m0, m, msg = _models_fb(mode)
   560	        assert set(m.state_dict()) - set(m0.state_dict()) == keys
   561	        assert set(msg.missing_keys) == keys and not msg.unexpected_keys
   562	        assert all(torch.count_nonzero(m.get_parameter(k)) == 0 for k in keys)
   563	        assert (m.loop_fuse is None) == (mode == "hq") and (m.loop_embed is None) == (mode == "hidden")
   564	    # default ctor == 'hidden'; non-looped model has no feedback modules
   565	    assert set(LightningDiT(**KW, loop_fuse=True).state_dict()) == set(_models_fb("hidden")[1].state_dict())
   566	    plain = LightningDiT(**KW)
   567	    assert plain.loop_fuse is None and plain.loop_embed is None
   568	    with pytest.raises(AssertionError):
   569	        LightningDiT(**KW, loop_feedback="hq")       # feedback mode without looping
   570	    with pytest.raises(AssertionError):
   571	        LightningDiT(**KW, loop_fuse=True, loop_feedback="pixels")
   572	
   573	
   574	@pytest.mark.parametrize("mode", ["hq", "both"])
   575	@pytest.mark.parametrize("flexible", [False, True])
   576	def test_feedback_zero_init_equivalence(mode, flexible):
   577	    m0, m, _ = _models_fb(mode)
   578	    x, t, r, z = _inputs_t()
   579	    with torch.no_grad():
   580	        ref = (m0.forward_flexible if flexible else m0)(x, t, r, z)
   581	        f = m.forward_flexible if flexible else m
   582	        for n in (1, 2, 3, 4):
   583	            assert torch.equal(f(x, t, r, z, n_loops=n), ref)
   584	
   585	
   586	@pytest.mark.parametrize("flexible", [False, True])
   587	def test_hq_nonzero_embed_changes_output_only_for_two_or_more_loops(flexible):
   588	    m0, m, _ = _models_fb("hq")
   589	    nn.init.normal_(m.loop_embed.proj.weight, std=0.1)
   590	    nn.init.normal_(m.loop_embed.proj.bias, std=0.1)
   591	    x, t, r, z = _inputs_t()
   592	    with torch.no_grad():
   593	        f = m.forward_flexible if flexible else m
   594	        ref = m0(x, t, r, z)
   595	        assert torch.equal(f(x, t, r, z, n_loops=1), ref)
   596	        for n in (2, 3):
   597	            assert (f(x, t, r, z, n_loops=n) - ref).abs().max() > 1e-4
   598	
   599	
   600	def test_hq_fed_back_tensor_is_clean_latent_estimate():
   601	    _, m, _ = _models_fb("both")
   602	    for p in (m.loop_embed.proj.weight, m.loop_fuse.weight):
   603	        nn.init.normal_(p, std=0.05)
   604	    seen = []
   605	    m.loop_embed.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0].detach().clone()))
   606	    x, t, r, z = _inputs_t()
   607	    with torch.no_grad():
   608	        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   609	    assert len(seen) == 2                                # passes 2 and 3
   610	    z_t = x[:, -4:]
   611	    for k in (0, 1):
   612	        expected = z_t - t.view(-1, 1, 1, 1) * passes["outputs"][k]
   613	        torch.testing.assert_close(seen[k], expected, rtol=0, atol=1e-6)
   614	
   615	
   616	def test_feedback_gradient_only_through_last_pass():
   617	    _, m, _ = _models_fb("both")
   618	    for p in (m.loop_embed.proj.weight, m.loop_embed.proj.bias, m.loop_fuse.weight):
   619	        nn.init.normal_(p, std=0.05)
   620	    seen = _record_block_grad_mode(m)
  1088	    (out.square().mean() * float("nan")).backward()
  1089	    g = m.x_embedder.proj.weight.grad
  1090	    assert g is not None and not bool(g.abs().sum() == 0) and not grad_ok(g)
  1091	
  1092	
  1093	# ---------------- T2: feedback-only training on a frozen backbone ----------------
  1094	
  1095	def test_sample_n_loops_min_depth():
  1096	    base = [sample_n_loops(42, s, 4) for s in range(2000)]
  1097	    # default unchanged: same as min_depth=1 and as the original formula integers(1, max + 1)
  1098	    assert base == [sample_n_loops(42, s, 4, 1) for s in range(2000)]
  1099	    assert base == [int(np.random.default_rng([42, s]).integers(1, 5)) for s in range(2000)]
  1100	    m2 = [sample_n_loops(42, s, 4, 2) for s in range(2000)]
  1101	    assert m2 == [sample_n_loops(42, s, 4, 2) for s in range(2000)] and set(m2) == {2, 3, 4}
  1102	    counts = np.bincount(m2, minlength=5)[2:]
  1103	    assert np.all(np.abs(counts / len(m2) - 1 / 3) < 0.04), counts
  1104	    assert all(sample_n_loops(7, s, 3, 3) == 3 for s in range(20))
  1105	
  1106	
  1107	def _cfg(**kw):
  1108	    T = _train_mod()
  1109	    d = dict(T.LOOPED_DEFAULTS)
  1110	    d.update(pretrained_ckpt="preset/x.safetensors")
  1111	    d.update(kw)
  1112	    return SimpleNamespace(**d)
  1113	
  1114	
  1115	def test_check_loop_config_fails_loudly():
  1116	    T = _train_mod()
  1117	    for ok in (_cfg(), _cfg(loop=True), _cfg(loop=True, loop_min_depth=2),
  1118	               _cfg(loop=True, train_feedback_only=True, loop_min_depth=2),
  1119	               _cfg(loop=True, train_feedback_only=True, loop_min_depth=4)):
  1120	        T.check_loop_config(ok)
  1121	    for bad in (_cfg(loop=True, train_feedback_only=True),                       # min depth 1
  1122	                _cfg(loop=False, train_feedback_only=True, loop_min_depth=2),    # not looped
  1123	                _cfg(loop=True, loop_min_depth=5),                               # min > max
  1124	                _cfg(loop=True, loop_min_depth=0),
  1125	                _cfg(loop=False, loop_min_depth=2),
  1126	                _cfg(loop=True, pretrained_ckpt=T.PRETRAINED_PLACEHOLDER)):
  1127	        with pytest.raises(ValueError):
  1128	            T.check_loop_config(bad)
  1129	
  1130	
  1131	def _frozen_setup(mode, norm="none", lr_mult=1.0):
  1132	    """Looped student initialised from an un-looped 'control', frozen except the feedback modules,
  1133	    with the optimizer and EMA exactly as train_vosr_distill.main builds them."""
  1134	    import copy
  1135	    T = _train_mod()
  1136	    m0, _ = _models()
  1137	    m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
  1138	    msg = m.load_state_dict(m0.state_dict(), strict=False)
  1139	    T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
  1140	    T.freeze_all_but_feedback(m)
  1141	    opt = torch.optim.AdamW(T.optimizer_params(m, 1e-3, lr_mult, feedback_only=True), lr=1e-3,
  1142	                            betas=(0.9, 0.95), weight_decay=1e-2)
  1143	    ema = copy.deepcopy(m)
  1144	    T.requires_grad(ema, False)
  1145	    return T, m, opt, ema
  1146	
  1147	
  1148	def _train_steps(T, m, opt, ema, loss_set, steps=4, amp=True):
  1149	    vosr = _vosr()
  1150	    dec, lpips_fn = _decoder_and_lpips()
  1151	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
  1152	    used = []
  1153	    for step in range(steps):
  1154	        n = sample_n_loops(42, step, 4, 2)
  1155	        used.append(n)
  1156	        g = torch.Generator().manual_seed(step)
  1157	        lq, hq = torch.randn(2, 4, 8, 8, generator=g), torch.randn(2, 4, 8, 8, generator=g)
  1158	        z, gt = [torch.randn(2, 16, 32, generator=g)], torch.rand(2, 3, 16, 16, generator=g) * 2 - 1
  1159	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1160	        with ctx:
  1161	            if loss_set == "A":
  1162	                loss, _ = vosr.loss_recon_onestep(m, lq, z, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n)
  1163	            else:
  1164	                loss, _ = vosr.loss_fm_distill_rcgm_improved(m, lq, hq, z, model_tea=tea, n_loops=n)
  1165	        loss.float().backward()
  1166	        fb_grads = {k: p.grad for k, p in m.named_parameters() if k.startswith(T.FEEDBACK_PREFIXES)}
  1167	        assert all(grad_ok(g_) for g_ in fb_grads.values()), {k: g_ is None for k, g_ in fb_grads.items()}
  1168	        assert all(p.grad is None for k, p in m.named_parameters() if not k.startswith(T.FEEDBACK_PREFIXES))
  1169	        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
  1170	        opt.step()
  1171	        opt.zero_grad(set_to_none=True)
  1172	        T.update_ema(ema, m, 0.9)
  1173	    return used
  1174	
  1175	
  1176	@pytest.mark.parametrize("mode,norm", [("hidden", "rms"), ("hq", "none"), ("both", "none")])
  1177	@pytest.mark.parametrize("loss_set", ["A", "B"])
  1178	def test_train_feedback_only_keeps_backbone_bit_identical(mode, norm, loss_set):
  1179	    T, m, opt, ema = _frozen_setup(mode, norm)
  1180	    fb = lambda k: k.startswith(T.FEEDBACK_PREFIXES)
  1181	    # optimizer holds the feedback parameters only
  1182	    opt_ids = {id(p) for gr in opt.param_groups for p in gr["params"]}
  1183	    assert opt_ids == {id(p) for k, p in m.named_parameters() if fb(k)}
  1184	    raw0 = {k: v.clone() for k, v in m.state_dict().items()}
  1185	    ema0 = {k: v.clone() for k, v in ema.state_dict().items()}
  1186	    x, t, r, z = _inputs_t()
  1187	    with torch.no_grad():
  1188	        out1_fp32 = m(x, t, r, z, n_loops=1)
  1189	        with _bf16():
  1190	            out1_bf16 = m(x, t, r, z, n_loops=1)
  1191	    used = _train_steps(T, m, opt, ema, loss_set)
  1192	    assert set(used) <= {2, 3, 4}
  1193	    for name, sd0, sd in (("raw", raw0, m.state_dict()), ("ema", ema0, ema.state_dict())):
  1194	        for k, v in sd.items():
  1195	            if fb(k):
  1196	                assert not torch.equal(v, sd0[k]), (name, k)     # feedback trained
  1197	            else:
  1198	                assert torch.equal(v, sd0[k]), (name, k)         # backbone bit-identical
  1199	    with torch.no_grad():
  1200	        assert torch.equal(m(x, t, r, z, n_loops=1), out1_fp32)
  1201	        with _bf16():
  1202	            assert torch.equal(m(x, t, r, z, n_loops=1), out1_bf16)
  1203	        assert not torch.equal(m(x, t, r, z, n_loops=2), out1_fp32)
  1204	
  1205	
  1206	def test_train_feedback_only_lr_mult_and_requires_grad():
  1207	    T, m, opt, ema = _frozen_setup("both", lr_mult=3.0)
  1208	    assert len(opt.param_groups) == 1 and opt.param_groups[0]["lr"] == pytest.approx(3e-3)
  1209	    assert {k for k, p in m.named_parameters() if p.requires_grad} == \
  1210	        {"loop_fuse.weight", "loop_fuse.bias", "loop_embed.proj.weight", "loop_embed.proj.bias"}
  1211	    with pytest.raises(AssertionError):
  1212	        T.optimizer_params(_models()[0], 1e-3, 1.0, feedback_only=True)   # un-looped model
  1213	
  1214	
  1215	@pytest.mark.parametrize("mode", ["hidden", "hq", "both"])
  1216	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1217	@pytest.mark.parametrize("amp", [False, True])
  1218	def test_frozen_backbone_gradient_reaches_feedback(mode, n_loops, amp):
  1219	    T, m, _, _ = _frozen_setup(mode)
  1220	    x, t, r, z = _inputs_t()
  1221	    ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1222	    with ctx:
  1223	        out = m(x, t, r, z, n_loops=n_loops)
  1224	    out.float().square().mean().backward()
  1225	    for k, p in m.named_parameters():
  1226	        if k.startswith(T.FEEDBACK_PREFIXES):
  1227	            assert grad_ok(p.grad), k
  1228	        else:
  1229	            assert p.grad is None, k
  1230	
  1231	
  1232	def test_frozen_one_pass_step_has_no_trainable_graph():
  1233	    """Why train_feedback_only requires loop_min_depth >= 2: a 1-pass call has nothing to backprop into."""
  1234	    T, m, _, _ = _frozen_setup("hidden")
  1235	    x, t, r, z = _inputs_t()
  1236	    out = m(x, t, r, z, n_loops=1)
  1237	    assert not out.requires_grad
  1238	    with pytest.raises(RuntimeError):
  1239	        out.square().mean().backward()
  1240	
  1241	
  1242	def _ddp_frozen_worker(rank, world, port, q):
  1243	    import os
  1244	    import torch.distributed as dist
  1245	    from torch.nn.parallel import DistributedDataParallel as DDP

 exited 2 in 88540ms:
.....
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!! KeyboardInterrupt !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/linear.py:125: KeyboardInterrupt
(to show a full traceback on KeyboardInterrupt use --full-trace)
5 passed, 284 deselected in 87.63s (0:01:27)

codex
The full parameterized selection would take roughly half an hour on this CPU, so I stopped it after five clean cases and am switching to targeted adversarial cases instead: hidden/BF16 at the vulnerable boundary, HQ/both controls, legacy `N=1`, frozen feedback-only, outer `no_grad`, and checkpointed execution.
exec
/bin/bash -lc "env TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest --collect-only -q -p no:cacheprovider tests/test_looped.py -k 'return_passes_keeps_gradients_bf16 or grad_passes_one_matches_legacy_implementation or loop_grad_passes_rejects_bool'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 4964ms:
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-1-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-1-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-1-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-1-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-2-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-2-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-2-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-2-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-3-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-3-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-3-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-3-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-4-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-4-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-4-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-4-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-1-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-1-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-1-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-1-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-2-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-2-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-2-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-2-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-3-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-3-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-3-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-3-both-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-4-hidden-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-4-hidden-rms]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-4-hq-none]
tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-4-both-none]
tests/test_looped.py::test_loop_grad_passes_rejects_bool
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-1-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-1-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-1-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-1-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-2-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-2-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-2-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-2-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-all-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-all-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-all-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[2-all-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-1-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-1-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-1-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-1-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-2-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-2-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-2-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-2-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-all-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-all-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-all-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-all-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-1-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-1-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-1-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-1-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-both-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-all-hidden-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-all-hidden-rms]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-all-hq-none]
tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-all-both-none]

69/353 tests collected (284 deselected) in 4.13s

exec
/bin/bash -lc "env TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -m pytest -q -p no:cacheprovider 'tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[True-4-hidden-rms]' 'tests/test_looped.py::test_grad_passes_one_matches_legacy_implementation[False-4-hq-none]' tests/test_looped.py::test_loop_grad_passes_rejects_bool 'tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-1-hidden-none]' 'tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-hidden-rms]' 'tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-all-hidden-none]' 'tests/test_looped.py::test_return_passes_keeps_gradients_bf16[4-2-hq-none]' 'tests/test_looped.py::test_return_passes_keeps_gradients_bf16[3-all-both-none]'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 44226ms:
........                                                                 [100%]
=============================== warnings summary ===============================
tests/test_looped.py::test_loop_grad_passes_rejects_bool
  /mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/basicsr/metrics/niqe.py:5: DeprecationWarning: Please import `convolve` from the `scipy.ndimage` namespace; the `scipy.ndimage.filters` namespace is deprecated and will be removed in SciPy 2.0.0.
    from scipy.ndimage.filters import convolve

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
8 passed, 1 warning in 43.08s

exec
/bin/bash -lc "env CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c 'exec(\"\"\"
import sys
import torch
sys.path[:0] = [\"tests\", \".\"]
import test_looped as T
torch.cuda.get_rng_state = lambda *a, **k: None
torch.cuda.set_rng_state = lambda *a, **k: None
FB = [(\"hidden\", \"none\"), (\"hidden\", \"rms\"), (\"hq\", \"none\"), (\"both\", \"none\")]
x, t, r, z = T._inputs_t()
x2, t2, r2, z2 = T._inputs_t(seed=9)

def all_grads(m, out):
    names = [n for n, _ in m.named_parameters()]
    vals = torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names], allow_unused=True)
    return dict(zip(names, vals))

def same(a, b):
    assert a.keys() == b.keys()
    for n in a:
        assert (a[n] is None) == (b[n] is None), n
        if a[n] is not None:
            assert torch.equal(a[n], b[n]), n

# Every mode, N and depth under an enclosing no_grad. Return diagnostics must be inert and detached.
for mode, norm in FB:
    for ng in (1, 2, \"all\"):
        m = T._looped_n(mode, norm, ng)
        with torch.no_grad(), T._bf16():
            for depth in (1, 2, 3, 4):
                a = m(x, t, r, z, n_loops=depth)
                b, p = m(x, t, r, z, n_loops=depth, return_passes=True)
                assert torch.equal(a, b), (mode, norm, ng, depth)
                assert len(p[\"hidden\"]) == len(p[\"outputs\"]) == depth
                assert all(not v.requires_grad for v in p[\"hidden\"] + p[\"outputs\"])

# A prior no-grad use in the same autocast context cannot poison a return_passes gradient call.
for norm in (\"none\", \"rms\"):
    for ng in (2, \"all\"):
        for depth in (3, 4):
            m = T._looped_n(\"hidden\", norm, ng)
            def run(pre):
                with T._bf16():
                    if pre:
                        with torch.no_grad():
                            m(x2, t2, r2, z2, n_loops=4, return_passes=True)
                    out, _ = m(x, t, r, z, n_loops=depth, return_passes=True)
                return out, all_grads(m, out)
            o0, g0 = run(False)
            o1, g1 = run(True)
            assert torch.equal(o0, o1), (norm, ng, depth)
            same(g0, g1)

# Frozen-backbone training: diagnostics cannot create backbone grads or perturb feedback grads.
train = T._train_mod()
for mode, norm in [(\"hidden\", \"rms\"), (\"hq\", \"none\"), (\"both\", \"none\")]:
    for ng in (1, 2, \"all\"):
        for depth in (2, 4):
            m = T._looped_n(mode, norm, ng)
            train.freeze_all_but_feedback(m)
            names = [n for n, p in m.named_parameters() if p.requires_grad]
            got = {}
            for rp in (False, True):
                with T._bf16():
                    res = m(x, t, r, z, n_loops=depth, return_passes=rp)
                out = res[0] if rp else res
                vals = torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names])
                got[rp] = dict(zip(names, vals))
            same(got[False], got[True])
            assert all(T.grad_ok(v) for v in got[True].values()), (mode, ng, depth)
            assert all(p.grad is None for n, p in m.named_parameters() if not p.requires_grad)

# Hidden diagnostic heads have no reverse path from the returned final output.
m = T._looped_n(\"hidden\", \"rms\", \"all\")
seen = []
def capture(mod, inp, out):
    seen.append(out)
    if out.requires_grad:
        out.retain_grad()
h = m.final_layer.register_forward_hook(capture)
with T._bf16():
    out, _ = m(x, t, r, z, n_loops=4, return_passes=True)
h.remove()
out.float().square().mean().backward()
assert len(seen) == 4 and all(v.requires_grad for v in seen)
assert all(v.grad is None for v in seen[:-1])
assert seen[-1].grad is not None

# Reentrant checkpointing still gives identical gradients with and without diagnostics.
models = []
for rp in (False, True):
    cm = T._looped_n(\"hidden\", \"rms\", \"all\")
    cm.use_checkpoint = True
    with T._bf16():
        res = cm(x, t, r, z, n_loops=3, return_passes=rp)
    co = res[0] if rp else res
    co.float().square().mean().backward()
    models.append({n: p.grad for n, p in cm.named_parameters()})
same(models[0], models[1])
print(\"ADVERSARIAL_MATRIX_OK\")
\"\"\")'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 exited 1 in 595ms:
Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "<string>", line 3, in <module>
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/__init__.py", line 2016, in <module>
    from torch import _VF as _VF, functional as functional  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/functional.py", line 7, in <module>
    import torch.nn.functional as F
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/__init__.py", line 8, in <module>
    from torch.nn.modules import *  # usort: skip # noqa: F403
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/__init__.py", line 1, in <module>
    from .module import Module  # usort: skip
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/nn/modules/module.py", line 29, in <module>
    from torch.utils._python_dispatch import is_traceable_wrapper_subclass
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/__init__.py", line 8, in <module>
    from torch.utils import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/__init__.py", line 1, in <module>
    from torch.utils.data.dataloader import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/dataloader.py", line 21, in <module>
    import torch.utils.data.graph_settings
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/graph_settings.py", line 8, in <module>
    from torch.utils.data.datapipes.iter.sharding import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes import dataframe as dataframe, iter as iter, map as map
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/__init__.py", line 1, in <module>
    from torch.utils.data.datapipes.dataframe.dataframes import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/dataframe/dataframes.py", line 4, in <module>
    from torch.utils.data.datapipes._decorator import functional_datapipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/_decorator.py", line 7, in <module>
    from torch.utils.data.datapipes.datapipe import IterDataPipe, MapDataPipe
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/data/datapipes/datapipe.py", line 16, in <module>
    dill = import_dill()
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/torch/utils/_import_utils.py", line 36, in import_dill
    import dill
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/__init__.py", line 33, in <module>
    from .session import (
  File "/mnt/sde/hyunbin/LoopedVOSR/env/lib/python3.10/site-packages/dill/session.py", line 36, in <module>
    TEMPDIR = pathlib.PurePath(tempfile.gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 454, in gettempdir
    return _os.fsdecode(_gettempdir())
  File "/usr/lib/python3.10/tempfile.py", line 447, in _gettempdir
    tempdir = _get_default_tempdir()
  File "/usr/lib/python3.10/tempfile.py", line 362, in _get_default_tempdir
    raise FileNotFoundError(_errno.ENOENT,
FileNotFoundError: [Errno 2] No usable temporary directory found in ['/tmp', '/var/tmp', '/usr/tmp', '/mnt/sde/hyunbin/LoopedVOSR/VOSR']

exec
/bin/bash -lc "env TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp CUDA_VISIBLE_DEVICES='' TORCHDYNAMO_DISABLE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c 'exec(\"\"\"
import sys
import torch
sys.path[:0] = [\"tests\", \".\"]
import test_looped as T
torch.cuda.get_rng_state = lambda *a, **k: None
torch.cuda.set_rng_state = lambda *a, **k: None
FB = [(\"hidden\", \"none\"), (\"hidden\", \"rms\"), (\"hq\", \"none\"), (\"both\", \"none\")]
x, t, r, z = T._inputs_t()
x2, t2, r2, z2 = T._inputs_t(seed=9)

def all_grads(m, out):
    names = [n for n, _ in m.named_parameters()]
    vals = torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names], allow_unused=True)
    return dict(zip(names, vals))

def same(a, b):
    assert a.keys() == b.keys()
    for n in a:
        assert (a[n] is None) == (b[n] is None), n
        if a[n] is not None:
            assert torch.equal(a[n], b[n]), n

for mode, norm in FB:
    for ng in (1, 2, \"all\"):
        m = T._looped_n(mode, norm, ng)
        with torch.no_grad(), T._bf16():
            for depth in (1, 2, 3, 4):
                a = m(x, t, r, z, n_loops=depth)
                b, p = m(x, t, r, z, n_loops=depth, return_passes=True)
                assert torch.equal(a, b), (mode, norm, ng, depth)
                assert len(p[\"hidden\"]) == len(p[\"outputs\"]) == depth
                assert all(not v.requires_grad for v in p[\"hidden\"] + p[\"outputs\"])

for norm in (\"none\", \"rms\"):
    for ng in (2, \"all\"):
        for depth in (3, 4):
            m = T._looped_n(\"hidden\", norm, ng)
            def run(pre):
                with T._bf16():
                    if pre:
                        with torch.no_grad():
                            m(x2, t2, r2, z2, n_loops=4, return_passes=True)
                    out, _ = m(x, t, r, z, n_loops=depth, return_passes=True)
                return out, all_grads(m, out)
            o0, g0 = run(False)
            o1, g1 = run(True)
            assert torch.equal(o0, o1), (norm, ng, depth)
            same(g0, g1)

train = T._train_mod()
for mode, norm in [(\"hidden\", \"rms\"), (\"hq\", \"none\"), (\"both\", \"none\")]:
    for ng in (1, 2, \"all\"):
        for depth in (2, 4):
            m = T._looped_n(mode, norm, ng)
            train.freeze_all_but_feedback(m)
            names = [n for n, p in m.named_parameters() if p.requires_grad]
            got = {}
            for rp in (False, True):
                with T._bf16():
                    res = m(x, t, r, z, n_loops=depth, return_passes=rp)
                out = res[0] if rp else res
                vals = torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names])
                got[rp] = dict(zip(names, vals))
            same(got[False], got[True])
            assert all(T.grad_ok(v) for v in got[True].values()), (mode, ng, depth)
            assert all(p.grad is None for n, p in m.named_parameters() if not p.requires_grad)

m = T._looped_n(\"hidden\", \"rms\", \"all\")
seen = []
def capture(mod, inp, out):
    seen.append(out)
    if out.requires_grad:
        out.retain_grad()
h = m.final_layer.register_forward_hook(capture)
with T._bf16():
    out, _ = m(x, t, r, z, n_loops=4, return_passes=True)
h.remove()
out.float().square().mean().backward()
assert len(seen) == 4 and all(v.requires_grad for v in seen)
assert all(v.grad is None for v in seen[:-1])
assert seen[-1].grad is not None

models = []
for rp in (False, True):
    cm = T._looped_n(\"hidden\", \"rms\", \"all\")
    cm.use_checkpoint = True
    with T._bf16():
        res = cm(x, t, r, z, n_loops=3, return_passes=rp)
    co = res[0] if rp else res
    co.float().square().mean().backward()
    models.append({n: p.grad for n, p in cm.named_parameters()})
same(models[0], models[1])
print(\"ADVERSARIAL_MATRIX_OK\")
\"\"\")'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc "rg -n '"'^PREFIX|''^CORE|def _bf16|def _missing'"' tests/test_looped.py && git show 234ad87:tests/test_looped.py | nl -ba | sed -n '640,760p;920,950p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
779:def _bf16():
901:PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
903:CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
943:def _missing(gd):
   640	
   641	
   642	def test_feedback_no_grad_respected_and_return_passes():
   643	    _, m, _ = _models_fb("hq")
   644	    nn.init.normal_(m.loop_embed.proj.weight, std=0.05)
   645	    seen = _record_block_grad_mode(m)
   646	    x, t, r, z = _inputs_t()
   647	    with torch.no_grad():
   648	        out = m(x, t, r, z, n_loops=3)
   649	    assert seen == [False, False, False] and not out.requires_grad
   650	    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
   651	    assert len(passes["hidden"]) == 3 and len(passes["outputs"]) == 3
   652	    assert all(not v.requires_grad for v in passes["hidden"] + passes["outputs"])
   653	    torch.testing.assert_close(passes["outputs"][-1], out.detach())
   654	    with torch.no_grad():
   655	        for k in (1, 2):
   656	            torch.testing.assert_close(passes["outputs"][k - 1], m(x, t, r, z, n_loops=k))
   657	
   658	
   659	def _reference_hidden_loop(m, x, t, r, z, n_loops):
   660	    """The pre-loop_feedback algorithm, written out: x0 + loop_fuse(state(h)) on every later pass."""
   661	    x0 = m.x_embedder(x)
   662	    c = m.t_embedder(t) + m.r_embedder(r) * (t - r).unsqueeze(-1)
   663	    c0 = m.t_block(c)
   664	    zz = m.mlp_ca(m.layer_norm(z[0]))
   665	    h = None
   666	    for _ in range(n_loops):
   667	        a = x0 if h is None else x0 + m.loop_fuse(m._loop_state(h))
   668	        for blk in m.blocks:
   669	            a = blk(a, c0, zz, m.feat_rope)
   670	        h = a
   671	    return m.unpatchify(m.final_layer(h, c))
   672	
   673	
   674	@pytest.mark.parametrize("norm", ["none", "rms"])
   675	def test_default_hidden_mode_matches_previous_algorithm(norm):
   676	    m0, _ = _models()
   677	    m = LightningDiT(**KW, loop_fuse=True, loop_state_norm=norm)   # loop_feedback defaults to 'hidden'
   678	    m.load_state_dict(m0.state_dict(), strict=False)
   679	    nn.init.normal_(m.loop_fuse.weight, std=0.05)
   680	    x, t, r, z = _inputs_t()
   681	    with torch.no_grad():
   682	        for n in (1, 2, 3):
   683	            assert torch.equal(m(x, t, r, z, n_loops=n), _reference_hidden_loop(m, x, t, r, z, n))
   684	
   685	
   686	def test_default_model_bit_identical_to_upstream_head(tmp_path):
   687	    import importlib
   688	    import shutil
   689	    import subprocess
   690	    import sys
   691	    try:
   692	        src = subprocess.run(["git", "show", "HEAD:models/lightningdit.py"], capture_output=True, text=True,
   693	                             check=True).stdout
   694	    except Exception:
   695	        pytest.skip("git HEAD not available")
   696	    pkg = tmp_path / "upstream_models"
   697	    shutil.copytree("models", pkg)
   698	    (pkg / "lightningdit.py").write_text(src)
   699	    sys.path.insert(0, str(tmp_path))
   700	    try:
   701	        up = importlib.import_module("upstream_models.lightningdit")
   702	    finally:
   703	        sys.path.pop(0)
   704	    torch.manual_seed(0)
   705	    mu = up.LightningDiT(**KW)
   706	    for p in mu.final_layer.parameters():
   707	        nn.init.normal_(p, std=0.1)
   708	    m = LightningDiT(**KW)
   709	    m.load_state_dict(mu.state_dict(), strict=True)
   710	    assert list(m.state_dict()) == list(mu.state_dict())
   711	    x, t, r, z = _inputs_t()
   712	    with torch.no_grad():
   713	        assert torch.equal(m(x, t, r, z), mu(x, t, r, z))
   714	        assert torch.equal(m.forward_flexible(x, t, r, z), mu.forward_flexible(x, t, r, z))
   715	
   716	
   717	def test_strict_init_per_feedback_mode():
   718	    T = _train_mod()
   719	    m0, _ = _models()
   720	    sd = {k: v for k, v in m0.state_dict().items() if "rope" not in k}
   721	    for mode in ("hidden", "hq", "both"):
   722	        m = LightningDiT(**KW, loop_fuse=True, loop_feedback=mode)
   723	        msg = m.load_state_dict(sd, strict=False)
   724	        T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, mode)
   725	        assert T.feedback_keys(True, mode) == {k for k in m.state_dict() if k.startswith(T.FEEDBACK_PREFIXES)}
   726	        for other in {"hidden", "hq", "both"} - {mode}:
   727	            with pytest.raises(ValueError):
   728	                T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], True, other)
   729	        with pytest.raises(ValueError):
   730	            T.check_strict_init(msg.missing_keys, msg.unexpected_keys, [], False, mode)
   731	    assert T.feedback_keys(False, "hq") == set()
   732	
   733	
   734	@pytest.mark.parametrize("mode", ["hq", "both"])
   735	def test_lr_mult_group_contains_loop_embed(mode):
   736	    T = _train_mod()
   737	    _, m, _ = _models_fb(mode)
   738	    opt = torch.optim.AdamW(T.optimizer_params(m, 2e-5, 3.0), lr=2e-5)
   739	    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == pytest.approx(6e-5)
   740	    fb = {id(p) for n, p in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))}
   741	    assert {id(p) for p in opt.param_groups[1]["params"]} == fb
   742	    assert {id(m.loop_embed.proj.weight), id(m.loop_embed.proj.bias)} <= fb
   743	    assert len(opt.param_groups[0]["params"]) + len(fb) == len(list(m.parameters()))
   744	
   745	
   746	def test_loss_set_b_with_hq_feedback_runs():
   747	    torch.manual_seed(0)
   748	    _, m, _ = _models_fb("hq")
   749	    nn.init.normal_(m.loop_embed.proj.weight, std=0.01)
   750	    tea = LightningDiT(**{**KW, "auxiliary_time_cond": False}).requires_grad_(False)
   751	    log = []
   752	    loss, _, _ = _vosr().loss_fm_distill_rcgm_improved(Recorder(m, log), torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8),
   753	                                                       [torch.randn(2, 16, 32)], model_tea=tea, n_loops=3, return_terms=True)
   754	    loss.backward()
   755	    assert log == [3, 3, 3, 3] and torch.isfinite(loss)
   756	    assert grad_ok(m.loop_embed.proj.weight.grad)
   757	
   758	
   759	def test_all_configs_parse_with_new_default():
   760	    import glob
   920	    def cap_a(*a, **k):
   921	        out = orig_a(*a, **k)
   922	        cap["A"] = out[0]
   923	        return out
   924	
   925	    def cap_u(*a, **k):
   926	        cap["u"] = orig_u(*a, **k)
   927	        return cap["u"]
   928	    vosr.loss_recon_onestep, vosr._rcgm_consistency = cap_a, cap_u
   929	    torch.manual_seed(seed)
   930	    with _bf16():
   931	        loss, _, _ = vosr.loss_set_c(m, lq, hq, z, tea, gt, lambda zl: dec(zl / 0.18215), lpips_fn, n_loops=n_loops,
   932	                                     lambda_recon=0.5)
   933	    loss_b = loss - 0.5 * cap["A"]
   934	    return {"A": cap["A"], "u": cap["u"], "v": loss_b - cap["u"], "total": loss}  # u_weight = 1
   935	
   936	
   937	def _grads(term, m, names):
   938	    params = [m.get_parameter(n) for n in names]
   939	    gs = torch.autograd.grad(term.float(), params, retain_graph=True, allow_unused=True)
   940	    return dict(zip(names, gs))
   941	
   942	
   943	def _missing(gd):
   944	    return sorted(n for n, g in gd.items() if not grad_ok(g))
   945	
   946	
   947	def _set_c_isolated_missing(mode, norm, n_loops):
   948	    m = _looped(mode, norm)
   949	    names = PREFIX + CORE + [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   950	    terms = _set_c_terms(m, n_loops)

exec
/bin/bash -lc "git show 234ad87:tests/test_looped.py | nl -ba | sed -n '770,790p;894,910p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
   770	        assert cfg["output_dir"].startswith("/mnt/sdf/hyunbin/LoopedVOSR/runs/"), f
   771	        if cfg["loop_fuse_lr_mult"] != 1.0:
   772	            assert cfg["loop"], f
   773	    outs = [yaml.safe_load(open(f))["output_dir"] for f in glob.glob("configs/looped/*.yml")]
   774	    assert len(outs) == len(set(outs))
   775	
   776	
   777	# ---------------- FB-01: bf16 autocast weight-cast cache vs. no-grad earlier passes ----------------
   778	
   779	def _bf16():
   780	    return torch.autocast("cpu", dtype=torch.bfloat16)
   781	
   782	
   783	_GRAD_CHECK = ["blocks.0.attn.qkv.weight", "blocks.1.mlp.w12.weight", "x_embedder.proj.weight",
   784	               "t_embedder.mlp.0.weight", "r_embedder.mlp.0.weight", "t_block.1.weight", "final_layer.linear.weight"]
   785	
   786	
   787	def _feedback_names(m):
   788	    return [n for n, _ in m.named_parameters() if n.startswith(("loop_fuse.", "loop_embed."))]
   789	
   790	
   894	    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
   895	    p = subprocess.run([sys.executable, "-c", _COMPILED_PROBE], env=env, capture_output=True, text=True, timeout=1500)
   896	    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
   897	
   898	
   899	# ---------------- FB-01 round 2: every gradient call self-contained (entry clear) ----------------
   900	
   901	PREFIX = ["x_embedder.proj.weight", "x_embedder.proj.bias", "t_embedder.mlp.0.weight", "t_embedder.mlp.2.weight",
   902	          "r_embedder.mlp.0.weight", "r_embedder.mlp.2.weight", "t_block.1.weight", "mlp_ca.fc1.weight", "mlp_ca.fc2.weight"]
   903	CORE = ["blocks.1.mlp.w12.weight", "blocks.0.attn.qkv.weight", "final_layer.linear.weight"]
   904	MODES = [("hidden", "none"), ("hidden", "rms"), ("hq", "none"), ("both", "none")]
   905	
   906	
   907	def _set_c_terms(m, n_loops, seed=0, tea_seed=1):
   908	    """Run set C through the real vosr.loss_set_c inside one bf16 autocast context; return the graph-
   909	    bearing terms: A (reconstruction), u (RCGM consistency), v (velocity) and the total."""
   910	    torch.manual_seed(tea_seed)

 succeeded in 42651ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
ADVERSARIAL_MATRIX_OK

exec
/bin/bash -lc "rg -n \"return_passes\\s*=|return_passes\\)\" --glob '*.py' . | head -120" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
./tests/test_eval_mech.py:127:        out, passes = m(x, t, r, z, n_loops=4, return_passes=True)
./looped_eval/pipeline.py:279:                u, passes = self.model(inp, t, r, z_fea, n_loops=n_loops, return_passes=True)
./tests/test_looped.py:144:        _, passes = m1(x, t, r, z, n_loops=2, return_passes=True)
./tests/test_looped.py:174:    out, passes = m1(x, t, r, z, n_loops=3, return_passes=True)
./tests/test_looped.py:397:        _, p = m_rms(x, t, r, z, n_loops=2, return_passes=True)
./tests/test_looped.py:608:        _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
./tests/test_looped.py:630:        _, passes = m(x, t, r, z, n_loops=2, return_passes=True)
./tests/test_looped.py:650:    out, passes = m(x, t, r, z, n_loops=3, return_passes=True)
./tests/test_looped.py:1410:    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
./tests/test_looped.py:1427:            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
./tests/test_looped.py:1525:    _, passes = m(x, t, r, z, n_loops=3, return_passes=True)
./tests/test_looped.py:1680:    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
./tests/test_looped.py:1688:            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
./models/lightningdit.py:528:    def forward(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
./models/lightningdit.py:583:    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
./models/lightningdit.py:623:                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
./models/lightningdit.py:677:    def forward_flexible(self, x, t, r=None, z=None, n_loops=1, return_passes=False):
./stage0/assert_equivalence.py:73:            ref_h = pipe.model(inp, t, r, z_fea, return_passes=True)[1]['hidden'][0]
./stage0/assert_equivalence.py:75:                out, per_pass = looped(inp, t, r, z_fea, n_loops=L, return_passes=True)

codex
The custom adversarial matrix passed. That included all modes/`N`/depths under enclosing `no_grad`, poisoned-cache pre-calls, feedback-only frozen backbones, an explicit check that hidden diagnostic-head outputs receive no gradient from the final loss, and reentrant checkpointing. One nuance from that check: checkpointed block forwards do internally use `no_grad`, so the author’s “nothing” wording is not literally universal, but recomputation occurs with gradients and the diagnostic-head fix remains sound. I’m doing one compiled CPU spot-check before closing.
exec
/bin/bash -lc "env TMPDIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp TORCHINDUCTOR_CACHE_DIR=/mnt/sde/hyunbin/LoopedVOSR/.tmp/inductor CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /mnt/sde/hyunbin/LoopedVOSR/env/bin/python -c 'exec(\"\"\"
import sys
import torch
sys.path[:0] = [\"tests\", \".\"]
import test_looped as T
x, t, r, z = T._inputs_t()
m = T._looped_n(\"hidden\", \"rms\", 2)
names = [n for n, _ in m.named_parameters()]
got = {}
for rp in (False, True):
    with T._bf16():
        res = m(x, t, r, z, n_loops=3, return_passes=rp)
    out = res[0] if rp else res
    gs = torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names], allow_unused=True)
    got[rp] = dict(zip(names, gs))
for n in names:
    a, b = got[False][n], got[True][n]
    assert (a is None) == (b is None), n
    if a is not None:
        assert torch.equal(a, b), n
for n in [n for n in names if n.startswith(\"final_layer.\")]:
    assert T.grad_ok(got[True][n]), n
print(\"COMPILED_RETURN_PASSES_OK\")
\"\"\")'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
exec
/bin/bash -lc 'git diff 1f8aea1 234ad87 --check -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc 'git status --short -- models/lightningdit.py train_vosr_distill.py tests/test_looped.py' in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 0ms:
exec
/bin/bash -lc "git show 234ad87:models/lightningdit.py | nl -ba | sed -n '545,638p'; git show 234ad87:tests/test_looped.py | nl -ba | sed -n '1370,1470p;1674,1703p'" in /mnt/sde/hyunbin/LoopedVOSR/VOSR
 succeeded in 8ms:
   545	
   546	        if self.z_dims is not None:
   547	            z = z[0]
   548	            z = self.layer_norm(z)  
   549	            z = self.mlp_ca(z)  
   550	
   551	        return self._loop_blocks_and_head(x, c0, c, z, self.feat_rope, n_loops, return_passes, x_in, t_raw)
   552	
   553	    def _fresh_autocast_casts(self):
   554	        """Looped models only: a gradient call under autocast starts from an empty autocast cast cache.
   555	        Autocast caches the low-precision cast of a weight at its first use in the autocast context, also
   556	        under no_grad (earlier no-grad calls, e.g. RCGM rollouts, or earlier loop passes); reusing such a
   557	        graph-less cast in a gradient call would cut that weight out of backward. Values are unchanged."""
   558	        if ((self.loop_fuse is not None or self.loop_embed is not None)
   559	                and torch.is_grad_enabled() and _autocast_active()):
   560	            torch.clear_autocast_cache()
   561	
   562	    def _loop_state(self, h, eps=1e-6):
   563	        if self.loop_state_norm == 'rms':
   564	            hf = h.float()
   565	            return (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(h.dtype)
   566	        return h
   567	
   568	    def _feedback(self, h, u_prev, x_in, t_raw):
   569	        """Added to the anchor on pass k > 1, from pass k-1's hidden state h and head output u_prev."""
   570	        f = None
   571	        if self.loop_fuse is not None:
   572	            f = self.loop_fuse(self._loop_state(h))
   573	        if self.loop_embed is not None:
   574	            # Clean-latent estimate z_t - t * u_prev, z_t = noisy-latent half of the input cat([lq, z_t]).
   575	            # Deliberately t, not (t - r): it is always an estimate of the clean latent, also for calls with
   576	            # r > 0 or r = t; at the one-step point (t=1, r=0) it equals z_t - (t - r) * u.
   577	            z_t = x_in[:, -self.out_channels:]
   578	            z_hat = z_t - t_raw.reshape(-1, 1, 1, 1).to(z_t.dtype) * u_prev
   579	            e = self.loop_embed(z_hat)
   580	            f = e if f is None else f + e
   581	        return f
   582	
   583	    def _loop_blocks_and_head(self, x0, c0, c, z, feat_rope, n_loops=1, return_passes=False, x_in=None, t_raw=None):
   584	        """Shared by forward / forward_flexible. Runs the block stack n_loops times on the
   585	        anchor tokens x0 (pass k>1 input: x0 + feedback from pass k-1, see _feedback); head on the
   586	        last pass (and on earlier passes when the feedback or return_passes needs it).
   587	        The last loop_grad_passes passes carry gradient (default: the last only), and the state fed from one
   588	        gradient-carrying pass to the next is not detached; earlier passes run without gradient on detached
   589	        inputs. An enclosing no_grad is respected."""
   590	        n_loops = int(n_loops)
   591	        if n_loops < 1:
   592	            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
   593	        if n_loops > 1 and self.loop_fuse is None and self.loop_embed is None:
   594	            raise ValueError("n_loops > 1 requires a model built with loop_fuse=True")
   595	        use_checkpoint = self.use_checkpoint
   596	        grad_enabled = torch.is_grad_enabled()
   597	        hidden, outputs = [], []
   598	        h = u_prev = None
   599	        n_grad = n_loops if self.loop_grad_passes == 'all' else min(self.loop_grad_passes, n_loops)
   600	        first_grad = n_loops - n_grad
   601	        for k in range(n_loops):
   602	            last = (k == n_loops - 1)
   603	            carry = k >= first_grad            # this pass carries gradient (when grad is enabled)
   604	            # No-gradient passes see detached inputs: numerically identical, and they then hit the same
   605	            # torch.compile graphs as other no-grad calls (requires_grad is part of the guards).
   606	            xa, ca, za = (x0, c0, z) if carry else (x0.detach(), c0.detach(), _detach(z))
   607	            if k == first_grad and k > 0 and grad_enabled and _autocast_active():
   608	                # Autocast caches the low-precision cast of a weight at its first use inside the autocast
   609	                # context, also under no_grad. Casts made in the earlier (no-grad) passes carry no graph;
   610	                # reusing them in the gradient passes would cut those weights out of backward. Re-cast here.
   611	                torch.clear_autocast_cache()
   612	            with torch.set_grad_enabled(grad_enabled and carry):
   613	                x = xa if h is None else xa + self._feedback(h, u_prev, x_in, t_raw)
   614	                for block in self.blocks:
   615	                    if use_checkpoint:
   616	                        x = checkpoint(block, x, ca, za, feat_rope, use_reentrant=True)
   617	                    else:
   618	                        x = block(x, ca, za, feat_rope)
   619	                h = x
   620	                if last:
   621	                    x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
   622	                    out = self.unpatchify(x)                  # (N, out_channels, H, W)
   623	                elif carry and grad_enabled and (self.loop_embed is not None or return_passes):
   624	                    # graph kept into the next gradient pass (hq/both). When only return_passes needs it
   625	                    # (hidden mode) the head still runs with grad: a no-grad head here, after the first-carry
   626	                    # clear, would cache graph-less head casts that the final head then reuses. Its output
   627	                    # only goes to the detached outputs list, so it adds no gradient.
   628	                    u_prev = self.unpatchify(self.final_layer(h, c))
   629	                elif self.loop_embed is not None or return_passes:
   630	                    with torch.no_grad():
   631	                        u_prev = self.unpatchify(self.final_layer(h.detach(), c.detach())).detach()
   632	                if return_passes:
   633	                    hidden.append(h.detach())
   634	                    outputs.append(out.detach() if last else u_prev.detach())
   635	        if return_passes:
   636	            return out, {"hidden": hidden, "outputs": outputs}
   637	        return out
   638	    
  1370	
  1371	
  1372	LEGACY_REV = "423bdd1"   # reviewed implementation before loop_grad_passes (parent of 1f8aea1)
  1373	
  1374	
  1375	@pytest.fixture(scope="module")
  1376	def legacy_lightningdit(tmp_path_factory):
  1377	    """models/lightningdit.py as reviewed at LEGACY_REV, loaded as an independent module."""
  1378	    import importlib
  1379	    import shutil
  1380	    import subprocess
  1381	    import sys
  1382	    try:
  1383	        src = subprocess.run(["git", "show", f"{LEGACY_REV}:models/lightningdit.py"], capture_output=True,
  1384	                             text=True, check=True).stdout
  1385	    except Exception:
  1386	        pytest.skip(f"git revision {LEGACY_REV} not available")
  1387	    root = tmp_path_factory.mktemp("legacy")
  1388	    shutil.copytree("models", root / "legacy_models")
  1389	    (root / "legacy_models" / "lightningdit.py").write_text(src)
  1390	    sys.path.insert(0, str(root))
  1391	    try:
  1392	        mod = importlib.import_module("legacy_models.lightningdit")
  1393	    finally:
  1394	        sys.path.pop(0)
  1395	    assert "loop_grad_passes" not in src
  1396	    return mod
  1397	
  1398	
  1399	def _count_heads(m):
  1400	    calls = []
  1401	    m.final_layer.register_forward_pre_hook(lambda mod, inp: calls.append(1))
  1402	    return calls
  1403	
  1404	
  1405	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1406	@pytest.mark.parametrize("n_loops", [1, 2, 3, 4])
  1407	@pytest.mark.parametrize("explicit", [False, True])
  1408	def test_grad_passes_one_matches_legacy_implementation(legacy_lightningdit, mode, norm, n_loops, explicit):
  1409	    """N = 1 (default, or passed explicitly) against the previously reviewed implementation: outputs and
  1410	    every parameter gradient in fp32 and bf16 (with and without return_passes), number of head
  1411	    evaluations, RNG state, and the bf16 gradient call after a prior no-grad use."""
  1412	    new = _looped_n(mode, norm, 1) if explicit else _looped_n(mode, norm)
  1413	    old = legacy_lightningdit.LightningDiT(**KW, loop_fuse=True, loop_feedback=mode, loop_state_norm=norm)
  1414	    old.load_state_dict(new.state_dict(), strict=True)
  1415	    heads = {"new": _count_heads(new), "old": _count_heads(old)}
  1416	    x, t, r, z = _inputs_t()
  1417	    x2, t2, r2, z2 = _inputs_t(seed=9)
  1418	    names = [n for n, _ in new.named_parameters()]
  1419	
  1420	    def run(m, amp, rp, pre):
  1421	        ctx = _bf16() if amp else torch.autocast("cpu", enabled=False)
  1422	        rng0 = torch.get_rng_state()
  1423	        with ctx:
  1424	            if pre:
  1425	                with torch.no_grad():
  1426	                    m(x2, t2, r2, z2, n_loops=3)
  1427	            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
  1428	        out = res[0] if rp else res
  1429	        assert torch.equal(torch.get_rng_state(), rng0)
  1430	        g = dict(zip(names, torch.autograd.grad(out.float().square().mean(), [m.get_parameter(n) for n in names],
  1431	                                                allow_unused=True)))
  1432	        return out, (res[1] if rp else None), g
  1433	
  1434	    for amp, rp, pre in [(False, False, False), (True, False, False), (False, True, False), (True, True, False),
  1435	                         (True, False, True)]:
  1436	        for k in heads:
  1437	            heads[k].clear()
  1438	        o_new, p_new, g_new = run(new, amp, rp, pre)
  1439	        o_old, p_old, g_old = run(old, amp, rp, pre)
  1440	        assert torch.equal(o_new, o_old), (amp, rp, pre)
  1441	        assert len(heads["new"]) == len(heads["old"]), (amp, rp, pre, len(heads["new"]), len(heads["old"]))
  1442	        if rp:
  1443	            for key in ("hidden", "outputs"):
  1444	                assert all(torch.equal(a, b) for a, b in zip(p_new[key], p_old[key])), key
  1445	        for n in names:
  1446	            a, b = g_new[n], g_old[n]
  1447	            assert (a is None) == (b is None), (amp, rp, pre, n)
  1448	            if a is not None:
  1449	                assert torch.equal(a, b), (amp, rp, pre, n)
  1450	
  1451	
  1452	def test_loop_grad_passes_rejects_bool():
  1453	    T = _train_mod()
  1454	    for b in (True, False):
  1455	        with pytest.raises(AssertionError):
  1456	            LightningDiT(**KW, loop_fuse=True, loop_grad_passes=b)
  1457	        with pytest.raises(ValueError, match="loop_grad_passes"):
  1458	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=b))
  1459	    for bad in (0, -2, 2.0, "some", None):
  1460	        with pytest.raises(ValueError):
  1461	            T.check_loop_config(_cfg(loop=True, loop_grad_passes=bad))
  1462	    with pytest.raises(ValueError):
  1463	        T.check_loop_config(_cfg(loop=False, loop_grad_passes=2))
  1464	    for ok in (1, 2, 7, "all"):
  1465	        T.check_loop_config(_cfg(loop=True, loop_grad_passes=ok))
  1466	    T.check_loop_config(_cfg(loop=False, loop_grad_passes=1))
  1467	
  1468	
  1469	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1470	@pytest.mark.parametrize("n_grad", [2, "all"])
  1674	# ---------------- BP-01: return_passes diagnostics must not break gradients (eager bf16) ----------------
  1675	
  1676	@pytest.mark.parametrize("mode,norm", FB_MODES)
  1677	@pytest.mark.parametrize("n_grad", [1, 2, "all"])
  1678	@pytest.mark.parametrize("n_loops", [2, 3, 4])
  1679	def test_return_passes_keeps_gradients_bf16(mode, norm, n_grad, n_loops):
  1680	    """A gradient call with return_passes=True under bf16 autocast (eager) gives every head, block, prefix
  1681	    and feedback parameter a finite non-zero gradient equal to the same call without return_passes."""
  1682	    m = _looped_n(mode, norm, n_grad)
  1683	    x, t, r, z = _inputs_t()
  1684	    names = [n for n, _ in m.named_parameters()]
  1685	    grads = {}
  1686	    for rp in (False, True):
  1687	        with _bf16():
  1688	            res = m(x, t, r, z, n_loops=n_loops, return_passes=rp)
  1689	        out = res[0] if rp else res
  1690	        grads[rp] = _grads(out.float().square().mean(), m, names)
  1691	        if rp:
  1692	            assert len(res[1]["outputs"]) == n_loops and all(not v.requires_grad for v in res[1]["outputs"])
  1693	    heads = [n for n in names if n.startswith("final_layer.")]
  1694	    must = heads + PREFIX + CORE + [n for n in names if n.startswith(("loop_fuse.", "loop_embed."))]
  1695	    for n in must:
  1696	        assert grad_ok(grads[True][n]), n
  1697	    for n in names:
  1698	        a, b = grads[False][n], grads[True][n]
  1699	        assert (a is None) == (b is None), n
  1700	        if a is not None:
  1701	            assert torch.equal(a, b), n

 succeeded in 72425ms:
The installed version of bitsandbytes was compiled without GPU support. 8-bit optimizers, 8-bit multiplication, and GPU quantization are unavailable.
No CUDA runtime is found, using CUDA_HOME='/usr/local/cuda'
COMPILED_RETURN_PASSES_OK

codex
Reviewed commit `234ad87` directly. No BLOCKER or MAJOR findings.

## Round-1 findings

- **BP-01 — RESOLVED.** Carry-pass diagnostics now execute with gradients at [models/lightningdit.py:623](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:623), while earlier non-carry heads remain before the cache clear at line 607. In hidden mode, `u_prev` is not consumed by feedback and returned diagnostics are detached at lines 632–634, so the extra head graph contributes no gradient. Explicit hooks confirmed intermediate heads receive no gradient from the final loss, and gradients remain bit-identical without `return_passes`.
  
  `N=1` is unchanged: only the final pass is a carry pass, so non-final heads still use the old no-grad branch and the cache is cleared before the final pass. Enclosing `no_grad`, all feedback modes, depths 1–4, prior no-grad calls, frozen-backbone training, and checkpointing behaved correctly.
  
  Reentrant checkpointing does internally execute block forwards under `no_grad`, so the author’s “nothing runs under no_grad” wording is not literally universal. This does not recreate BP-01: backward recomputation restores gradients, and checkpointed gradients with and without diagnostics were identical.

- **BP-02 — RESOLVED.** The constructor explicitly rejects `bool` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). Training validation rejects booleans and all other invalid values, and rejects non-default values without looping, at [train_vosr_distill.py:409](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:409).

- **BP-03 — RESOLVED.** The test loads the reviewed `423bdd1` implementation as a distinct module at [tests/test_looped.py:1372](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1372), then compares outputs, head counts, pass diagnostics, RNG state, and every parameter gradient across the five stated scenarios at [tests/test_looped.py:1405](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1405).

## Regressions from this commit

None. The changed head branch is unreachable on non-final passes for `N=1`, and HQ/both already took the gradient-enabled branch. Configuration changes only reject previously invalid inputs.

Eight targeted committed tests passed. A separate adversarial matrix and a CPU-Inductor BF16 spot-check also passed. The relevant working-tree files were identical to commit `234ad87`.

G2B-R2-VERDICT-C9X1: PASS
tokens used
119,620
Reviewed commit `234ad87` directly. No BLOCKER or MAJOR findings.

## Round-1 findings

- **BP-01 — RESOLVED.** Carry-pass diagnostics now execute with gradients at [models/lightningdit.py:623](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:623), while earlier non-carry heads remain before the cache clear at line 607. In hidden mode, `u_prev` is not consumed by feedback and returned diagnostics are detached at lines 632–634, so the extra head graph contributes no gradient. Explicit hooks confirmed intermediate heads receive no gradient from the final loss, and gradients remain bit-identical without `return_passes`.
  
  `N=1` is unchanged: only the final pass is a carry pass, so non-final heads still use the old no-grad branch and the cache is cleared before the final pass. Enclosing `no_grad`, all feedback modes, depths 1–4, prior no-grad calls, frozen-backbone training, and checkpointing behaved correctly.
  
  Reentrant checkpointing does internally execute block forwards under `no_grad`, so the author’s “nothing runs under no_grad” wording is not literally universal. This does not recreate BP-01: backward recomputation restores gradients, and checkpointed gradients with and without diagnostics were identical.

- **BP-02 — RESOLVED.** The constructor explicitly rejects `bool` at [models/lightningdit.py:446](/mnt/sde/hyunbin/LoopedVOSR/VOSR/models/lightningdit.py:446). Training validation rejects booleans and all other invalid values, and rejects non-default values without looping, at [train_vosr_distill.py:409](/mnt/sde/hyunbin/LoopedVOSR/VOSR/train_vosr_distill.py:409).

- **BP-03 — RESOLVED.** The test loads the reviewed `423bdd1` implementation as a distinct module at [tests/test_looped.py:1372](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1372), then compares outputs, head counts, pass diagnostics, RNG state, and every parameter gradient across the five stated scenarios at [tests/test_looped.py:1405](/mnt/sde/hyunbin/LoopedVOSR/VOSR/tests/test_looped.py:1405).

## Regressions from this commit

None. The changed head branch is unreachable on non-final passes for `N=1`, and HQ/both already took the gradient-enabled branch. Configuration changes only reject previously invalid inputs.

Eight targeted committed tests passed. A separate adversarial matrix and a CPU-Inductor BF16 spot-check also passed. The relevant working-tree files were identical to commit `234ad87`.

G2B-R2-VERDICT-C9X1: PASS
