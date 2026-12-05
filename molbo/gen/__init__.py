"""分子生成骨干（VAE）。

本包顶层**不** import torch —— 只有在真正需要 VAE 时才付这个代价。

对外只承诺 ``molbo.gen.vae`` 里的 5 条推理契约：

    load_vae(ckpt_path) -> VAE
    VAE.encode(smiles)  -> (mu, logvar)
    VAE.decode(z)       -> list[str]
    VAE.latent_dim      -> int
    VAE.ckpt_sha256     -> str
"""
