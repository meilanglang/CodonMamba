from dataclasses import dataclass,field
from typing import Optional, Tuple

@dataclass
class MambaConfig:
    model_type: str = "bidirectional_mamba"
    d_model: int = 768
    d_intermediate: int = 0
    n_layer: int = 8
    vocab_size: int = 71
    ssm_cfg: dict = field(default_factory=dict)
    attn_layer_idx: list = field(default_factory=list)
    attn_cfg: dict = field(default_factory=dict)
    rms_norm: bool = True
    esm_embed_dim:int  = 1280
    residual_in_fp32: bool = True
    fused_add_norm: bool = True
    pad_vocab_size_multiple: int = 4
    tie_embeddings: bool = True

@dataclass
class OptimizerConfig:
      pass

@dataclass
class DataConfig:
    pass

@dataclass
class LoggingConfig:
    pass


@dataclass
class ProduceConfig:
    pass


@dataclass
class TrainConfig:
    pass

@dataclass
class Config:
    data: DataConfig = DataConfig()
    train: TrainConfig = TrainConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    produce: ProduceConfig = ProduceConfig()
    model: MambaConfig =  MambaConfig()
    logging: LoggingConfig = LoggingConfig()
    fast_dev_run: bool = False


