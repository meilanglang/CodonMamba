import torch
from torch import nn


class ClassificationHead(nn.Module):
    def __init__(self, config,embedding_dim,feature_type=None):
        super().__init__()
        self.feature_type = feature_type
        self.dense = nn.Linear(embedding_dim,embedding_dim)
        self.activation = nn.Tanh()
        #self.activation = nn.ReLU()
        self.classifier = nn.Linear(embedding_dim, config.num_classes)
        self.dropout = nn.Dropout(0.25)
        self.mean_pooling = nn.AdaptiveAvgPool1d(1)

        self._init_weights()

        if self.feature_type == None:
            assert config.feature_type in ["mean","cls","eos","emb"]
    def _init_weights(self):
        # Initialize dense layer
        nn.init.kaiming_normal_(self.dense.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.dense.bias)
        
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.normal_(self.classifier.bias, mean=0.0, std=0.01)


    def forward(self, hidden_states):
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        if self.feature_type == "mean":
            input_feature = hidden_states
        if self.feature_type == "cls":
            input_feature = hidden_states[:, 0, :]

        if self.feature_type == "eos":
            input_feature = hidden_states
            #input_feature_eos = hidden_states[:,-1,:]#[bz,seq_len,hidden_dim]
            #input_feature_cls = hidden_states[:,0,:]
            #input_feature = torch.cat([input_feature_eos,input_feature_cls],dim=1)
            #input_feature = input_feature_eos + input_feature_cls
            #print(input_feature.shape)
            #input_feature = input_feature_eos
        if self.feature_type == "oh":
            input_feature = hidden_states
        
        if self.feature_type == "emb":
            input_feature = hidden_states
            #print(input_feature.shape)
        #pooled_output = self.mean_pooling(input_feature).squeeze(-1)
        #pooled_output = self.dense(pooled_output)
        #pooled_output = self.dense(input_feature)
        pooled_output = self.activation(input_feature)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits
class ClassificationHead_m6a(nn.Module):
    def __init__(self, config,embedding_dim,feature_type=None):
        super().__init__()
        self.feature_type = feature_type
        self.dense = nn.Linear(embedding_dim,embedding_dim)
        #self.activation = nn.Tanh()
        self.activation = nn.ReLU()
        self.classifier = nn.Linear(embedding_dim, config.num_classes)
        self.dropout = nn.Dropout(0.25)
        self.mean_pooling = nn.AdaptiveAvgPool1d(1)

        self._init_weights()

        if self.feature_type == None:
            assert config.feature_type in ["mean","cls","eos","emb"]
    def _init_weights(self):
        # Initialize dense layer
        nn.init.kaiming_normal_(self.dense.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(self.dense.bias)
        
        # Initialize classifier
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.normal_(self.classifier.bias, mean=0.0, std=0.01)


    def forward(self, hidden_states):
        # We "pool" the model by simply taking the hidden state corresponding
        # to the first token.
        if self.feature_type == "mean":
            input_feature = hidden_states
        if self.feature_type == "cls":
            input_feature = hidden_states[:, 0, :]

        if self.feature_type == "eos":
            input_feature = hidden_states
        if self.feature_type == "oh":
            input_feature = hidden_states
        
        if self.feature_type == "emb":
            input_feature = hidden_states
            #print(input_feature.shape)
        #pooled_output = self.mean_pooling(input_feature).squeeze(-1)
        #pooled_output = self.dense(pooled_output)
        #pooled_output = self.dense(input_feature)
        pooled_output = self.activation(input_feature)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


def get_eos_token(hidden_states, input_ids,eos_idx):
        """
        Args:
            hidden_states (Tensor): 模型输出的隐层状态，形状为 [batch_size, seq_len, hidden_size]
            input_ids (Tensor): 输入序列的 token ID，形状为 [batch_size, seq_len]
        Returns:
            eos_embeddings (Tensor): 每个序列 EOS 的 embedding，形状为 [batch_size, hidden_size]
        """
        # 获取 EOS token 的索引（需根据具体模型设置）
        #   # 例如: eos_idx = tokenizer.eos_token_id
        
        # 创建 EOS 位置掩码: 找到 input_ids 中等于 eos_idx 的位置
        eos_mask = (input_ids == eos_idx)
        
        # 检查每个序列是否存在 EOS
        has_eos = eos_mask.any(dim=1)
        if not torch.all(has_eos):
            raise ValueError("部分序列中未找到 EOS token，请检查输入数据。")
        
        # 获取每个序列中最后一个 EOS 的位置（适用于可能含多个 EOS 的情况）
        eos_positions = torch.where(eos_mask, torch.arange(input_ids.size(1), device=input_ids.device), -1)
        eos_positions = eos_positions.max(dim=1).values
        
        # 提取对应位置的 embedding
        batch_size = hidden_states.size(0)
        eos_embeddings = hidden_states[torch.arange(batch_size), eos_positions, :]
        
        return eos_embeddings

def get_embedding(hidden_states, input_ids, pad_idx,eos_idx,cls_idx):
    #print(pad_idx,eos_idx,cls_idx)

    #:[batch_size, seq_len, hidden_dim]<span data-key="9" class="reference-num" data-pages="undefined">10</span>
        
    # 生成注意力掩码（假设填充token的ID为0）
    #attention_mask = (input_ids != pad_idx)  #: [batch_size, seq_len]
    if eos_idx == None:
        attention_mask = (input_ids != pad_idx) & (input_ids != cls_idx)
    else:
        attention_mask = (input_ids != pad_idx) & (input_ids != eos_idx) & (input_ids != cls_idx)
    attention_mask_expanded = attention_mask.unsqueeze(-1)
    #print(hidden_states.shape)
    #print(attention_mask.shape)
    #print(attention_mask_expanded.shape)
        
    # 均值池化（排除填充部分）
    sum_embeddings = torch.sum(hidden_states * attention_mask_expanded , dim=1)
    sum_mask = torch.sum(attention_mask, dim=1, keepdim=True)  # 有效token数量
    mean_embeddings = sum_embeddings / sum_mask.clamp(min=1e-9)  # 防止除以0
    return mean_embeddings
