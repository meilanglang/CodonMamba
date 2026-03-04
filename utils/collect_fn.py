from torch.nn.utils.rnn import pad_sequence
import torch

#all
class DynamicBatchCollator:
    def __init__(self, pad_idx=0.0, pad=False, downstream_type="finetune"):
        self.pad_idx = pad_idx
        self.pad = pad
        self.downstream_type = downstream_type

    def __call__(self, batch):

        #print("batch:",batch)
        if self.downstream_type == "zero_shot":
            #print("batch:",batch)
            input_ids = [item[0] for item in batch]
            labels = [item[1] for item in batch]
            seq_lengths = [item[2] for item in batch]

            if self.pad:
                input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.pad_idx)
                return input_ids, torch.tensor(labels), seq_lengths
            else:
                return input_ids, labels, seq_lengths
        if self.downstream_type == "finetune":
            tokens = [item[0] for item in batch]
            labels = [item[1] for item in batch]
            seq_lengths = [item[2] for item in batch]
            #esm_embedding = [item[3] for item in batch]
            if isinstance (labels[0], str):
                #print("labels:",labels)
                #print("tokens",tokens)
                return tokens, labels, seq_lengths
            else:
                if self.pad:
                    pad_tokens = pad_sequence(tokens, batch_first=True, padding_value=self.pad_idx)
                    #pad_esm_embedding = pad_sequence(esm_embedding, batch_first=True, padding_value=0.0)
                    return pad_tokens, torch.tensor(labels), torch.tensor(seq_lengths)#, pad_esm_embedding
                else:
                    return tokens, torch.tensor(labels), torch.tensor(seq_lengths)#, esm_embedding

#导出声明
__all__ = ['custom_collate', 'DynamicBatchCollator']