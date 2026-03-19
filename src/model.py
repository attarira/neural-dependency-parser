import torch
from torch import nn
from transformers import DistilBertModel, DistilBertConfig

class DependencyModel(nn.Module):
    """Neural Dependency Parser Model with DistilBERT and LayerNorm/Dropout.
    
    Attributes:
        use_distilbert (bool): Flag indicating if DistilBERT is used.
        encoder (nn.Module): The sentence encoder (DistilBERT or standard Embedding).
        layer_norm (nn.LayerNorm): Layer Normalization.
        dropout (nn.Dropout): Dropout layer.
        hidden (nn.Linear): First feed-forward layer.
        output (nn.Linear): Output layer predicting action probabilities.
    """

    def __init__(self, word_types: int, outputs: int = 91, use_distilbert: bool = True):
        super(DependencyModel, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.use_distilbert = use_distilbert
        
        if self.use_distilbert:
            try:
                self.encoder = DistilBertModel.from_pretrained('distilbert-base-uncased')
            except Exception:
                config = DistilBertConfig()
                self.encoder = DistilBertModel(config)
            embedding_dim = self.encoder.config.hidden_size
        else:
            embedding_dim = 128
            self.encoder = nn.Embedding(num_embeddings=word_types, embedding_dim=embedding_dim)
            
        # MLP over the 6 contextualized embeddings (3 stack + 3 buffer)
        hidden_dim = 256
        self.hidden = nn.Linear(in_features=embedding_dim * 6, out_features=hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(p=0.3)
        self.output = nn.Linear(in_features=hidden_dim, out_features=outputs)
        self.to(self.device)

    def forward(self, inputs: torch.Tensor, attention_mask: torch.Tensor = None, word_indices: torch.Tensor = None) -> torch.Tensor:
        """Forward pass for the parser model.

        Args:
            inputs (torch.Tensor): If use_distilbert=True, this contains token_ids for the sentence.
                                   If False, this contains the 6 word vocab indices.
            attention_mask (torch.Tensor, optional): Mask for DistilBERT.
            word_indices (torch.Tensor, optional): Shape (batch_size, 6). Contains the indices of 
                                                   subwords corresponding to the 6 stack/buffer words.

        Returns:
            torch.Tensor: Logits for transition classes. Shape (batch_size, outputs).
        """
        inputs = inputs.to(self.device)
        
        if self.use_distilbert:
             # inputs: (batch_size, seq_len)
             if attention_mask is not None:
                 attention_mask = attention_mask.to(self.device)
             
             bert_outputs = self.encoder(input_ids=inputs, attention_mask=attention_mask)
             last_hidden_state = bert_outputs.last_hidden_state # (batch_size, seq_len, hidden)
             
             # Extract the 6 word embeddings using word_indices (batch_size, 6)
             if word_indices is not None:
                 word_indices = word_indices.to(self.device)
                 # Gather the contextual embeddings for the stack and buffer words
                 batch_size = inputs.size(0)
                 batch_idx = torch.arange(batch_size, device=self.device).unsqueeze(1).expand(-1, 6)
                 
                 # embedded shape: (batch_size, 6, hidden_size)
                 embedded = last_hidden_state[batch_idx, word_indices, :]
                 embedded = embedded.view(batch_size, -1)
             else:
                 raise ValueError("word_indices must be provided when use_distilbert=True")
        else:
            # Legacy branch using pre-extracted indices
            embedded = self.encoder(inputs).view(inputs.shape[0], -1)
            
        hidden = torch.relu(self.hidden(embedded))
        hidden = self.layer_norm(hidden)
        hidden = self.dropout(hidden)
        output = self.output(hidden)
        return output
