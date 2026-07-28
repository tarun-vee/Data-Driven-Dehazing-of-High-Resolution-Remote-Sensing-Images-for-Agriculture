import torch
from transformers import DistilBertTokenizer, DistilBertModel

class SemanticEncoder:
    def __init__(self, model_name="distilbert-base-uncased", max_length=128):
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading {model_name} on {self.device}...")
        
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
        self.model = DistilBertModel.from_pretrained(model_name)
        
        self.model.to(self.device)
        self.model.eval() # Freeze weights / evaluation mode
        
        # Explicitly freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
            
    def encode(self, texts):
        """
        Tokenizes and encodes a list of texts into 768-dimensional CLS embeddings.
        """
        # Tokenization
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)
        
        # Embedding Extraction
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            
            # Extract CLS token embedding (the first token)
            # DistilBert output last_hidden_state shape: (batch_size, sequence_length, hidden_size)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            
        return cls_embeddings.cpu().numpy()
