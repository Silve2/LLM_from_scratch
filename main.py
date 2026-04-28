import torch
from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

tokens = tokenizer.encode("London is", return_tensors="pt")  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = torch.load(
    "best_model.pt",
    map_location=device,
    weights_only=True,
)
model.to(device)  
model.eval()

tokens = tokens.to(device)

with torch.no_grad():  
    output = model(tokens)