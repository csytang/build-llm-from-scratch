import torch.nn.functional as F
import torch
import torch.nn as nn
import math
import tiktoken

from torch.utils.data import Dataset, DataLoader
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]

            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]
        
def create_dataloader_v1(
    txt,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0
):
    tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPTDatasetV1(
        txt, tokenizer, max_length, stride
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader
    
def calc_loss_batch(input_batch, target_batch, model):
    
    # Forward pass: [B, T] -> [B, T, V]
    logits = model(input_batch)

    # Flatten logits: [B, T, V] -> [B*T, V]
    # Flatten targets: [B, T] -> [B*T]
    # Compute the average cross-entropy loss
    loss = F.cross_entropy(
        logits.flatten(0, 1),
        target_batch.flatten()
    )

    # Return a scalar loss tensor
    return loss


def calc_loss_batch_gpu(input_batch, target_batch, model):

    # Get the device of the model
    device = next(model.parameters()).device

    # Move tensors to the device
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    # Reuse the original loss function
    return calc_loss_batch(
        input_batch,
        target_batch,
        model
    )

    
def calc_loss_loader(data_loader, model, num_batches=None):
    # Handle an empty DataLoader
    if len(data_loader) == 0:
        return float("nan")

    # Determine how many batches to evaluate
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    if num_batches < 1:
        raise ValueError("num_batches must be positive")

    total_loss = 0.0

    # Iterate over the selected batches
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i >= num_batches:
            break

        # Calculate loss for the current batch
        loss = calc_loss_batch(
            input_batch, target_batch, model
        )

        # Accumulate batch losses
        total_loss += loss.item()

    # Return the average batch loss
    return total_loss / num_batches

def calc_loss_loader_gpu(data_loader, model, num_batches=None):

    total_loss = 0.0

    if len(data_loader) == 0:
        return float("nan")

    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):

        if i >= num_batches:
            break

        loss = calc_loss_batch_gpu(
            input_batch,
            target_batch,
            model
        )

        total_loss += loss.item()

    return total_loss / num_batches
    
#def calc_loss_loader(data_loader, model):
#    total_loss = 0.0
#
#    for input_batch, target_batch in data_loader:
#        loss = calc_loss_batch(
#            input_batch, target_batch, model
#        )
#        total_loss += loss.item()
#
#    return total_loss / len(data_loader)


def generate_text_simple(
    model, idx, max_new_tokens, context_size
):
    # Generate one token at a time
    for _ in range(max_new_tokens):

        # 1. Keep the last context_size tokens
        idx_cond = idx[:, -context_size:]

        # 2. Run the GPT forward pass
        with torch.no_grad():
            logits = model(idx_cond)

        # 3. Select logits at the last position as we are asking the GPT to gernate the next token, should be based on last position's logits
        logits = logits[:, -1, :]

        # 4. Convert logits to probabilities
        probas = torch.softmax(logits, dim=-1)

        # 5. Select the most likely token
        idx_next = torch.argmax(
            probas, dim=-1, keepdim=True
        )

        # 6. Append the new token to the sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx

def text_to_token_ids(text, tokenizer):
    # Convert text into token IDs
    encoded = tokenizer.encode(
        text,
        allowed_special={"<|endoftext|>"}
    )

    # Add batch dimension: [T] -> [1, T]
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)

    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    # Remove batch dimension: [1, T] -> [T]
    flat = token_ids.squeeze(0)

    # Convert token IDs back into text
    return tokenizer.decode(flat.tolist())

    
    
def generate_and_print_sample(
    model, tokenizer, start_context
):
    # Switch to evaluation mode
    model.eval()

    # Get the maximum context length
    context_size = model.pos_emb.weight.shape[0]

    # Convert input text into token IDs
    encoded = text_to_token_ids(
        start_context, tokenizer
    )

    # Generate text without computing gradients
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size
        )

        # Convert generated token IDs into text
        decoded_text = token_ids_to_text(
            token_ids, tokenizer
        )

        print(decoded_text.replace("\n", " "))

    # Restore training mode
    model.train()