import torch
import torch.nn as nn
import torch.nn.functional as F
import streamlit as st
import pandas as pd
import altair as alt
import os
import random
import numpy as np


# Set random seed for reproducibility
def set_seed(seed=1337):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# Set page configuration for wider layout
st.set_page_config(
    page_title="NanoGPT", layout="wide", initial_sidebar_state="expanded"
)

device = "cuda" if torch.cuda.is_available() else "cpu"

from bigram import (
    BigramLanguageModel,
    get_batch,
    estimate_loss,
    create_Bigram_model,
    train_model,
    batch_size,
    block_size,
    max_iters,
    eval_interval,
    learning_rate,
    eval_iters,
    n_embd,
)

import inspect

import tiny_attention  # the from-scratch attention example shown in Study Notes, section 15
import variants  # the model variants of the comparison section at the end of "Get into GPT"


# How to read the notation of one section (owner, 2026-11-26): each symbol with its kind and its shape in that section's own example.
# symbols: (symbol, kind, shape, English, Chinese). kind: "number", "vector", "table" or "stack" (a stack of tables, one per sequence).
NOTATION_KINDS = {
    "number": "number · 一個數字",
    "vector": "vector · 向量（一排數字）",
    "table": "table · 表（多行，每行一個向量）",
    "stack": "stack of tables · 一疊表（每個序列一張）",
}


def notation_note(symbols, think_en, think_zh):
    rows = "\n".join(
        f"| {s} | {NOTATION_KINDS[k]} | `{shape}` | {en} | {zh} |" for s, k, shape, en, zh in symbols
    )
    with st.container(border=True):
        st.markdown(
            "**How to read the notation · 怎樣讀這些符號**\n\n"
            "| Symbol · 符號 | Kind · 種類 | Shape · 形狀 | What it is | 是甚麼 |\n|---|---|---|---|---|\n"
            f"{rows}\n\n**Think about · 想着：** {think_en}  \n{think_zh}"
        )


@st.cache_data
def tiny_attention_trace():
    """The whole from-scratch example: the tables and every intermediate result of training steps 0 to 4, and one look at step 500."""
    return tiny_attention.train(later=500)

def variant_runs(n_embd, block_size, batch_size, max_iters, eval_interval, eval_iters, learning_rate):
    """The variants of the comparison section. Training lives in variants.py and its results in variant_results.json:
    the file is read when it matches these settings, and the variants are trained (several minutes) only when it does not."""
    with st.spinner("Reading the saved results of the model variants, or training them if there are none yet (about 6 minutes) · 讀取各個變體已儲存的結果；如果還沒有，就先訓練（約 6 分鐘）"):
        return variants.load_or_train(
            "data/tiny_shakespeare.txt", n_embd=n_embd, block_size=block_size, batch_size=batch_size,
            max_iters=max_iters, eval_interval=eval_interval, eval_iters=eval_iters, learning_rate=learning_rate,
        )


st.title("NanoGPT")

st.write("This is a replicate project of NanoGPT.")
youtube_url = "https://www.youtube.com/watch?v=kCc8FmEb1nY"
st.write(
    f"Source: [Let's build GPT: from scratch, in code, spelled out.]({youtube_url})"
)

st.divider()


tab1, tab2, tab3 = st.tabs(["Bigram Language Model", "Get into GPT", "Study Notes"])

with tab1:
    st.subheader("Bigram Language Model")
    st.write(
        "Bigram Language Model is a simple language model that predicts the next token based on the current token."
    )
    st.markdown("#### Let's start with the data.")
    # open the data file
    st.write("Open the data file, preview the first 1000 characters:")
    with open("data/tiny_shakespeare.txt", "r", encoding="utf-8") as file:
        text = file.read()
    with st.container(border=True):
        # print the first 1000 characters
        st.write(text[:1000])

    col1, col2 = st.columns(2)

    with col1:
        st.write("Total number of characters:")
        st.markdown(f"**{len(text)}**")

    with col2:
        st.write("Total number of unique characters:")
        st.markdown(f"**{len(set(text))}**")

    st.markdown("#### Unique Characters occur in the data:")
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    col1, col2 = st.columns(2)
    with col2:
        st.write("Vocabulary size:")
        st.markdown(f"**{vocab_size}**")
    with col1:
        st.write("Vocabulary:")
        st.markdown(chars)

    # Tokenize the data
    st.divider()
    st.markdown("#### Tokenize the data:")

    # Create a mapping from characters to integers
    st.write("Create a mapping from characters to integers:")
    s_to_i = {ch: i for i, ch in enumerate(chars)}
    i_to_s = {i: ch for i, ch in enumerate(chars)}

    # Encode the data
    # The very simple Tokenizer
    # The encode function takes a string and turns each character into its corresponding number, creating a list of numbers.
    encode = lambda string: [s_to_i[character] for character in string]
    # The decode function takes a list of numbers and turns each one back into its matching character, creating a string.
    decode = lambda indices: "".join([i_to_s[ind] for ind in indices])
    # Encode the data
    data = encode(text)
    col1, col2 = st.columns(2)
    with col1:
        st.write("Encoded data:")
        st.write(data[:10])
    with col2:
        st.write("Decoded data:")
        st.write(decode(data[:10]))

    st.divider()

    # Import the torch library
    st.markdown("#### Import the torch library")

    # torch.long means a 64-bit integer (int64)
    data = torch.tensor(encode(text), dtype=torch.long)
    col1, col2 = st.columns(2)
    with col1:
        st.write("Data Shape:")
        st.write(data.shape)
    with col2:
        st.write("Data Type:")
        st.write(data.dtype)

    st.write("Data Preview:")
    st.write(data[:100])

    st.markdown("##### Split the data into training and validation sets")

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    col1, col2 = st.columns(2)
    with col1:
        st.write("Training data:")
        st.write(train_data[:100])
        st.write(f"Decoding:\n {decode(train_data[:100].tolist())}")
    with col2:
        st.write("Validation data:")
        st.write(val_data[:100])
        st.write(f"Decoding:\n {decode(val_data[:100].tolist())}")

    st.divider()
    st.markdown("#### Create the target data")

    # Define the block size ( or context length)
    block_size = 8
    st.markdown(
        f"""
        <div style="
        font-size: 1.2rem;
        ">
            <p>Define the block size ( or context length ): <strong>{block_size}</strong> with offset by 1</p>
        """,
        unsafe_allow_html=True,
    )

    # offset by 1
    x = train_data[:block_size]
    y = train_data[1 : block_size + 1]

    with st.container(border=True):

        for t in range(block_size):
            context = x[: t + 1]
            target = y[t]
            st.write(f"When input is {context} the target is {target}")

    st.markdown(
        f"""
        <div style="
            padding: 1rem;
            border-radius: 0.5rem;
            background-color: #222;
            border-left: 4px solid #4CAF50;
            margin: 1rem 0;
        ">
            <h4>📝 Key Concepts</h4>
            <h5>Content Window (Context Length, ctx_len)</h5>
            <ul>
                <li><strong>Definition</strong>: The maximum number of tokens the model "sees" at once during training or inference.</li>
                <li><strong>Typical variable names</strong>: context_window, context_length, ctx_len (in config).</li>
                <li><strong>Example</strong>: If your context_window is 128, each training sample or prediction only attends to 128 tokens at a time.</li>
            </ul>
            <h5>Block Size</h5>
            <ul>
                <li><strong>Definition</strong>: Usually refers to the length of token sequences processed in one forward/backward pass during training.</li>
                <li><strong>Typical usage</strong>: In code, block_size often matches the context length (ctx_len), especially in GPT-style models.</li>
            </ul>
            
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("#### Batching the data")

    set_seed(1337)

    batch_size = 4  # how many independent sequences will we process in parallel?
    block_size = 8  # what is the maximum context length for predictions?

    # Helper function to get a batch of data
    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[i : i + block_size] for i in ix])
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
        return x, y

    xb, yb = get_batch("train")
    col1, col2 = st.columns(2)
    with col1:
        st.write("inputs:")
        st.write(f"xb shape: **{xb.shape}**")
        st.write(f"xb: **{xb}**")
    with col2:
        st.write("targets:")
        st.write(f"yb shape: **{yb.shape}**")
        st.write(f"yb: **{yb}**")

    # Create a container for batch information
    with st.container():
        st.write("**Batch Information:**")
        for b in range(batch_size):
            with st.expander(f"Batch {b}"):
                for t in range(block_size):
                    context = xb[b, : t + 1]
                    target = yb[b, t]
                    st.write(f"When input is {context.tolist()} the target is {target}")

    st.divider()
    st.markdown("#### Let's try to input the data into Bigram Language Model")

    import torch.nn as nn
    from torch.nn import functional as F

    st.write(
        f"Variables: B: batch_size = {batch_size}, T: context_length = {block_size}, C: vocab_size = {vocab_size}"
    )
    st.write(
        f"The current Logits shape: **torch.Size([{batch_size}, {block_size}, {vocab_size}])**, B x T x C"
    )
    st.write(
        f"and because Pytorch expects the channel dimension to be the second dimension, we need to reshape the logits and targets (B*T,C) -> torch.Size([{batch_size * block_size}, {vocab_size}])"
    )
    st.write("Uniform-prediction baseline: −ln(1/65) ≈ 4.17. The first loss depends on the initial logits.")

    st.markdown(
        f"""
                <div style="
                    padding: 1rem;
                    border-radius: 0.5rem;
                    background-color: #222;
                    border-left: 4px solid #4CAF50;
                    margin: 1rem 0;
                ">
                    <h4>📊 Understanding Logits</h4>
                    <p>Logits are the raw, unnormalized predictions from the model before any activation function is applied. In this Bigram Language Model:</p>
                    <ul>
                        <li><strong>Shape</strong>: (B,T,C) where:
                            <ul>
                                <li>B = Batch size (sequences processed in parallel)</li>
                                <li>T = Time steps (context length)</li>
                                <li>C = Vocabulary size (possible tokens)</li>
                            </ul>
                        </li>
                        <li><strong>Meaning</strong>: Each value represents the model's raw score for how likely a token is to come next</li>
                        <li><strong>Example</strong>: If logits are [2.1, -1.3, 0.5] for tokens [A,B,C], it means:
                            <ul>
                                <li>Token A has highest likelihood (2.1)</li>
                                <li>Token B has lowest likelihood (-1.3)</li>
                                <li>Token C has medium likelihood (0.5)</li>
                            </ul>
                        </li>
                    </ul>
                </div>
                """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
                <div style="
                    padding: 1rem;
                    border-radius: 0.5rem;
                    background-color: #222;
                    border-left: 4px solid #4CAF50;
                    margin: 1rem 0;
                ">
                    <h4>🤖 Bigram Language Model</h4>
                    <p>A simple but powerful language model that predicts the next token based on the current token:</p>
                    <ul>
                        <li><strong>Core Components</strong>:
                            <ul>
                                <li>Token Embedding Table: Maps each token to a vector of logits</li>
                                <li>Forward Pass: Processes input tokens to predict next tokens</li>
                                <li>Generation: Creates new text by sampling from predictions</li>
                            </ul>
                        </li>
                        <li><strong>How it Works</strong>:
                            <ul>
                                <li>Input: Takes a sequence of tokens (B,T) where B=batch size, T=context length</li>
                                <li>Embedding: Converts tokens to logits using the embedding table</li>
                                <li>Prediction: Uses these logits to predict the next token</li>
                                <li>Loss: Calculates cross-entropy loss between predictions and actual next tokens</li>
                            </ul>
                        </li>
                        <li><strong>Generation Process</strong>:
                            <ul>
                                <li>Starts with an initial context</li>
                                <li>Predicts next token using softmax probabilities</li>
                                <li>Samples from these probabilities</li>
                                <li>Appends new token and repeats</li>
                            </ul>
                        </li>
                    </ul>
                </div>
                """,
        unsafe_allow_html=True,
    )

    class BigramLanguageModelSimple(nn.Module):

        def __init__(self, vocab_size):
            super().__init__()
            # Each token directly reads off the logits for the next token from a lookup table
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):

            # idx and targets are both (B,T) where B is batch size and T is context length
            logits = self.token_embedding_table(
                idx
            )  # (B,T,C), in this case C is vocab_size

            if targets is None:
                loss = None
            else:

                # (B,T,C) -> (B*T,C)
                B, T, C = logits.shape
                logits = logits.view(B * T, C)
                # (B,T) -> (B*T)
                targets = targets.view(B * T)

                loss = F.cross_entropy(logits, targets)

            return logits, loss

        def generate(self, idx, max_new_tokens):
            # idx is (B,T) array of indices in the current context
            for _ in range(max_new_tokens):
                # Get the Predictions
                logits, loss = self(idx)
                # focus only on the last time step
                logits = logits[:, -1, :]  # becomes (B,C)
                # apply softmax to get probabilities
                probs = F.softmax(logits, dim=-1)  # (B,C)
                # sample from the distribution
                idx_next = torch.multinomial(probs, num_samples=1)  # (B,1)
                # append sampled index to the running sequence
                idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)
            return idx

    m = BigramLanguageModelSimple(vocab_size)
    out, loss = m(xb, yb)

    st.write("##### Output ")
    st.write(f"Output shape: **{out.shape}**")
    st.write(f"Loss: **{loss.item() if loss is not None else None}**")

    st.write("##### Generate the text")

    # Move idx to the same device for generation
    idx = torch.zeros((1, 1), dtype=torch.long, device=out.device)
    max_new_tokens = 100
    st.write(
        f"To Kick off the generation, we need to provide an initial idx: **{idx}** with max_new_tokens: **{max_new_tokens}**"
    )

    st.write(f"Generated text: ")
    st.write(
        f"{decode(m.generate(idx, max_new_tokens=max_new_tokens)[0].cpu().tolist())}"
    )

    st.divider()
    st.write("#### Let's create the PyTorch optimizer")
    optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3)
    st.write(f"Optimizer:")
    st.write(f" **{optimizer}**")

    batch_size = 32
    training_steps = 1000
    st.write(f"Batch size: **{batch_size}**")

    training_records = []
    with st.container():
        with st.expander("Training Records"):
            for steps in range(training_steps):

                # sample a batch of data
                xb, yb = get_batch("train")
                # evaluate the loss
                logits, loss = m(xb, yb)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                if steps % 5 == 0:
                    training_records.append({"step": steps, "loss": loss.item()})
                    st.write(f"Step {steps} loss: {loss.item()}")
                    print(f"Step {steps} loss: {loss.item()}")

    st.write("**Training Progress:**")

    # Create a line chart with axis labels and limits
    import pandas as pd

    example_df = pd.DataFrame(training_records)

    # Create Altair chart with axis limits
    chart_for_example = (
        alt.Chart(example_df)
        .mark_line()
        .encode(
            x=alt.X("step", title="Step", scale=alt.Scale(domain=[0, training_steps])),
            y=alt.Y(
                "loss", title="Loss", scale=alt.Scale(domain=[0, 8])
            ),  # Adjust these limits based on your loss range
        )
        .properties(width="container", height=400)
    )

    st.altair_chart(chart_for_example, width="stretch")

    # Add a description
    st.caption(
        "Training loss over time - lower values indicate better model performance"
    )

    st.write("##### Output")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Steps number:")
        st.write(f"**{training_steps}**")
        st.write("Loss:")
        st.write(loss.item())
    with col2:
        st.write("Generate the text")
        st.write(f"{decode(m.generate(idx, max_new_tokens=500)[0].cpu().tolist())}")

    # ------------------------------------------------------------------
    st.divider()
    st.markdown("### Let's put one more layer in the model")

    # Hyperparameters
    batch_size = 32  # How many independent sequences will we process in parallel?
    block_size = 8  # What is the maximum context length for predictions?
    max_iters = 3000  # How many iterations to train for?
    eval_interval = 300  # How often to evaluate the loss?
    learning_rate = 1e-2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_iters = 200
    n_embd = 32  # Number of embedding dimension

    # import all the functions from bigram.py
    from bigram import (
        BigramLanguageModel,
        get_batch,
        estimate_loss,
        create_Bigram_model,
        train_model,
    )

    # create the model
    model = create_Bigram_model()

    st.markdown("#### Model Configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.write("##### Hyperparameters")
        st.write(f"Batch size: {batch_size}")
        st.write(f"Block size: {block_size}")
        st.write(f"Max iters: {max_iters}")
        st.write(f"Eval interval: {eval_interval}")
        st.write(f"Learning rate: {learning_rate}")
        st.write(f"Device: {device}")
        st.write(f"Eval iters: {eval_iters}")
    with col2:
        # Print the model structure
        st.write("##### Model Structure")
        st.write(model.get_structure())

    st.markdown("#### Initial Model Evaluation")
    # Move input tensors to the same device as the model
    xb = xb.to(device)
    yb = yb.to(device)

    out, loss = model(xb, yb)

    st.write(f"Output shape: **{out.shape}**")
    st.write(f"Loss: **{loss.item() if loss is not None else None}**")

    # Move idx to the same device for generation
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    max_new_tokens = 100

    st.write(f"Initial idx: **{idx}** with max_new_tokens: **{max_new_tokens}**")

    st.write(f"Generated text: ")
    generated = model.generate(idx, max_new_tokens=max_new_tokens)
    st.write(f"Generated shape: **{generated.shape}**")
    st.write(f"Generated: **{generated}**")
    st.write(
        f"{decode(model.generate(idx, max_new_tokens=max_new_tokens)[0].cpu().tolist())}"
    )

    # ------------------------------------------------------------------

    st.markdown("### Output")
    model, training_records = train_model(
        model,
        train_data,
        val_data,
        max_iters,
        eval_interval,
        eval_iters,
        block_size,
        batch_size,
        learning_rate,
    )

    # st.markdown("#### Training Results")
    # Convert training records to DataFrame
    training_records_df = pd.DataFrame(training_records)

    # Create Altair chart with axis limits
    chart_for_training_records = (
        alt.Chart(training_records_df)
        .mark_line()
        .encode(
            x=alt.X("step", title="Step", scale=alt.Scale(domain=[0, max_iters])),
            y=alt.Y(
                "train_loss", title="Training Loss", scale=alt.Scale(domain=[0, 8])
            ),
        )
        .properties(width="container", height=400)
    )

    # Add validation loss line
    val_line = (
        alt.Chart(training_records_df)
        .mark_line(color="red")
        .encode(
            x="step",
            y="val_loss",
        )
    )

    # Combine the charts
    final_chart = chart_for_training_records + val_line

    st.altair_chart(final_chart, width="stretch")

    # Add a description
    st.caption(
        "Training and validation loss over time - lower values indicate better model performance"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("Steps number:")
        st.write(f"**{max_iters}**")
        st.write("Loss:")
        st.write(loss.item())
    with col2:
        st.write("Generate the text")
        st.write(f"{decode(model.generate(idx, max_new_tokens=500)[0].cpu().tolist())}")

    # ------------------------------------------------------------------
    st.divider()
with tab2:
    st.markdown("## Let's get into the Generative Pre-trained Transformer (GPT)")

    st.markdown("### From the training text to the math of self-attention")
    st.write(
        "Follow the two occurrences of `i` in Shakespeare's opening words, `First Cit`. "
        "One is followed by `r`, the other by `t`. Run the five examples in order to see "
        "what the bigram can learn about those two positions before we give it access to the prefix."
    )

    st.markdown("#### 1. Load the text, encode the characters, and split the data")
    st.caption("[07:52 · Read the corpus](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=472s) · "
               "[09:28 · Tokenization and train/validation split](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=568s)")
    st.code(
        '''from pathlib import Path           # Read the corpus from a file.
import torch                       # Store token IDs in tensors and train the model.
from torch import nn               # Build the trainable lookup table with nn.Embedding.
from torch.nn import functional as F  # Use F.cross_entropy to score predictions.

# Read the whole play collection as one string, including spaces and line breaks.
text = Path("data/tiny_shakespeare.txt").read_text(encoding="utf-8")
# Preview the opening nine characters and count all positions, including repeated letters.
print(text[:9], len(text))
# Keep one copy of each character and sort them so the numbering is repeatable.
chars = sorted(set(text))
# Count the alphabet. Here V is 65, so valid character IDs run from 0 to 64.
V = len(chars)
# Pair each character with its index in chars. For example, stoi["i"] is 47.
stoi = {ch: i for i, ch in enumerate(chars)}

# Define the conversion from a string to a list of character IDs.
def encode(s):
    # Look up each character in order, keeping repeated characters and spaces.
    return [stoi[ch] for ch in s]

# Define the reverse conversion so predictions can be read as text.
def decode(ids):
    # Look up the character at each ID and join the characters with no separator.
    return "".join(chars[i] for i in ids)

# Try the first nine characters, "First Cit", before encoding the full corpus.
ids = encode(text[:9])
# Show the IDs beside the recovered text to check the round trip by eye.
print(ids, decode(ids))
# Store one integer per character. torch.long is the index type used below.
data = torch.tensor(encode(text), dtype=torch.long)
# Use the first 90% of the positions for training.
cut = int(0.9 * len(data))
# Reserve the final passage for validation so its next-character answers stay unseen during training.
train, val = data[:cut], data[cut:]''',
        language="python",
    )
    st.write(f"**Round trip**  `{text[:9]}` → `{encode(text[:9])}` → `{decode(encode(text[:9]))}`.")
    st.info(
        "**Remember · An ID is an address.** The sorted alphabet assigns both occurrences "
        "of `i` the same ID. Changing the numbering consistently would still recover the "
        "same text. Encoding and decoding here are dictionary lookups with no training step."
    )

    st.markdown("#### 2. Build context windows and batch the targets")
    st.caption("[14:27 · Context length and the data loader](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=867s)")
    st.code(
        '''# Take four windows together, with eight input positions in each.
B, T = 4, 8
# Build windows within whichever split we pass in, using one starting index per row.
def get_windows(split_data, starts):
    # Take T consecutive IDs from each start and stack them into [B, T].
    xb = torch.stack([split_data[i:i + T] for i in starts])
    # Move each window one character forward to get the correct answers.
    yb = torch.stack([split_data[i + 1:i + T + 1] for i in starts])
    # Keep each input row paired with its shifted target row.
    return xb, yb

# Choose four starting positions. Fixing them makes this example repeatable.
starts = [0, 9, 18, 27]
# Build four pairs of windows, including the row that begins with "First Ci".
xb, yb = get_windows(train, starts)
# Row 0 decodes to input "First Ci" and target "irst Cit". Each pair is one question.
print(decode(xb[0].tolist()), decode(yb[0].tolist()))''',
        language="python",
    )
    st.markdown(
        "The first input is `First Ci` and its target is `irst Cit`. At index 1, "
        "the available prefix is `Fi` and the target is `r`. At index 7, the prefix is "
        "`First Ci` and the target is `t`. We need nine characters to make eight pairs. "
        "`B = 4` counts independent text windows, `T = 8` counts positions in each window, "
        "and lower-case `t` selects one position. Both `xb` and `yb` have shape `[4, 8]`. "
        "The loss will score all 32 answers. Each row keeps its own context."
    )
    st.caption(
        "Training variant · Sample fresh starts with torch.randint(len(train) - T, (B,)). "
        "For validation, draw windows entirely inside val and measure loss without updating the weights."
    )

    st.markdown("#### 3. Look up bigram logits and measure the first loss")
    st.caption("[22:11 · Bigram predictions and loss](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1331s)")
    st.code(
        '''# First V: one row per current character. Second V: one score per possible next character.
# bigram.weight starts with 65 × 65 = 4,225 random, trainable numbers.
bigram = nn.Embedding(V, V)
# Each ID selects its row. Both occurrences of "i" select row 47, giving the same 65 scores.
# For the whole batch, [4, 8] IDs become [4, 8, 65] raw scores (logits).
logits = bigram(xb)
# Flatten to 32 scorecards and 32 correct IDs. Cross-entropy averages the loss over those pairs.
loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
# Read the scalar loss before making any changes to the weights.
print(loss.item())''',
        language="python",
    )
    st.markdown(
        "Each row of this trainable table contains 65 next-character scores. Both occurrences "
        "of `i` read exactly the same row, even though their correct answers differ. "
        "Cross-entropy averages `−ln(probability of the actual next character)` across the "
        "32 positions. Equal scores give a loss of `ln(65) ≈ 4.17`. A randomly initialized "
        "table can give a different first loss. At this point we have measured the prediction "
        "error and the table still contains its initial weights."
    )

    st.markdown("#### 4. Sample from the untrained bigram")
    st.caption("[28:54 · Generate from the model](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1734s)")
    st.code(
        '''# Encode "Fi". The outer list makes one batch row, so the prompt has shape [1, 2].
prompt = torch.tensor([encode("Fi")], dtype=torch.long)
# Generate without tracking gradients. The table still holds its random initial scores.
with torch.no_grad():
    # Keep every batch row, its last position ("i"), and all 65 next-character scores.
    scores = bigram(prompt)[:, -1, :]
    # Convert the 65 scores into probabilities that sum to one for this row.
    probs = scores.softmax(dim=-1)
    # Draw one character ID using those probabilities. The result has shape [1, 1].
    next_id = torch.multinomial(probs, num_samples=1)
    # Append along the time axis (dim=1), extending the prompt from two IDs to three.
    prompt = torch.cat((prompt, next_id), dim=1)
# Take the first batch row, turn its IDs into a Python list, and decode all three characters.
print(decode(prompt[0].tolist()))''',
        language="python",
    )
    st.caption(
        "Sampling can give a different third character on each draw. The greedy variant "
        "uses scores.argmax(dim=-1, keepdim=True) to pick the highest-scoring ID. "
        "To keep writing, repeat the prediction with the appended ID. Sampling already works "
        "before training because softmax converts even these initial scores into probabilities."
    )

    st.markdown("#### 5. Train on fresh batches and check validation loss")
    st.caption("[34:53 · Train the bigram](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2093s) · "
               "[38:00 · Move to a training script](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2280s)")
    st.code(
        '''# AdamW will adjust the lookup table. lr sets the scale of each update.
optimizer = torch.optim.AdamW(bigram.parameters(), lr=0.001)
# Keep this walkthrough short. Each iteration is one optimizer update.
for step in range(100):
    # Pick B fresh starts, each with enough room for the final target.
    starts = torch.randint(len(train) - T, (B,))
    # Fetch the input IDs and the actual next characters at those starts.
    xb, yb = get_windows(train, starts)
    # Look up the current scores for this batch.
    logits = bigram(xb)
    # Compare all B*T score vectors with their matching target IDs.
    loss = F.cross_entropy(logits.reshape(-1, V), yb.reshape(-1))
    # Clear old gradients so this step uses only the current batch.
    optimizer.zero_grad()
    # Compute how changing each weight would affect the loss.
    loss.backward()
    # Update the table once using those gradients.
    optimizer.step()

# Measure predictions on held-out text without recording gradients.
with torch.no_grad():
    # Sample windows from the validation split, using the same B and T.
    vx, vy = get_windows(val, torch.randint(len(val) - T, (B,)))
    # Turn the held-out input IDs into scores using the updated table.
    val_logits = bigram(vx)
    # Score the held-out answers. This is an estimate from one batch.
    val_loss = F.cross_entropy(val_logits.reshape(-1, V), vy.reshape(-1))
    # Display validation loss in the same units as training loss.
    print(val_loss.item())''',
        language="python",
    )
    st.write(
        "The lecture's training script averages losses over several batches to make the "
        "estimate less noisy. Run the sampling example again to use the updated probabilities. "
        "Training can teach row 47 that several letters follow `i`. Both occurrences "
        "of `i` still read that exact row. How could the preceding characters change the prediction?"
    )
    st.divider()

    st.markdown("### Preview of self-attention: the mathematical trick")
    st.caption("[42:13 · Average the visible prefix](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2533s) · "
               "[47:11 · Write the same operation as a matrix multiplication](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2831s) · "
               "[51:54 · Version 2](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3114s) · "
               "[54:42 · Version 3, with softmax](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3282s)")
    st.info(
        "**This part is a preview, not yet the real mechanism.** Every position averages what came before it, "
        "written three ways: two loops, one matrix multiplication, and a softmax. All three give the same numbers. "
        "The real mechanism, where the weights are computed from the tokens, starts further down under "
        "“Self-attention: the real mechanism”."
    )
    notation_note(
        [
            ("`x`", "stack", "(4, 8, 2)", "4 windows; each is a table of 8 positions with 2 features", "4 個視窗；每個是一張表，8 個位置、每個位置 2 個特徵"),
            ("`x[0]`", "table", "(8, 2)", "the first window: one row per position", "第一個視窗：每個位置一行"),
            ("`x[0, 1]`", "vector", "(2,)", "position 1 of that window: its 2 features", "該視窗的位置 1：它的 2 個特徵"),
            ("`x[0, 1, 0]`", "number", "()", "the first feature of that position", "該位置的第一個特徵"),
            ("`xbow`", "stack", "(4, 8, 2)", "same shape as `x`; row `t` of each table is the mean of rows `0` to `t`", "形狀與 `x` 相同；每張表的第 `t` 行是第 `0` 至 `t` 行的平均"),
        ],
        "Every index you write takes one dimension away: stack → table → vector → number. The averaging runs down the rows of one table and never mixes two windows.",
        "每寫一個索引，就少一個維度：一疊表 → 表 → 向量 → 數字。平均只在同一張表的各行之間進行，不會混合兩個視窗。",
    )
    st.markdown(
        "Start with a toy tensor `x[B,T,C]`. Here `B=4` and `T=8` still mean windows and positions. "
        "Now `C=2` means two features at each position. The video uses random feature vectors so we "
        "can work out how positions exchange information. At position `t`, include positions "
        "`0` through `t` from that same window. For scalar values `[2, 6, 10]`, the prefix means "
        "are `[2, 4, 6]`. For vectors, do that same calculation for each feature."
    )

    # consider the following toy example
    torch.manual_seed(42)
    B, T, C = 4, 8, 2
    x = torch.randn(B, T, C)

    # print the shape of the tensor
    st.write(f"x shape: **{x.shape}**")

    st.markdown(
        """
                ##### Each output is the mean of the input vectors up to that position
                ```python
                # Four windows, eight positions per window, two feature coordinates per position.
                B, T, C = 4, 8, 2
                # Use the same toy features on each run of the example.
                torch.manual_seed(42)
                # Stand in for the feature vectors that a language model would supply.
                x = torch.randn(B, T, C)
                # Allocate one output feature vector for every input position.
                xbow = torch.zeros((B, T, C))
                # Work on each window independently.
                for b in range(B):
                    # Visit each position in the current window.
                    for t in range(T):
                        xprev = x[b,:t+1]  # (t+1, C), including the current position
                        # Average over positions, keeping a separate mean for each feature.
                        xbow[b,t] = torch.mean(xprev, 0)
                ```
                """
    )
    xbow = torch.zeros((B, T, C))
    for b in range(B):
        for t in range(T):
            xprev = x[b, : t + 1]  # (t+1, C)
            xbow[b, t] = torch.mean(xprev, 0)

    st.write(
        f"At the second position, the first feature is the mean of {x[0, 0, 0]:.4f} "
        f"and {x[0, 1, 0]:.4f}, giving {xbow[0, 1, 0]:.4f}. The second feature is averaged the same way."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.write("x[0]:")
        st.write(x[0])
    with col2:
        st.write("xbow[0]:")
        st.write(xbow[0])

    st.markdown(
        """
**How to read `x[0]` and `xbow[0]`.** `x` has shape `[4, 8, 2]`: 4 windows, 8 positions in each, 2 features per position.
`x[0]` is the first window on its own: 8 rows (positions 0 to 7) and 2 columns (the two features).
`xbow[0]` has the same shape. Row `t` of `xbow[0]` is the mean of rows `0` to `t` of `x[0]`:

- Row 0 is copied unchanged: the mean of one row is that row.
- Row 1 is the mean of rows 0 and 1.
- Row 7 is the mean of all eight rows.

`bow` stands for “bag of words”: an average keeps what the earlier positions contain and forgets their order.

**This is the simplest form of attention.** Position `t` gathers information from the positions it may see
(`0` to `t`) and gives each of them the same weight, `1/(t+1)`. It never reads a later position.
Self-attention keeps exactly this shape and changes one thing: the weights are computed from the tokens
instead of being equal. The lecture calls averaging the weakest form of aggregation.
"""
    )

    with st.expander("Worked example · Why the two i positions can carry different context"):
        st.code(
            '''# Give each character two features so we can work through the average by hand.
D = 2
# Start a fresh table with 65 rows and two trainable features per row.
token_embedding = nn.Embedding(V, D)
# Return to the fixed opening phrase after sampling random training batches.
example_ids = torch.tensor(encode("First Ci"), dtype=torch.long)
# Look up one two-feature vector for each of its eight positions.
features = token_embedding(example_ids)
# Compare the two "i" positions. Looking up row 47 twice gives True.
print(torch.equal(features[1], features[7]))
# Select "Fi". Average across its two positions (dim=0), keeping both feature coordinates.
first_i = features[:2].mean(dim=0)
# At the second "i", all eight positions in "First Ci" are visible. Average them the same way.
last_i = features[:8].mean(dim=0)''',
            language="python",
        )
        st.markdown(
            "Before mixing, the two `i` vectors are identical. A prefix mean can give them "
            "different representations because each position reads a different set of vectors. "
            "For a hand calculation, suppose `F = [2, 0]` and `i = [0, 4]`. At the first "
            "`i`, the mean is `[1, 2]`. The following `r` contributes nothing. "
            "This average gives each visible position equal weight. Self-attention later learns "
            "how much each visible position contributes."
        )
        st.info(
            "**Remember · Read the last dimension.** The bigram's `Embedding(65, 65)` returns "
            "vocabulary scores. Here `Embedding(65, 2)` gives every character two features. "
            "The prefix mean operates on those features. The random tensor in the lecture "
            "lets us practice the same operation with no lookup table."
        )

    st.write(
        "but this is not efficient, we can use the matrix multiplication to get the same result"
    )
    st.subheader("Let's introduce the masked matrix by `torch.tril`")
    st.markdown(
        "Read the three rows of `b` as three positions. In `c = a @ b`, row `t` of `c` is a weighted sum "
        "of the rows of `b`, and row `t` of `a` holds the weights. The three stages below use the same `b` "
        "(seed 42, as in the lecture), so only `a` changes."
    )
    st.markdown("##### Stage 1 · all ones: every row of `c` is the sum of all rows of `b`")
    notation_note(
        [
            ("`a`", "table", "(3, 3)", "the weights: row `t` says how much of each row of `b` goes into row `t` of `c`", "權重：第 `t` 行說明 `b` 的每一行各取多少，放進 `c` 的第 `t` 行"),
            ("`b`", "table", "(3, 2)", "the data being mixed: 3 positions, 2 numbers each", "被混合的資料：3 個位置，每個 2 個數字"),
            ("`c`", "table", "(3, 2)", "the result `a @ b`, the same shape as `b`", "結果 `a @ b`，形狀與 `b` 相同"),
        ],
        "Read `a` one row at a time: each row is a recipe for one row of `c`. `(3, 3) @ (3, 2)` gives `(3, 2)`. Nothing here is learned yet.",
        "一次讀 `a` 的一行：每一行是 `c` 其中一行的配方。`(3, 3) @ (3, 2)` 得到 `(3, 2)`。這裏還沒有任何東西是學出來的。",
    )
    st.markdown(
        """
        ```python
        torch.manual_seed(42)
        a = torch.ones(3,3)
        b = torch.randint(0,10,(3,2)).float()
        c = a @ b

        ```
        """
    )
    torch.manual_seed(42)
    a = torch.ones(3, 3)
    b = torch.randint(0, 10, (3, 2)).float()
    c = a @ b

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("a:")
        st.write(a)
    with col_b:
        st.write("b:")
        st.write(b)
    with col_c:
        st.write("c:")
        st.write(c)

    st.markdown(
        "Every weight is 1, so position 0 also adds in positions 1 and 2: it reads its own future."
    )

    st.markdown("##### Stage 2 · `torch.tril`: row `t` of `c` is the sum of rows `0` to `t` of `b`")
    notation_note(
        [
            ("`a`", "table", "(3, 3)", "the same weights with zeros above the diagonal: a 0 in row `t`, column `j` means position `t` does not read position `j`", "同一張權重表，對角線以上改成 0：第 `t` 行、第 `j` 欄是 0，表示位置 `t` 不讀位置 `j`"),
            ("`a[1]`", "vector", "(3,)", "`[1, 1, 0]`: position 1 reads positions 0 and 1, not position 2", "`[1, 1, 0]`：位置 1 讀位置 0 和 1，不讀位置 2"),
            ("`c`", "table", "(3, 2)", "running sums: row `t` adds rows `0` to `t` of `b`", "累計和：第 `t` 行是 `b` 第 `0` 至 `t` 行的總和"),
        ],
        "Rows are the readers and columns are the ones being read. One weight is always one number; a row of weights is a vector.",
        "行是「誰在讀」，欄是「讀誰」。一個權重永遠是一個數字；一行權重是一個向量。",
    )
    st.markdown(
        """
        ```python
        torch.manual_seed(42)
        a = torch.tril(torch.ones(3,3))  # keep the lower triangle, set the rest to 0
        b = torch.randint(0,10,(3,2)).float()
        c = a @ b

        ```
        """
    )
    torch.manual_seed(42)
    a = torch.tril(torch.ones(3, 3))
    b = torch.randint(0, 10, (3, 2)).float()
    c = a @ b

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("a:")
        st.write(a)
    with col_b:
        st.write("b:")
        st.write(b)
    with col_c:
        st.write("c:")
        st.write(c)

    st.markdown(
        "The mask picks the right rows: no position reads a later one. But `c` holds running **sums** "
        "(`2`, then `2 + 6 = 8`, then `2 + 6 + 6 = 14` in the first column), and a sum is not an average."
    )

    st.markdown("##### Stage 3 · divide each row by its sum: row `t` of `c` is the average of rows `0` to `t` of `b`")
    notation_note(
        [
            ("`torch.sum(a, 1, keepdim=True)`", "table", "(3, 1)", "one number per row, kept as a column: 1, 2, 3", "每行一個數字，保持成一欄：1、2、3"),
            ("`a`", "table", "(3, 3)", "after the division every row sums to 1: `[1, 0, 0]`, `[1/2, 1/2, 0]`, `[1/3, 1/3, 1/3]`", "相除之後每行總和為 1：`[1, 0, 0]`、`[1/2, 1/2, 0]`、`[1/3, 1/3, 1/3]`"),
            ("`c`", "table", "(3, 2)", "running averages: row `t` is the mean of rows `0` to `t` of `b`", "累計平均：第 `t` 行是 `b` 第 `0` 至 `t` 行的平均"),
        ],
        "`(3, 1)` is a column of 3 numbers; `(3,)` is a plain row of 3 numbers. The shape decides whether each row or each column gets divided.",
        "`(3, 1)` 是一欄 3 個數字；`(3,)` 是一排 3 個數字。形狀決定被除的是每一行還是每一欄。",
    )

    st.markdown(
        """
        ```python
        torch.manual_seed(42)
        a = torch.tril(torch.ones(3,3))
        a = a / torch.sum(a,1,keepdim=True)  # give each visible position equal weight
        b = torch.randint(0,10,(3,2)).float()
        c = a @ b

        ```
        """
    )
    torch.manual_seed(42)
    a = torch.tril(torch.ones(3, 3))
    a = a / torch.sum(a, 1, keepdim=True)
    b = torch.randint(0, 10, (3, 2)).float()
    c = a @ b

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("a:")
        st.write(a)
    with col_b:
        st.write("b:")
        st.write(b)
    with col_c:
        st.write("c:")
        st.write(c)

    st.markdown(
        """
**Why the mask holds fractions.** `torch.sum(a, 1)` adds along dimension 1, that is, across each row: the row sums are
`1`, `2`, `3`, the number of ones in each row. Dividing row `t` by its own sum turns the rows into `[1, 0, 0]`,
`[1/2, 1/2, 0]`, `[1/3, 1/3, 1/3]`. Each row now sums to 1, so `a @ b` gives running **averages**:
`2`, then `(2 + 6) / 2 = 4`, then `(2 + 6 + 6) / 3 = 4.667`. This division is the only reason the mask is not just zeros and ones.

**Why `keepdim=True`.** It keeps the sums as a column of shape `(3, 1)`, so broadcasting divides row `i` by sum `i`.
Without it the sums have shape `(3,)` and line up with the columns: column `j` is divided by sum `j`, the rows
no longer sum to 1, and nothing warns you.
"""
    )

    st.markdown("#### The same matrix at full size: `weights` (the lecture calls it `wei`) and `xbow2`")
    notation_note(
        [
            ("`weights`", "table", "(8, 8)", "`T × T` with no window dimension: one table of averaging weights", "`T × T`，沒有視窗這個維度：一張平均用的權重表"),
            ("`x`", "stack", "(4, 8, 2)", "the same toy input as above: 4 tables", "與上面相同的輸入：4 張表"),
            ("`xbow2`", "stack", "(4, 8, 2)", "`weights @ x`: each of the 4 tables mixed by the same weights", "`weights @ x`：4 張表各自用同一組權重混合"),
            ("`xbow2[0]`", "table", "(8, 2)", "the result for the first window", "第一個視窗的結果"),
        ],
        "`weights` is one table and `x` is a stack of 4. PyTorch uses the one table for every table of the stack, so all windows share the same weights.",
        "`weights` 是一張表，`x` 是 4 張表疊在一起。PyTorch 把這一張表用在每一張上，所以所有視窗共用同一組權重。",
    )

    st.markdown(
        """
        ```python
        weights = torch.tril(torch.ones(T,T))
        weights = weights / torch.sum(weights,1,keepdim=True)
        
        xbow2 = weights @ x 
        ```
        """
    )
    weights = torch.tril(torch.ones(T, T))
    weights = weights / torch.sum(weights, 1, keepdim=True)
    st.write("weights:")
    st.write(weights)

    st.write(
        "Now we can use the masked matrix to get the same result as the previous example"
    )

    xbow2 = weights @ x  # (T, T) @ (B, T, C) -> (B, T, C)
    col1, col2 = st.columns(2)
    with col1:
        st.write("xbow2:")
        st.write(xbow2[0])
    with col2:
        st.write("xbow:")
        st.write(xbow[0])

    st.write(
        f"Checking by torch.allclose(xbow, xbow2): **{torch.allclose(xbow, xbow2)}**"
    )

    st.markdown(
        """
**The shapes PyTorch needs.** `weights` is `(T, T)` and `x` is `(B, T, C)`. A matrix product works on the last two
dimensions and treats the earlier ones as a batch. `weights` has no batch dimension, so PyTorch adds one, `(1, T, T)`,
and repeats it for every window:

```
weights @ x :  (T, T) @ (B, T, C)  ->  (B, T, T) @ (B, T, C)  ->  (B, T, C)
```

The order matters. In `weights @ x` the `T` columns of `weights` meet the `T` rows of `x`, so positions are mixed.
`x @ weights` would try to match `C` against `T` and fail. One multiplication replaces both loops.
"""
    )

    st.markdown("#### Softmax also did the job:")
    notation_note(
        [
            ("`visible`", "table", "(8, 8)", "True where reading is allowed: the lower triangle", "允許讀取的位置是 True：下三角"),
            ("`scores`", "table", "(8, 8)", "0 where allowed, `-inf` where hidden; a score may be any number", "允許的位置是 0，遮住的位置是 `-inf`；分數可以是任何數"),
            ("`weights`", "table", "(8, 8)", "softmax of each row: numbers between 0 and 1, and each row sums to 1", "每一行做 softmax：數字介乎 0 與 1 之間，每行總和為 1"),
            ("`xbow3`", "stack", "(4, 8, 2)", "`weights @ x`, equal to `xbow2`", "`weights @ x`，與 `xbow2` 相等"),
        ],
        "Keep scores and weights apart. A score can have any size and sign. Only after softmax does a row become shares between 0 and 1.",
        "把分數和權重分開看。分數可以是任何大小、任何正負；做完 softmax，一行才變成 0 與 1 之間的比例。",
    )

    st.markdown(
        """
        ```python
        # A lower triangle marks the current and earlier positions in each row.
        visible = torch.ones(T, T, dtype=torch.bool).tril()
        # Give all positions equal starting scores, then hide only future columns.
        scores = torch.zeros(T, T).masked_fill(~visible, float('-inf'))
        # Each visible prefix now shares one unit of weight equally.
        weights = F.softmax(scores, dim=-1)

        ```
        """
    )

    pre_weights1 = torch.ones(T, T, dtype=torch.bool).tril()
    pre_weights2 = torch.zeros(T, T).masked_fill(~pre_weights1, float("-inf"))
    weights3 = F.softmax(pre_weights2, dim=-1)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.write("Masked Matrix:")
        st.write(pre_weights1)
    with col_b:
        st.write("Converted to -inf:")
        st.write(pre_weights2)
    with col_c:
        st.write("Softmax:")
        st.write(weights3)

    xbow3 = weights3 @ x  # (T, T) @ (B, T, C) -> (B, T, C)
    col1, col2 = st.columns(2)
    with col1:
        st.write("xbow3:")
        st.write(xbow3[0])
    with col2:
        st.write("xbow2:")
        st.write(xbow2[0])

    st.write(
        f"Checking by torch.allclose(xbow2, xbow3): **{torch.allclose(xbow2, xbow3)}**"
    )

    st.markdown(
        """
**Why softmax gives the same weights.** Softmax turns each score into `e^score` and divides by the row's total.
A score of `0` becomes `e^0 = 1` and a score of `-inf` becomes `0`, so row `t` again holds `1/(t+1)` for positions
`0` to `t` and `0` for the future.

**Why write it this way, if the numbers are the same?** Because the two jobs are now separate. The mask says *who may be read*,
and stays fixed. The scores say *how much*, and nothing forces them to stay at 0. Replace the zeros with numbers computed
from the tokens, and the weights differ from sentence to sentence. That replacement is self-attention.

**So what is the mathematical trick?** A lower-triangular matrix whose rows sum to 1, multiplied from the left, makes every
position take a weighted average of itself and the positions before it, for the whole batch at once. The rest is choosing
PyTorch operations that build that matrix in the right shape: `tril` for the mask, a row-wise division or a softmax for the
weights, and broadcasting for the batch.
"""
    )

    st.divider()
    st.markdown("### Self-attention: the real mechanism")
    st.caption("[1:02:00 · Version 4: self-attention](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3720s)")
    st.info(
        "**The preview ends here.** Above, every earlier position got the same weight. From here the weights are "
        "computed from the tokens themselves, with queries, keys and values."
    )

    st.markdown("#### Final Version: Self-Attention")
    notation_note(
        [
            ("`x`", "stack", "(4, 8, 32)", "4 windows, 8 positions, 32 numbers per position", "4 個視窗、8 個位置、每個位置 32 個數字"),
            ("`key`, `query`, `value`", "table", "(16, 32)", "three rule tables (each layer's own numbers): 32 numbers in, 16 out; the model keeps and trains them", "三張規則表（每層自己的數字）：輸入 32 個數字，輸出 16 個；模型記住並訓練它們"),
            ("`k`, `q`, `v`", "stack", "(4, 8, 16)", "the results: one 16-number vector per position, recomputed from `x` every time", "結果：每個位置一個 16 個數字的向量，每次由 `x` 重新算出"),
            ("`weights`", "stack", "(4, 8, 8)", "for each window, one number per pair (who reads, who is read); after softmax each row sums to 1", "每個視窗裏，每一對（誰在讀、讀誰）一個數字；softmax 後每行總和為 1"),
            ("`output`", "stack", "(4, 8, 16)", "`weights @ v`: one new 16-number vector per position", "`weights @ v`：每個位置一個新的 16 個數字的向量"),
        ],
        "`key` is a rule and `k` is what that rule makes of `x`. The variable `weights` holds attention shares here; it is a different thing from the weight tables inside `key`, `query` and `value`.",
        "`key` 是規則，`k` 是這條規則由 `x` 算出來的結果。這裏的變數 `weights` 存的是注意力的比例，與 `key`、`query`、`value` 裏面的權重表是兩樣東西。",
    )

    st.markdown(
        """
        <div style="
            padding: 1.5rem;
            border-radius: 0.5rem;
            background-color: #1E1E1E;
            border-left: 4px solid #FFD700;
            margin: 1rem 0;
        ">
            <h3 style="color: #FFD700; margin-top: 0;">🧠 Understanding Self-Attention</h3>
            <h4 style="color: #4CAF50;">What is Self-Attention?</h4>
            <p>Self-attention is a mechanism that allows a model to weigh the importance of different words in a sequence when making predictions. Think of it as the model's ability to "pay attention" to different parts of the input when processing each word.</p>
            <h4 style="color: #4CAF50;">Key Components:</h4>
            <ul>
                <li><strong>Query (Q)</strong>: What we're looking for</li>
                <li><strong>Key (K)</strong>: What we're matching against</li>
                <li><strong>Value (V)</strong>: The actual content we want to retrieve</li>
            </ul>
            <h4 style="color: #4CAF50;">How it Works:</h4>
            <ol>
                <li>Each word gets transformed into three vectors: Query, Key, and Value</li>
                <li>Query vectors are compared with Key vectors to get attention scores</li>
                <li>Softmax is applied to get attention weights (probabilities)</li>
                <li>These weights are used to combine Value vectors</li>
            </ol>
            <h4 style="color: #4CAF50;">Mathematical Process:</h4>
            <p>1. Calculate attention scores: Q × K^T</p>
            <p>2. Divide scores by √head_size, mask future positions, then take softmax across source positions.</p>
            <p>3. Multiply each value vector by its attention weight and sum across source positions.</p>
            <h4 style="color: #4CAF50;">Benefits:</h4>
            <ul>
                <li>Captures long-range dependencies</li>
                <li>Parallel processing of all words</li>
                <li>Dynamic weighting of importance</li>
                <li>Each position can read its visible prefix within the model's context window.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("Previous Version:")
    st.markdown(
        """
        ```python
        
        # Start with equal scores. A learned head replaces these zeros with scaled Q–K dot products.
        scores = torch.zeros(T, T)
        # Keep the diagonal and the earlier positions.
        visible = torch.ones(T, T, dtype=torch.bool).tril()
        # Normalize each row across its visible source positions.
        weights = scores.masked_fill(~visible, float('-inf')).softmax(dim=-1)

        ```
        """
    )
    st.write("Single Head Self-Attention:")

    st.markdown(
        """
        ```python
        torch.manual_seed(1337)
        B,T,C = 4,8,32 # batch, time-steps (sequence length), channels (embedding dim)
        x = torch.randn(B,T,C)
        
        # Single Head Self-Attention
        # The query at t matches keys at positions 0 through t.
        # The resulting weights mix the values at those positions.


        head_size = 16 # aka d_k
        key   = nn.Linear(C, head_size, bias=False)
        query = nn.Linear(C, head_size, bias=False)
        value = nn.Linear(C, head_size, bias=False)
        
        k = key(x) # (B,T,16)
        q = query(x) # (B,T,16)
        v = value(x) # (B,T,16)
        
        weights = q @ k.transpose(-2,-1) # (B,T,16) @ (B,16,T) -> (B,T,T)
        weights = weights * (head_size ** -0.5) # scale the weights
        tril = torch.tril(torch.ones(T, T))
        weights = weights.masked_fill(tril == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        
        # Times the weights by the value
        output = weights @ v # (B,T,T) @ (B,T,16) -> (B,T,16)

        ```
        """
    )
    st.markdown(
        """
        Why still pass `C`?
        - `nn.Linear(in_features=C, out_features=head_size)` says: "each token's C-dimensional embedding comes in, and I will project it to head_size." These three projections are learned and different – that's why we create three layers.

        `head_size`
        - The dimension per attention head (d_k in the paper). In multi-head attention the model splits the full embedding `(C = n_heads × head_size`) into several smaller subspaces, runs attention in parallel, then concatenates the heads back together. Here you are implementing one head with `d_k = 16`.

        `bias=False`
        - Removes the additive bias vector. It slightly simplifies the math and matches many reference implementations. (Nothing stops you from leaving `bias=True`; it usually does not change quality much.)
        
        """,
        unsafe_allow_html=True,
    )

    torch.manual_seed(1337)  # as in the code shown above, so these numbers do not depend on earlier sections
    B, T, C = 4, 8, 32  # batch, time-steps (sequence length), channels (embedding dim)
    x = torch.randn(B, T, C)

    # Single Head Self-Attention
    head_size = 16
    key = nn.Linear(C, head_size, bias=False)
    query = nn.Linear(C, head_size, bias=False)
    value = nn.Linear(C, head_size, bias=False)

    k = key(x)  # (B,T,16)
    q = query(x)  # (B,T,16)
    v = value(x)  # (B,T,16)

    import math

    weights_1 = q @ k.transpose(-2, -1)  # (B,T,16) @ (B,16,T) -> (B,T,T)
    weights_2 = weights_1 * (head_size**-0.5)  # scale the weights
    tril = torch.tril(torch.ones(T, T))
    weights_3 = weights_2.masked_fill(tril == 0, float("-inf"))
    weights_4 = F.softmax(weights_3, dim=-1)

    output = weights_4 @ v  # (B,T,T) @ (B,T,16) -> (B,T,16)

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.write("q @ k.transpose(-2, -1):")
        st.write(f"shape: {weights_1.shape}")
        st.write(weights_1[0])
    with col_b:
        st.write("scale:")
        st.write(f"shape: {weights_2.shape}")
        st.write(weights_2[0])
    with col_c:
        st.write("masked_fill:")
        st.write(f"shape: {weights_3.shape}")
        st.write(weights_3[0])
    with col_d:
        st.write("softmax:")
        st.write(f"shape: {weights_4.shape}")
        st.write(weights_4[0])

    st.write("output:")
    st.write(f"shape: {output.shape}")
    st.write(output[0])
    st.markdown(
        """
        #### Notes from [Andrej Karpathy's Notebook](https://colab.research.google.com/drive/1JMLa53HDuA-i7ZBmqV7ZnA3c_fvtXnx-?usp=sharing&authuser=2#scrollTo=h5hjCcLDr2WC):
        - **Attention is a communication mechanism. Can be seen as nodes in a directed graph looking at each other and aggregating information with a weighted sum from all nodes that point to them, with data-dependent weights.**
            - Attention = message-passing on a directed graph
            
            Think of the sequence positions (tokens, image patches, audio frames …) as nodes.
            For every query token tᵩ we compute weights to every key token tₖ.
            softmax turns those weights into a probability distribution, and the output for tᵩ is a weighted sum of the value vectors it "listens to".
            Graphically:

            ```
            t0  t1  t2  t3
            |↘ ↓  ↙|
            |  ↘↓↙ |
            t0' t1' t2' t3'   (primes are the new, context-aware vectors)
            ```
            Because the weights depend on the input itself, the graph is data-dependent and can change from batch to batch or even from token to token.
        - **There is no notion of space. Attention simply acts over a set of vectors. This is why we need to positionally encode tokens.**
            - Unlike a convolution, attention does not come with baked-in locality or a fixed coordinate system.
            All tokens are treated as an unordered set of vectors of length C.
            That's enormously flexible (you can connect any two positions), but the model now has no idea which token is first, second, ….
        - **Each example across batch dimension is of course processed completely independently and never "talk" to each other**
        - **In an "encoder" attention block just delete the single line that does masking with `tril`, allowing all tokens to communicate. This block here is called a "decoder" attention block because it has triangular masking, and is usually used in autoregressive settings, like language modeling.**
            - When do we want tokens to "talk to each other"?
            
                - **Analysis / understanding tasks**

                Sentiment analysis, question answering, image classification, protein-fold prediction …

                Full-context encoder attention captures long-distance cues (negation, object relationships, residue interactions).

                - **Generative tasks**

                Language modelling, audio generation, code completion …

                **Need causal masking to uphold the autoregressive factorisation**
                $$
                P(x₁,…,xₜ) = ∏ₜ P(xₜ | x₁…xₜ₋₁).
                $$

                - **Hybrid tasks**

                Translation, summarisation use an encoder (full context) feeding a decoder (causal) with an extra cross-attention bridge so the generated output can still consult the entire source.
        - **"self-attention" just means that the keys and values are produced from the same source as queries. In "cross-attention", the queries still get produced from x, but the keys and values come from some other, external source (e.g. an encoder module)**
            - Self-attention vs. cross-attention
            
            Self-attention Queries, keys, and values all originate from the same sequence (the encoder's input, or the decoder's own previous tokens).
            Cross-attention Queries come from one place, keys & values from another.
            Example (translation):
            ```
            Encoder:  src tokens ───► self-attention (no mask) ───► memory
            Decoder:  tgt tokens ───► masked self-attention ──┐
                                                            ↓  queries
                                cross-attention keys&values ◄─┘
                                ```
            Cross-attention lets each partially generated target word decide where to look in the source sentence.


        - **Divide the raw dot products by `sqrt(head_size)` before softmax.** If query and key components are independent, zero-mean and unit-variance, a dot product has variance `head_size`. Scaling brings its variance back to one.
        
        
        """,
        unsafe_allow_html=True,
    )
    # ------------------------------------------------------------------

    st.divider()
    st.markdown("### Let's train the model: Bigram with Self-Attention")

    # Hyperparameters
    batch_size = 32  # How many independent sequences will we process in parallel?
    block_size = 8  # What is the maximum context length for predictions?
    max_iters = 5000  # How many iterations to train for?
    eval_interval = 500  # How often to evaluate the loss?
    learning_rate = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_iters = 200
    n_embd = 32

    # import all the functions from gpt.py
    from gpt import (
        load_data,
        get_batch,
        estimate_loss,
        create_Bigram_with_Single_Head_Attention_model,
        train_self_attention_model,
    )

    # Set seed for reproducibility
    set_seed(1337)

    # load the data
    train_data, val_data, vocab_size, encode, decode = load_data(
        "data/tiny_shakespeare.txt"
    )

    # get the batch
    xb, yb = get_batch(block_size, batch_size, "train", train_data, val_data)

    st.markdown("#### Re-prepare the Data")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"Train data size: `{len(train_data)}`")
        st.write(f"Val data size: `{len(val_data)}`")
        st.write(f"Vocab size: `{vocab_size}`")
        st.write(f"Encode: `{encode}`")
        st.write(f"Decode: `{decode}`")
    with col2:
        st.write(f"xb: `{xb[:4]}`")
        st.write(f"yb: `{yb[:4]}`")
        st.write(f"xb shape: `{xb.shape}`")
        st.write(f"yb shape: `{yb.shape}`")
    # Move input tensors to the same device as the model
    xb = xb.to(device)
    yb = yb.to(device)
    # create the model
    bigram_with_self_attention_model, params = (
        create_Bigram_with_Single_Head_Attention_model(vocab_size, n_embd, block_size)
    )
    st.divider()

    st.markdown("#### Model Configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.write("##### Hyperparameters")
        st.write(f"Batch size: `{batch_size}`")
        st.write(f"Block size: `{block_size}`")
        st.write(f"Max iters: `{max_iters}`")
        st.write(f"Eval interval: `{eval_interval}`")
        st.write(f"Learning rate: `{learning_rate}`")
        st.write(f"Device: `{device}`")
        st.write(f"Eval iters: `{eval_iters}`")
        st.write(f"Vocab size: `{vocab_size}`")
        st.write(f"n_embd: `{n_embd}`")

    with col2:
        # Print the model structure
        st.write("##### Model Structure")
        st.write(bigram_with_self_attention_model.get_structure())
        st.write(f"Number of parameters: `{params}`")

    st.divider()

    st.markdown("#### Initial Model Evaluation")
    out, loss = bigram_with_self_attention_model.forward(xb, yb)

    st.write(f"Output shape: `{out.shape}`")
    st.write(f"Loss: `{loss.item() if loss is not None else None}`")

    # Move idx to the same device for generation
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    max_new_tokens = 100

    st.write(f"Initial idx: `{idx}` with max_new_tokens: `{max_new_tokens}`")

    bigram_with_self_attention_generated = bigram_with_self_attention_model.generate(
        idx, max_new_tokens=max_new_tokens
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"Generated shape: `{bigram_with_self_attention_generated.shape}`")
        st.write(f"Generated: `{bigram_with_self_attention_generated}`")
    with col2:
        st.write(f"Generated text: ")
        st.write(
            f"{decode(bigram_with_self_attention_model.generate(idx, max_new_tokens=max_new_tokens)[0].cpu().tolist())}"
        )

    # ------------------------------------------------------------------

    st.markdown("### Model Output")
    bigram_with_self_attention_model, bigram_with_self_attention_training_records = (
        train_self_attention_model(
            bigram_with_self_attention_model,
            train_data,
            val_data,
            max_iters,
            eval_interval,
            eval_iters,
            block_size,
            batch_size,
            learning_rate,
        )
    )

    # st.markdown("#### Training Results")
    # Convert training records to DataFrame
    bigram_with_self_attention_training_records_df = pd.DataFrame(
        bigram_with_self_attention_training_records
    )

    # Create Altair chart with axis limits
    chart_for_bigram_with_self_attention_training_records = (
        alt.Chart(bigram_with_self_attention_training_records_df)
        .mark_line()
        .encode(
            x=alt.X("step", title="Step", scale=alt.Scale(domain=[0, max_iters])),
            y=alt.Y(
                "train_loss", title="Training Loss", scale=alt.Scale(domain=[0, 8])
            ),
        )
        .properties(width="container", height=400)
    )

    # Add validation loss line
    bigram_with_self_attention_val_line = (
        alt.Chart(bigram_with_self_attention_training_records_df)
        .mark_line(color="red")
        .encode(
            x="step",
            y="val_loss",
        )
    )

    # Combine the charts
    bigram_with_self_attention_final_chart = (
        chart_for_bigram_with_self_attention_training_records
        + bigram_with_self_attention_val_line
    )

    st.altair_chart(bigram_with_self_attention_final_chart, width="stretch")

    # Add a description
    st.caption(
        "Bigram with self-attention: Training and validation loss over time - lower values indicate better model performance"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("Steps number:")
        st.write(f"**{max_iters}**")
        st.write("Original Loss:")
        st.write(loss.item())
        st.write("Final Training Loss:")
        st.write(bigram_with_self_attention_training_records[-1]["train_loss"])
        st.write("Final Validation Loss:")
        st.write(bigram_with_self_attention_training_records[-1]["val_loss"])
    with col2:
        st.write("Generate the text")
        st.write(f"{decode(model.generate(idx, max_new_tokens=500)[0].cpu().tolist())}")

    st.divider()
    st.markdown("### Let's train the model: Bigram with Simple Multi-Head Attention")

    # Hyperparameters
    batch_size = 32  # How many independent sequences will we process in parallel?
    block_size = 8  # What is the maximum context length for predictions?
    max_iters = 5000  # How many iterations to train for?
    eval_interval = 500  # How often to evaluate the loss?
    learning_rate = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_iters = 200
    n_embd = 32
    n_head = 4
    # import all the functions from gpt.py
    from gpt import (
        load_data,
        get_batch,
        estimate_loss,
        create_Bigram_with_Simple_Multi_Head_Attention_model,
        train_self_attention_model,
    )

    # # Set seed for reproducibility
    # set_seed(1337)

    # # load the data
    # train_data, val_data, vocab_size, encode, decode = load_data(
    #     "data/tiny_shakespeare.txt"
    # )

    # # get the batch
    # xb, yb = get_batch(block_size, batch_size, "train", train_data, val_data)

    # create the model
    bigram_with_simple_multi_head_attention_model, params = (
        create_Bigram_with_Simple_Multi_Head_Attention_model(
            vocab_size, n_embd, block_size, n_head
        )
    )

    st.markdown("#### Model Configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.write("##### Hyperparameters")
        st.write(f"Batch size: `{batch_size}`")
        st.write(f"Block size: `{block_size}`")
        st.write(f"Max iters: `{max_iters}`")
        st.write(f"Eval interval: `{eval_interval}`")
        st.write(f"Learning rate: `{learning_rate}`")
        st.write(f"Device: `{device}`")
        st.write(f"Eval iters: `{eval_iters}`")
        st.write(f"Vocab size: `{vocab_size}`")
        st.write(f"n_embd: `{n_embd}`")
        st.write(f"n_head: `{n_head}`")

    with col2:
        # Print the model structure
        st.write("##### Model Structure")
        st.write(bigram_with_simple_multi_head_attention_model.get_structure())
        st.write(f"Number of parameters: `{params}`")

    # st.divider()

    # st.markdown("#### Re-prepare the Data")
    # col1, col2 = st.columns(2)
    # with col1:
    #     st.write(f"Train data size: `{len(train_data)}`")
    #     st.write(f"Val data size: `{len(val_data)}`")
    #     st.write(f"Vocab size: `{vocab_size}`")
    #     st.write(f"Encode: `{encode}`")
    #     st.write(f"Decode: `{decode}`")
    # with col2:
    #     st.write(f"xb: `{xb[:4]}`")
    #     st.write(f"yb: `{yb[:4]}`")
    #     st.write(f"xb shape: `{xb.shape}`")
    #     st.write(f"yb shape: `{yb.shape}`")
    # Move input tensors to the same device as the model
    xb = xb.to(device)
    yb = yb.to(device)

    st.divider()

    st.markdown("#### Initial Model Evaluation")
    out, loss = bigram_with_simple_multi_head_attention_model.forward(xb, yb)

    st.write(f"Output shape: `{out.shape}`")
    st.write(f"Loss: `{loss.item() if loss is not None else None}`")

    # Move idx to the same device for generation
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    max_new_tokens = 100

    st.write(f"Initial idx: `{idx}` with max_new_tokens: `{max_new_tokens}`")

    bigram_with_simple_multi_head_attention_generated = (
        bigram_with_simple_multi_head_attention_model.generate(
            idx, max_new_tokens=max_new_tokens
        )
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write(
            f"Generated shape: `{bigram_with_simple_multi_head_attention_generated.shape}`"
        )
        st.write(f"Generated: `{bigram_with_simple_multi_head_attention_generated}`")
    with col2:
        st.write(f"Generated text: ")
        st.write(
            f"{decode(bigram_with_simple_multi_head_attention_model.generate(idx, max_new_tokens=max_new_tokens)[0].cpu().tolist())}"
        )

    # ------------------------------------------------------------------

    st.markdown("### Model Output")
    (
        bigram_with_simple_multi_head_attention_model,
        bigram_with_simple_multi_head_attention_training_records,
    ) = train_self_attention_model(
        bigram_with_simple_multi_head_attention_model,
        train_data,
        val_data,
        max_iters,
        eval_interval,
        eval_iters,
        block_size,
        batch_size,
        learning_rate,
    )

    # st.markdown("#### Training Results")
    # Convert training records to DataFrame
    bigram_with_simple_multi_head_attention_training_records_df = pd.DataFrame(
        bigram_with_simple_multi_head_attention_training_records
    )

    # Create Altair chart with axis limits
    chart_for_bigram_with_simple_multi_head_attention_training_records = (
        alt.Chart(bigram_with_simple_multi_head_attention_training_records_df)
        .mark_line()
        .encode(
            x=alt.X("step", title="Step", scale=alt.Scale(domain=[0, max_iters])),
            y=alt.Y(
                "train_loss", title="Training Loss", scale=alt.Scale(domain=[0, 8])
            ),
        )
        .properties(width="container", height=400)
    )

    # Add validation loss line
    bigram_with_simple_multi_head_attention_val_line = (
        alt.Chart(bigram_with_simple_multi_head_attention_training_records_df)
        .mark_line(color="red")
        .encode(
            x="step",
            y="val_loss",
        )
    )

    # Combine the charts
    bigram_with_simple_multi_head_attention_final_chart = (
        chart_for_bigram_with_simple_multi_head_attention_training_records
        + bigram_with_simple_multi_head_attention_val_line
    )

    st.altair_chart(
        bigram_with_simple_multi_head_attention_final_chart, width="stretch"
    )

    # Add a description
    st.caption(
        "Bigram with simple multi-head attention: Training and validation loss over time - lower values indicate better model performance"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("Steps number:")
        st.write(f"**{max_iters}**")
        st.write("Original Loss:")
        st.write(loss.item())
        st.write("Final Training Loss:")
        st.write(
            bigram_with_simple_multi_head_attention_training_records[-1]["train_loss"]
        )
        st.write("Final Validation Loss:")
        st.write(
            bigram_with_simple_multi_head_attention_training_records[-1]["val_loss"]
        )
    with col2:
        st.write("Generate the text")
        st.write(
            f"{decode(bigram_with_simple_multi_head_attention_model.generate(idx, max_new_tokens=500)[0].cpu().tolist())}"
        )

    st.divider()
    st.markdown(
        "### Let's train the model: Bigram with Simple Multi-Head Attention and Feed Forward"
    )

    # Hyperparameters
    batch_size = 32  # How many independent sequences will we process in parallel?
    block_size = 8  # What is the maximum context length for predictions?
    max_iters = 5000  # How many iterations to train for?
    eval_interval = 500  # How often to evaluate the loss?
    learning_rate = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_iters = 200
    n_embd = 32
    n_head = 4
    # import all the functions from gpt.py
    from gpt import (
        load_data,
        get_batch,
        estimate_loss,
        create_Bigram_with_Simple_Multi_Head_Attention_And_Feed_Forward_model,
        train_self_attention_model,
    )

    # create the model
    bigram_with_simple_multi_head_attention_and_feed_forward_model, params = (
        create_Bigram_with_Simple_Multi_Head_Attention_And_Feed_Forward_model(
            vocab_size, n_embd, block_size, n_head
        )
    )

    st.markdown("#### Model Configuration")
    col1, col2 = st.columns(2)
    with col1:
        st.write("##### Hyperparameters")
        st.write(f"Batch size: `{batch_size}`")
        st.write(f"Block size: `{block_size}`")
        st.write(f"Max iters: `{max_iters}`")
        st.write(f"Eval interval: `{eval_interval}`")
        st.write(f"Learning rate: `{learning_rate}`")
        st.write(f"Device: `{device}`")
        st.write(f"Eval iters: `{eval_iters}`")
        st.write(f"Vocab size: `{vocab_size}`")
        st.write(f"n_embd: `{n_embd}`")
        st.write(f"n_head: `{n_head}`")

    with col2:
        # Print the model structure
        st.write("##### Model Structure")
        st.write(
            bigram_with_simple_multi_head_attention_and_feed_forward_model.get_structure()
        )
        st.write(f"Number of parameters: `{params}`")

    # st.divider()

    # Move input tensors to the same device as the model
    xb = xb.to(device)
    yb = yb.to(device)

    st.divider()

    st.markdown("#### Initial Model Evaluation")
    out, loss = bigram_with_simple_multi_head_attention_and_feed_forward_model.forward(
        xb, yb
    )

    st.write(f"Output shape: `{out.shape}`")
    st.write(f"Loss: `{loss.item() if loss is not None else None}`")

    # Move idx to the same device for generation
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    max_new_tokens = 100

    st.write(f"Initial idx: `{idx}` with max_new_tokens: `{max_new_tokens}`")

    bigram_with_simple_multi_head_attention_and_feed_forward_generated = (
        bigram_with_simple_multi_head_attention_and_feed_forward_model.generate(
            idx, max_new_tokens=max_new_tokens
        )
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write(
            f"Generated shape: `{bigram_with_simple_multi_head_attention_and_feed_forward_generated.shape}`"
        )
        st.write(
            f"Generated: `{bigram_with_simple_multi_head_attention_and_feed_forward_generated}`"
        )
    with col2:
        st.write(f"Generated text: ")
        st.write(
            f"{decode(bigram_with_simple_multi_head_attention_and_feed_forward_model.generate(idx, max_new_tokens=max_new_tokens)[0].cpu().tolist())}"
        )

    # ------------------------------------------------------------------

    st.markdown("### Model Output")
    (
        bigram_with_simple_multi_head_attention_and_feed_forward_model,
        bigram_with_simple_multi_head_attention_and_feed_forward_training_records,
    ) = train_self_attention_model(
        bigram_with_simple_multi_head_attention_and_feed_forward_model,
        train_data,
        val_data,
        max_iters,
        eval_interval,
        eval_iters,
        block_size,
        batch_size,
        learning_rate,
    )

    # st.markdown("#### Training Results")
    # Convert training records to DataFrame
    bigram_with_simple_multi_head_attention_and_feed_forward_training_records_df = (
        pd.DataFrame(
            bigram_with_simple_multi_head_attention_and_feed_forward_training_records
        )
    )

    # Create Altair chart with axis limits
    chart_for_bigram_with_simple_multi_head_attention_and_feed_forward_training_records = (
        alt.Chart(
            bigram_with_simple_multi_head_attention_and_feed_forward_training_records_df
        )
        .mark_line()
        .encode(
            x=alt.X("step", title="Step", scale=alt.Scale(domain=[0, max_iters])),
            y=alt.Y(
                "train_loss", title="Training Loss", scale=alt.Scale(domain=[0, 8])
            ),
        )
        .properties(width="container", height=400)
    )

    # Add validation loss line
    bigram_with_simple_multi_head_attention_and_feed_forward_val_line = (
        alt.Chart(
            bigram_with_simple_multi_head_attention_and_feed_forward_training_records_df
        )
        .mark_line(color="red")
        .encode(
            x="step",
            y="val_loss",
        )
    )

    # Combine the charts
    bigram_with_simple_multi_head_attention_and_feed_forward_final_chart = (
        chart_for_bigram_with_simple_multi_head_attention_and_feed_forward_training_records
        + bigram_with_simple_multi_head_attention_and_feed_forward_val_line
    )

    st.altair_chart(
        bigram_with_simple_multi_head_attention_and_feed_forward_final_chart,
        width="stretch",
    )

    # Add a description
    st.caption(
        "Bigram with simple multi-head attention and feed forward: Training and validation loss over time - lower values indicate better model performance"
    )

    col1, col2 = st.columns(2)
    with col1:
        st.write("Steps number:")
        st.write(f"**{max_iters}**")
        st.write("Original Loss:")
        st.write(loss.item())
        st.write("Final Training Loss:")
        st.write(
            bigram_with_simple_multi_head_attention_and_feed_forward_training_records[
                -1
            ]["train_loss"]
        )
        st.write("Final Validation Loss:")
        st.write(
            bigram_with_simple_multi_head_attention_and_feed_forward_training_records[
                -1
            ]["val_loss"]
        )
    with col2:
        st.write("Generate the text")
        st.write(
            f"{decode(bigram_with_simple_multi_head_attention_and_feed_forward_model.generate(idx, max_new_tokens=500)[0].cpu().tolist())}"
        )

    st.divider()

    # ---- Comparison of model variants (owner, 2026-11-26) ----
    # The parts of the model above (gpt.py's SimpleMultiHeadAttention and SimpleFeedFoward), arranged differently and trained with
    # the settings of the section above and one seed. Training is in variants.py and its results in variant_results.json:
    # the app only reads that file, and trains only when the file does not match the settings (variant_runs, top of file).
    st.markdown(
        "### Compare the variants: more heads, more attention layers, more feed-forward layers · 比較幾個變體：更多 head、更多 attention 層、更多 feed-forward 層"
    )
    notation_note(
        [
            ("n_head", "number", "() = 4 or 8", "how many heads read side by side in one attention layer", "一層 attention 裏並排有多少個 head"),
            ("head_size", "number", f"() = {n_embd} / n_head = 8 or 4", "how many numbers one head writes for each position", "一個 head 為每個位置寫下多少個數字"),
            ("x between layers", "stack", f"(B, T, C) = ({batch_size}, {block_size}, {n_embd})", f"what every layer receives and hands on: one vector of {n_embd} numbers per position", f"每一層收到和交出的東西：每個位置一個 {n_embd} 個數字的向量"),
            ("train loss, val loss", "number", "()", f"one number each: the average loss over {eval_iters} batches of training text, and over {eval_iters} batches of text the model never trained on", f"各一個數字：在 {eval_iters} 個訓練批次上、和在 {eval_iters} 個模型沒有訓練過的批次上的平均損失"),
            ("gap = val − train", "number", "()", "how much worse the model is on unseen text; a large positive gap is the sign of overfitting", "模型在沒見過的文字上差多少；正數而且很大，就是 overfit 的訊號"),
            ("norm(x)", "stack", f"(B, T, C) = ({batch_size}, {block_size}, {n_embd})", "LayerNorm: each position's vector is shifted and scaled to mean 0 and spread 1, then multiplied by a learned gain and shifted by a learned bias (Study Notes, section 16)", "LayerNorm：把每個位置的向量平移和縮放到平均 0、標準差 1，再乘以學習出來的 gain、加上學習出來的 bias（見 Study Notes 第 16 節）"),
            ("x = x + layer(x)", "stack", f"(B, T, C) = ({batch_size}, {block_size}, {n_embd})", "a skip connection: the layer's result is added to what came in, number by number, so the input is never lost. Without it the line is x = layer(x)", "skip connection：把這一層的結果逐個數字加到輸入上，所以輸入不會丟失。沒有它的時候，這一行是 x = layer(x)"),
        ],
        "Every variant keeps C the same, so every layer reads and writes the same shape. Only the counts change: heads, attention layers, feed-forward layers. Compare losses only between runs with the same number of steps and the same learning rate.",
        "每個變體的 C 都相同，所以每一層讀入和寫出的形狀都一樣。改變的只有數目：head、attention 層、feed-forward 層。只有步數和學習率相同的訓練，損失才可以互相比較。",
    )
    st.markdown(
        f"""
The model of the section above is: embeddings → one multi-head attention layer → one feed-forward layer → `lm_head`.
Here the same parts are arranged in {len(variants.VARIANTS)} ways and each is trained from the same seed with the same settings
({max_iters} steps, learning rate {learning_rate}, batch {batch_size}, context {block_size}, `n_embd` {n_embd}).
The first four have no skip connections, like that model: the result of each layer replaces its input (`x = layer(x)`).
The next three add skip connections (also called residual connections): the result of each layer is added to its input (`x = x + layer(x)`).
The last three also put a LayerNorm in front of every layer and in front of `lm_head` (`x = x + layer(norm(x))`), as the lecture's Block does.
The first row is that model again, so that all rows are measured the same way; its numbers differ a little from the section above because the random start differs.

上一節的模型是：嵌入 → 一層 multi-head attention → 一層 feed-forward → `lm_head`。
這裏把同樣的零件排成 {len(variants.VARIANTS)} 種結構，每種都由相同的隨機種子開始、用相同的設定訓練
（{max_iters} 步、學習率 {learning_rate}、批次 {batch_size}、上下文 {block_size}、`n_embd` {n_embd}）。
頭四種與上一節的模型一樣，沒有 skip connection：每一層的結果取代它的輸入（`x = layer(x)`）。
接着三種加入 skip connection（又叫 residual connection）：每一層的結果加到它的輸入上（`x = x + layer(x)`）。
最後三種再在每一層之前、以及 `lm_head` 之前加上 LayerNorm（`x = x + layer(norm(x))`），與課程的 Block 相同。
第一行就是上一節那個模型，再訓練一次，令每一行的量度方法相同；它的數字與上一節略有不同，因為隨機起點不同。
"""
    )
    variant_saved = variant_runs(n_embd, block_size, batch_size, max_iters, eval_interval, eval_iters, learning_rate)
    variant_results = variant_saved["results"]
    st.caption(
        f"Results read from `nanogpt/variant_results.json`: trained on {variant_saved['trained_on']} with PyTorch {variant_saved['torch']} on {variant_saved['device']}. "
        "To train again, delete that file or run `python nanogpt/variants.py train`.  \n"
        f"結果讀自 `nanogpt/variant_results.json`：於 {variant_saved['trained_on']} 用 PyTorch {variant_saved['torch']} 在 {variant_saved['device']} 上訓練。"
        "想重新訓練，刪除這個檔案，或者執行 `python nanogpt/variants.py train`。"
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Variant · 變體": r["name"],
                    "What changes · 改動": f"{r['change_en']} · {r['change_zh']}",
                    "Skip · LayerNorm": ["no · 沒有", "skip", "skip + LayerNorm"][bool(r.get("residual")) + bool(r.get("norm"))],
                    "head_size": r["head_size"],
                    "Parameters · 參數": r["params"],
                    "Train loss": round(r["records"][-1]["train_loss"], 4),
                    "Val loss": round(r["records"][-1]["val_loss"], 4),
                    "Gap (val − train)": round(r["records"][-1]["val_loss"] - r["records"][-1]["train_loss"], 4),
                    "Seconds · 秒": round(r["seconds"]),
                }
                for r in variant_results
            ]
        ),
        hide_index=True,
    )

    # One line per variant. The colour says which structure (a validated colour-blind-safe set for the light and the dark theme),
    # the dash says what was added: lines of one colour are the same structure without skip connections, with them, and with LayerNorm too.
    variant_skip = ["- - -  no skip connection · 沒有 skip", "────  skip connections · 有 skip", "· · · ·  skip connections + LayerNorm · 有 skip 和 LayerNorm"]  # the line pattern is written into the label
    variant_structure = lambda r: r["name"].split(" · skip")[0]
    variant_names = list(dict.fromkeys(variant_structure(r) for r in variant_results))
    variant_dark = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
    variant_colors = (["#3987e5", "#d95926", "#199e70", "#c98500"] if variant_dark else ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"])[: len(variant_names)]
    variant_df = pd.DataFrame(
        [
            {"variant": r["name"], "structure": variant_structure(r), "skip": variant_skip[bool(r.get("residual")) + bool(r.get("norm"))], "step": rec["step"], "val_loss": rec["val_loss"], "train_loss": rec["train_loss"]}
            for r in variant_results
            for rec in r["records"]
        ]
    )
    variant_base = alt.Chart(variant_df).encode(
        x=alt.X("step:Q", title="Step · 訓練步數", scale=alt.Scale(domain=[0, max_iters])),
        y=alt.Y("val_loss:Q", title="Validation loss · 驗證損失", scale=alt.Scale(domain=[2.4, 3.6])),
        color=alt.Color("structure:N", title="Structure · 結構", scale=alt.Scale(domain=variant_names, range=variant_colors), legend=alt.Legend(orient="bottom", direction="vertical", labelLimit=400)),
        strokeDash=alt.StrokeDash("skip:N", title="Added · 加了甚麼", scale=alt.Scale(domain=variant_skip, range=[[6, 4], [1, 0], [2, 2]]), legend=alt.Legend(orient="bottom", direction="vertical", symbolType="stroke", symbolStrokeColor="#8a8a8a", symbolStrokeWidth=2, symbolSize=900, labelLimit=400)),
        detail="variant:N",
        tooltip=[
            alt.Tooltip("variant:N", title="Variant"),
            alt.Tooltip("step:Q", title="Step"),
            alt.Tooltip("val_loss:Q", title="Val loss", format=".4f"),
            alt.Tooltip("train_loss:Q", title="Train loss", format=".4f"),
        ],
    )
    st.altair_chart(
        (variant_base.mark_line(strokeWidth=2, clip=True) + variant_base.mark_point(size=70, filled=True, opacity=1, clip=True)).properties(height=440),
        width="stretch",
    )
    st.caption(
        "Validation loss of every variant at every evaluation. Colour = structure; dashed = no skip connections, solid = with skip connections, dotted = skip connections and LayerNorm. "
        "The vertical axis shows only 2.4 to 3.6, so that the lines can be told apart: the first evaluation, at step 0, lies above the frame (every model starts above 4). Lower is better.  \n"
        "每個變體在每次評估時的驗證損失。顏色代表結構；虛線是沒有 skip connection，實線是有 skip connection，點線是有 skip connection 和 LayerNorm。"
        "縱軸只顯示 2.4 至 3.6，這樣才分得開幾條線：第 0 步的第一次評估在畫面之上（每個模型都由 4 以上開始）。越低越好。"
    )

    variant_gap = max(r["records"][-1]["val_loss"] - r["records"][-1]["train_loss"] for r in variant_results)
    variant_val = {r["name"]: r["records"][-1]["val_loss"] for r in variant_results}
    variant_pairs = "; ".join(
        f"{name}: {variant_val[name]:.4f} → {variant_val[name + ' · skip']:.4f} → {variant_val[name + ' · skip · LayerNorm']:.4f}"
        for name in variant_val
        if name + " · skip · LayerNorm" in variant_val
    )
    st.markdown(
        f"""
**How to read the result · 怎樣看這個結果**

1. **More heads is not a bigger model.** With `n_embd` fixed, 8 heads of 4 numbers hold exactly as many weights as 4 heads of 8 numbers: compare the two Parameters cells.
   **head 多了，模型並沒有變大。** `n_embd` 固定時，8 個各 4 個數字的 head，權重數目與 4 個各 8 個數字的 head 完全相同：比較「參數」那兩格。
2. **Overfitting would show in the gap.** If a model had more capacity than the data can fill, its train loss would keep falling while its val loss stopped or rose. The largest gap here is {variant_gap:+.4f}.
   **Overfit 會在「差距」那一欄出現。** 如果模型的容量多到資料填不滿，它的訓練損失會繼續下降，驗證損失卻停住甚至上升。這裏最大的差距是 {variant_gap:+.4f}。
3. **A deeper model is not automatically a better one after the same number of steps.** Without skip connections every extra layer stands between the token and the output. In the lecture, stacking layers this way also trained poorly, and skip connections are its fix (video 1:26:48).
   **訓練同樣的步數，較深的模型不一定較好。** 沒有 skip connection 時，每多一層，就多一層擋在詞元與輸出之間。課程裏這樣直接疊幾層，訓練效果同樣不好，而 skip connection 就是它的解決方法（影片 1:26:48）。
4. **What skip connections and LayerNorm change here.** Validation loss without → with skip connections → with skip connections and LayerNorm: {variant_pairs}.
   **Skip connection 和 LayerNorm 在這裏改變了甚麼。** 驗證損失，沒有 → 有 skip connection → 有 skip connection 和 LayerNorm：{variant_pairs}。
"""
    )
    # The same four variants trained from three seeds (measured once, see variants.py): how much of a difference is only chance.
    if dict(n_embd=n_embd, block_size=block_size, batch_size=batch_size, max_iters=max_iters, eval_interval=eval_interval, eval_iters=eval_iters, learning_rate=learning_rate) == variants.SEED_CHECK_SETTINGS:
        st.markdown(
            "**How much is only chance · 有多少只是隨機波動**\n\n"
            "The table above is one run per variant. Each variant was also trained three times, from seeds 1337, 1338 and 1339, with the same settings (measured on 2026-11-26). "
            "Two variants differ for real only if their ranges do not overlap.  \n"
            "上面的表每個變體只訓練了一次。每個變體也另外用隨機種子 1337、1338、1339 各訓練了一次，設定相同（2026-11-26 量度）。"
            "兩個變體的範圍不重疊，才算是真正有差別。"
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Variant · 變體": name,
                        "Val loss, 3 seeds · 三個種子": ", ".join(f"{v:.4f}" for v in vals),
                        "Lowest · 最低": min(vals),
                        "Highest · 最高": max(vals),
                        "Mean · 平均": round(sum(vals) / len(vals), 4),
                    }
                    for (name, *_), vals in zip(variants.VARIANTS, variants.SEED_CHECK_VAL)
                ]
            ),
            hide_index=True,
        )
        st.caption(
            f"Over these {sum(map(len, variants.SEED_CHECK_VAL))} runs the gap (val − train) stayed between {variants.SEED_CHECK_GAP[0]:+.4f} and {variants.SEED_CHECK_GAP[1]:+.4f}: no run overfitted.  \n"
            f"這 {sum(map(len, variants.SEED_CHECK_VAL))} 次訓練裏，差距（val − train）都在 {variants.SEED_CHECK_GAP[0]:+.4f} 與 {variants.SEED_CHECK_GAP[1]:+.4f} 之間：沒有一次 overfit。"
        )
    with st.expander("Text each variant writes after training · 每個變體訓練後寫出的文字"):
        for r in variant_results:
            st.markdown(f"**{r['name']}**")
            st.text(r["sample"])

    st.divider()


with tab3:
    st.markdown("### Study Notes on Self-Attention")

    st.markdown(
        """
    #### 1. Token → Embedding (Static, Pre-Context)
    ```
    tokens (ints) ──► lookup table 𝔼[vocab_size × d_model] ──► x_embed ∈ ℝ^{B×T×d_model}
    ```
    - Each token id (e.g. "Tower" → 50227) is mapped to the same row vector every time
    - Before the model "sees" context
    - Think of the embedding matrix 𝔼 as a learned dictionary

    #### 2. Positional Encoding – Adding Order to a Set
    Self-attention treats the input as an unordered bag of vectors. Inject order by addition:
    ```
    x₀ = Embed(TokenIDs) + PosEnc(0…T−1)
    ```

    ##### Popular Positional Encoding Methods:
    | Method | Pros | Cons |
    |--------|------|------|
    | Sinusoidal (sin/cos) | Extrapolates to longer seqs | Fixed, no tuning |
    | Learned absolute | Simple, best with trunc. len | Cannot extrapolate |
    | Rotary (RoPE) | Encodes relative distance, good for long seqs | Implementation trickier |
    """
    )

    notation_note(
        [
            ("`B`, `block_size`", "number", "()", "32 pieces of text read side by side; 8 positions in each", "並排讀 32 段文字；每段 8 個位置"),
            ("`E`, `P`", "table", "(65, C), (8, C)", "the character table has one row per character and the position table one row per position; each row holds `C` numbers", "字元表每個字元一行，位置表每個位置一行；每行有 `C` 個數字"),
            ("`E[47]`, `P[1]`", "vector", "(C,)", "one row taken out of a table: the row of `i`, and the row of position 1", "從表裏取出的一行：`i` 那一行，以及位置 1 那一行"),
            ("`E[47] + P[1]`", "vector", "(C,)", "the two rows added number by number: what enters GPT for an `i` at position 1", "兩行逐個數字相加：位置 1 的 `i` 送進 GPT 的向量"),
        ],
        "A number in square brackets after a table's name is a row number, not a value. `P[1]` means “row 1 of `P`”, and that row is a vector.",
        "表的名字後面方括號裏的數字是行號，不是數值。`P[1]` 的意思是「`P` 的第 1 行」，而那一行是一個向量。",
    )
    # Study notes on position embeddings, kept in Chinese. The same text is on the Build GPT page (GPT tab, position step).
    st.markdown(
        """
##### 2.1 位置表有幾行？由 `block_size` 決定，與 batch size 無關

Position embedding 告訴模型「這個 token 在**這段輸入**的第幾格」。在 Karpathy 這版 GPT 裏，**位置表有幾行（row），由最大 context size（`block_size`）決定。Batch size（`B`）決定一次處理幾段文字。**

假設 `batch_size = 32`、`block_size = 8`，而這次每段都放滿 8 個 token。把輸入想成一張 **32 行 × 8 欄**的表：

| | 位置 0 | 位置 1 | 位置 2 | … | 位置 7 |
|---|---|---|---|---|---|
| 第 1 段文字 | F | i | r | … | i |
| 第 2 段文字 | T | h | e | … | s |
| ⋮ | ⋮ | ⋮ | ⋮ | ⋮ | ⋮ |
| 第 32 段文字 | O | n | e | … | y |

現在看「位置 1」這一欄。第一段的 `i`、第二段的 `h`、第三十二段的 `n`，各自查自己的 **token embedding**，但都加上**同一個** `position_embedding_table[1]`，因為它們都是各自那段文字的第二個 token。

所以這個 batch 裏有 **`32 × 8 = 256` 個 token，但只用到 8 個位置向量**。你可以用三個小變化來驗證理解：

- **把 `B` 從 32 改成 64**，現在並排讀 64 段文字，每段仍使用位置 `0…7`。位置表仍有 **8 行**。
- **把最大 context size 從 8 設為 128 來建模型**，位置表就有 **128 行**，可以表示位置 `0…127`。
- **同一個最大長度為 128 的模型，這次只給它 5 個 token**，表裏仍有 128 行，這次只查前 **5 行**，也就是 `0…4`。

這就是程式把兩件事分開寫的原因：`nn.Embedding(block_size, n_embd)` 決定**總共準備多少個位置向量**，`torch.arange(T)` 決定**這次輸入要取哪些位置**。即使這段文字是從整本書的第 10,000 個字開始截出來，它在這個視窗裏的第一個 token 仍使用位置 `0`。

##### 2.2 位置表存了甚麼？整個模型共用一張表

**位置表由整個模型共用，位置編號則從每個輸入視窗的 `0` 開始。** 每個 token 有一行起初隨機、之後可以訓練的向量。Position embedding 用的是同一種查表方法，但模型會**另外建立一張表**，每一行代表視窗中的一個位置。

用課程裏的 `First Ci` 看最清楚。這份 Shakespeare 資料有 **65 種字元**，其中 `i` 的 token ID 是 `47`。假設 `E` 是字元表，`P` 是位置表：

| 讀到甚麼 | 送進 GPT 的向量 |
|---|---|
| `First Ci` 裏第一個 `i`，在位置 `1` | `E[47] + P[1]` |
| 同一段裏第二個 `i`，在位置 `7` | `E[47] + P[7]` |
| 下一個 batch 的一段文字剛好以 `i` 開頭 | `E[47] + P[0]` |

**`P[1]` 裏到底存了甚麼？** 它存了 `C` 個可訓練的浮點數。人指定的意思只有一個：**每段文字的第二格都取這一行**。至於這些數字應該是多少、怎樣幫助預測下一個字元，是訓練學出來的。即使這段文字從整本書的第 10,000 個字開始，第二格仍然取 `P[1]`。

所以當 `batch_size=32`、每段長 `8`，你有 **32 段文字、256 個輸入格，共用 8 個位置向量**。每次 `forward()` 會重新產生 `[0, 1, …, 7]` 這串整數，再拿它去查原來的 `P`。如果兩個 batch 之間執行了 `optimizer.step()`，下一批讀到的數值可能已經更新，但用的仍是同一張表。
"""
    )

    # Beyond the lecture: more embedding tables. The same text is on the Build GPT page (Study notes tab).
    st.markdown("##### 2.3 延伸：第三、第四張嵌入表")
    st.markdown(
        """
**可以多加幾張嵌入表，而且已經有人這樣做。** 你可以把第三張表想成替每個 token 再回答一個問題。第一張表回答「讀到哪個 token？」，第二張回答「它在視窗的哪一格？」，第三張可以回答「這是誰說的？」或「這是哪種語言？」，第四張甚至可以回答「這個詞屬於哪一類概念？」

有一個細節值得釐清。在 Karpathy 的字元模型裏，`i` 的 **token ID** 是查表用的編號，**token embedding** 是那一行可訓練的向量。位置也是一樣：`0, 1, 2…` 用來選行，每一行裏的向量才是模型學到的東西。只要四張表查出來的向量一樣寬，就能逐項相加。即使每張表查出來都有 32 個數字，加完仍是 32 個數字，後面的 attention 可以照常運作。

###### 有哪些人做過？

| 研究 | 他們加了甚麼資訊？ |
|---|---|
| **TransferTransfo，Wolf 等人，2019** | 跟你的 GPT 最接近。他們做對話生成，把每個 token 的「字詞＋位置＋對話身分」向量相加。第三張表區分**角色背景、說話者 A、說話者 B**。所以兩個人都說 `I`，模型可以知道這次是哪個人在說。[論文，圖 2](https://arxiv.org/pdf/1901.08149) |
| **XLM，Lample 與 Conneau，2019** | 跟你的多語想法最接近。他們把「token＋位置＋**語言**」向量相加。訓練時還會把同一內容的英文和法文放在一起，讓模型用兩邊的線索猜被遮住的詞。語言 ID 告訴模型哪段是英文、哪段是法文；平行文本則提供學習兩種說法如何對應的機會。[論文，圖 1](https://arxiv.org/pdf/1901.07291) |
| **SenseBERT，Levine 等人，2020** | 跟你的「詞有上層概念」最接近。他們用 WordNet 列出一個詞可能所屬的粗略語義類別，例如「人、地點、食物」，把相應的類別向量加進輸入，也訓練模型從上下文預測類別。附錄圖 5 還把學到的類別向量畫成一棵樹。**類別名稱由字典提供，樹上的遠近則由學到的向量算出來。** [論文，第 3.3 節與附錄圖 5](https://aclanthology.org/2020.acl-main.423.pdf) |

**那麼，真的能提升「理解」嗎？** SenseBERT 測了一個具體能力：給模型兩句話，判斷同一個詞在兩句裏是否同義。在 *Word in Context* 測試中，BERT-Large 的正確率是 **69.6%**，SenseBERT-Large 是 **72.1%**。這支持「加入語義資訊可以幫助辨別詞義」。但作者同時改了輸入和訓練目標，因此這 **2.5 個百分點**無法單獨歸功於多一張表，也還不能推論你的 GPT 預測下一個字母時會有同樣提升。[SenseBERT，表 2 與表 3](https://aclanthology.org/2020.acl-main.423.pdf)

###### 放回你的多語 GPT，第三張和第四張表有甚麼不同？

用 `chat` 最容易看出來。假設暫時以整詞為 token，英文和法文的 `chat` 共用同一個 token ID：

| 輸入中的詞 | token 表 | 第三張：語言 | 第四張：假設的粗概念 |
|---|---|---|---|
| 英文 `chat`，指聊天 | `chat` | 英文 | 交流 |
| 法文 `chat`，指貓 | `chat` | 法文 | 動物 |
| 英文 `cat`，指貓 | `cat` | 英文 | 動物 |

這三行呈現了你想研究的兩種關係。**語言表讓相同拼法可以分開；概念表讓不同拼法可以共享。** 如果訓練中法文 `chat` 很少見，但英文 `cat` 很常見，兩者共用的「動物」向量就有更多機會被訓練。至於這種共享能不能幫到少見的詞，就是可以用資料驗證的假設。

換回你現在的**逐字元 GPT**，最值得留意的是「模型何時有資格知道這項資訊」。讀到 `poli` 時，後面可能是 `police`，也可能是 `politics`。如果訓練程式先看完整個詞，再把正確詞義填到第一個 `p`，模型就提前看到了未來，validation loss 也可能因此顯得更漂亮。語言 ID 通常可以在開頭給；詞義 ID 則可以等詞讀完後，用來幫助預測**後面**的文字。

如果只做一個對照，我會選這個：讓兩個同樣大小的模型都有第四張表，一個把詞按真實概念分組，另一個把詞**隨機重分組，但維持各組大小**。在相同訓練資料和驗證視窗上比較，尤其看少見詞。這樣才比較能回答你真正好奇的問題：**有幫助的究竟是多了參數，還是哪些詞被安排在一起學？**
"""
    )

    # More study notes on embedding tables, kept in Chinese (same text as the Build GPT page, Study notes tab).
    st.markdown(
        """
##### 2.4 多一張表會降低泛化能力嗎？

**你的想法：** 如果在基礎模型加入「誰在說話」或「哪種語言」的 embedding，小範圍的表現會提升，但整個模型的泛化能力會下降；embedding 是整個模型的基本構件，所以 ChatGPT 這類基礎模型才沒有這樣做？

你抓到了一半：**加上語言或說話者的 embedding，確實會改變模型做預測時可以依靠的線索。** 不過，「多一張表」和「泛化能力下降」之間沒有必然關係。要看的是：**這個線索到了新情境，還有沒有用？**

拿你提的「誰在說話」來看，兩種看起來很像的設計，可能學到不同的東西。

- **給模型「提問者／回答者」的角色。** 就算明天對話的是兩個訓練時從沒出現過的人，角色仍然適用。這個額外訊號可以幫助模型泛化到新對話。
- **給模型每個人的固定 ID。** 如果訓練資料裏 Alice 幾乎都問 Python，模型可能光看 `Alice` 就傾向回答 Python。測試時還是 Alice、還是問 Python，分數可能很好；等 Alice 改問烹飪，這條捷徑就可能讓它忽略真正的問題。這正是你擔心的那種泛化損失。

語言也是同樣的道理。單獨看到 `chat`，如果知道是法文，往「貓」的方向理解很合理；知道是英文，則「聊天」更合理。但若一段話會中英夾雜，整段只給一個語言 ID 就很粗。模型如果把這個標記看得比實際文字更重，就容易在切換語言時判錯。[XLM 的語言 embedding，圖 1](https://arxiv.org/pdf/1901.07291#page=4)

另外，多語能力和辨別說話角色，都可以透過多種方式學到。角色可以用額外的 embedding 表示，也可以在文字序列裏放一個代表「使用者發言開始」的特殊 token，沿用原有的 token embedding 表。光看 ChatGPT 能區分誰在說話，無法反推出它內部用了哪一種方式。

所以「embedding 是模型的基本構件」可以再推進一步：**embedding 決定模型一開始收到哪些線索；訓練資料和預測目標，則影響模型最後有多依賴這些線索。** 如果你想驗證自己的猜想，最有意思的測試就是讓熟悉的人換話題、讓一句話中途換語言，再看額外的表究竟是在幫模型讀懂內容，還是在鼓勵它走捷徑。

##### 2.5 訓練在移動甚麼？多一張表要多少資料？

**你的理解：** 訓練就是移動起初隨機的 embedding 向量，把它們按訓練資料分組，令高維空間裏的結構有意義；所以表越多，就要相應更多的資料，才能把向量移到正確位置？

你抓到了一個真實的部分：**訓練確實會改變 embedding 向量的座標，讓它們逐漸反映訓練資料裏有用的規律。** 需要調整的地方，是「模型為甚麼要移動這些向量」，以及「多一張表需要多少資料」。

**是甚麼讓向量移動？** 沿用 `this is a cat`。模型讀到 `th`，下一個正確字母是 `i`。如果它給 `i` 的機率太低，loss 就高。反向傳播會算出：如果把某個參數調高一點或調低一點，這次的 loss 會怎麼變？Optimizer 再根據梯度更新參數。

被更新的包括字母 `h` 的 embedding、位置 `1` 的 embedding，也包括產生 query、key、value 的權重，以及模型裏其他參與預測的權重。你說的「移動」很貼切：假如 `h` 的向量從 `[0.80, 0.40]` 變成 `[0.79, 0.42]`，它在二維圖上的點就真的換了位置。換的是向量的座標；`h` 在句子裏仍然是位置 `1`。

經過很多例子，在類似語境出現的 token 可能學出相似表示。要記住因果順序：**模型直接追求的是降低預測誤差，「有些向量聚在一起」是可能出現的結果。** 尤其你現在用的是字母級模型，它最先學到的規律，可能是哪些字母常一起出現、哪些地方常有空格。這些規律也很有用，即使還談不上詞義。

**多一張 embedding 表，就要按比例增加資料嗎？** 不一定。要看這張表有多少行，以及每一行能從多少例子學習。

假設你有 100 本書。加一張「語言表」，只有英文和中文兩行，那麼每個英文字元都可以為英文那一行提供訓練訊號，每個中文字元也可以為中文那一行提供訊號。原來的 100 本書就能同時訓練字元表和語言表。

但如果你替每一句話都建一行專屬向量，每行可能只對應一句訓練句。模型有機會記住那一句，碰到新句子時，卻沒有學過它的專屬向量。所以你的擔心在這裏很準確：**參數越細分、每行能共享的例子越少，就越難把它學好。** 表的張數本身，無法直接告訴你要多幾倍資料。
"""
    )

    st.markdown('#### 3. Single-Head Self-Attention – "One Table, One Vote"')
    notation_note(
        [
            ("`x`", "vector", "(C,)", "one vector per position: character vector plus position vector", "每個位置一個向量：字元向量加位置向量"),
            ("`q₃`, key", "vector", "(2,)", "`q₃ = [1, 0]` and the key `[0, 3]`: two numbers each in this hand example", "`q₃ = [1, 0]` 和 key `[0, 3]`：這個手算例子裏各有兩個數字"),
            ("dot product", "number", "()", "`1×0 + 0×3 = 0`: one query and one key give one number", "`1×0 + 0×3 = 0`：一個 query 配一個 key，得到一個數字"),
            ("scores `[0, 2, 0]`", "vector", "(3,)", "three numbers, one per candidate position, all for the one position you stand on", "三個數字，每個候選位置一個，全部屬於你所站的那一個位置"),
            ("weights `[0.164, 0.673, 0.164]`", "vector", "(3,)", "the same three after ÷ √2 and softmax: shares that sum to 1", "同樣三個數，除以 √2 再做 softmax 之後：總和為 1 的比例"),
        ],
        "A query and a key are vectors; put one of each together and you get a single number. Three candidates give three numbers, which is one row of the full table.",
        "query 和 key 都是向量；各取一個放在一起，得到的是一個數字。三個候選位置就有三個數字，即完整表格的其中一行。",
    )
    # Study notes on attention, kept in Chinese (same text as the Build GPT page, GPT tab, "Version 4: self-attention").
    st.markdown(
        """
##### 學習筆記 · 為甚麼先取平均？「最高分」是甚麼意思？

**你的問題：** 為甚麼 Karpathy 用「把前面的 token 取平均」做最簡單的例子？取平均不是把資訊都丟掉了嗎？query 和 key 做 dot product 得到最高分，又代表甚麼？

你卡住的地方，其實就是 Karpathy 從「取平均」跳到「學會怎樣取平均」的那一步。**一般平均是每個位置拿一樣多；attention 則讓當前位置根據內容，決定從每個可見位置拿多少資訊。** 你的直覺「平均會丟掉資訊」是對的。

###### 先釐清：送進 attention 的是甚麼？

以 `First Ci` 裏的兩個 `i` 為例。它們的 token ID 相同，所以查到同一個字元向量。位置 `1` 和 `7` 也是 ID，各自用來查一個可訓練的位置向量。兩個向量逐項相加後，**每個位置仍只有一個向量 `x`**。原本 8 個字元，現在仍有 8 個位置。

你說某些字可能更常出現在某些位置，這確實是模型可以學到的規律。位置向量更基本的作用，是讓模型分得出「這個 `i` 出現在視窗的哪一格」。接着，attention 讓兩個 `i` 各自讀取自己的前文。

###### 為甚麼 Karpathy 先把前面的 token 取平均？

假設前三個位置各有一個數字 `[2, 8, 5]`。站在第三個位置，前綴平均是 `(2 + 8 + 5) / 3 = 5`。如果把前兩個位置對調，`[8, 2, 5]` 的平均還是 `5`。**只看最後這個平均值，的確無法還原前面發生了甚麼。**

那為甚麼教這一步？因為原本第三個位置手上只有自己的 `5`。取前綴平均，是最簡單的方式讓它**收到第一、第二個位置的資訊，同時遵守不能偷看未來的規則**。做到這件事後，剩下的問題就很具體：**為甚麼三個位置都得占 `1/3`？這次也許第二個位置特別有用。** 這才輪到 query 和 key 出場。

###### Query 和 key 到底在比甚麼？

每個位置都從自己的 `x`，透過三組各自學習的權重，算出三個向量：

| 向量 | 站在當前位置，可以怎樣讀它？ |
|---|---|
| **Query，`q`** | 我這次想找具有哪些特徵的位置？ |
| **Key，`k`** | 別的位置可以憑哪些特徵找到我？ |
| **Value，`v`** | 如果有人讀我，我實際傳給它哪些資訊？ |

現在**固定站在第三個位置**。你只拿它的一個 query，逐一和第一、第二、第三個位置的 key 比較。假設這次 `q₃ = [1, 0]`，下面的數字是為了手算而選的：

| 候選位置 | 它的 key | 和 `q₃` 的 dot product |
|---|---|---|
| 第一個 | `[0, 3]` | `1×0 + 0×3 = 0` |
| 第二個 | `[2, 1]` | `1×2 + 0×1 = 2` |
| 第三個 | `[0, 1]` | `1×0 + 0×1 = 0` |

這裏沒有「第二個位置應該比較重要」的數學定律。事情單純得多：**這個 query 的第二個分量是 `0`，所以這次比較只對第一個特徵有反應；而第二個位置的 key 在那個特徵上數值最大。** 如果 query 換成 `[0, 1]`，同樣三個 keys 會得到 `[3, 1, 1]`，這次就是第一個位置最高。**同一段文字，換一個 query，讀取重點就能改變。**

###### 「最高分」接下來有甚麼用？

在剛才的例子，原始分數是 `[0, 2, 0]`。照影片的做法，除以 `√2` 再做 softmax，權重大約是 `[0.164, 0.673, 0.164]`。第三個位置因此會從第二個位置拿最多資訊。如果只看 value 的一個分量，三個位置分別提供 `[2, 8, 5]`，新的加權結果就是：

```text
普通平均           (2 + 8 + 5) / 3                 = 5
這次的 attention   0.164×2 + 0.673×8 + 0.164×5   ≈ 6.5
```

**所以「第二個位置最高分」的意思只有：在這一層、這個 attention head、替第三個位置計算輸出時，第二個位置的 value 占比最大。** 至於「下一個字最可能是甚麼」，要等模型最後輸出詞彙表上的 logits 才知道。兩者回答的是不同問題。

最後，你問「為甚麼 dot product 會知道誰有用？」答案是：**剛初始化時，它不知道。** 訓練時，如果多讀某類位置的資訊，能讓下一字預測的 loss 下降，反向傳播就能調整產生 query、key 和 value 的權重。經過很多例子，哪些特徵應該互相匹配，才逐漸學出來。而在完整 GPT block 裏，加權結果還會透過 **residual connection** 加回原來的表示，所以當前位置能保留自己的資訊，再補上從前文讀到的內容。[Karpathy 的 attention head 與 Transformer block](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py#L58-L124)

"""
    )
    notation_note(
        [
            ("token ID, position ID", "number", "()", "whole numbers used only as row numbers of the two tables", "整數，只用來做兩張表的行號"),
            ("`E`, `P`", "table", "(7, 2), (13, 2)", "one row of 2 numbers per character (7 kinds), and one per position (this sentence uses positions 0 to 12)", "每種字元一行 2 個數字（共 7 種），每個位置一行（這句話用到位置 0 至 12）"),
            ("`x`, query, key, value", "vector", "(2,)", "for `h`: `x = [1.5, 0.5]` gives query `[2, 1]`, key `[1, 2.5]`, value `[2.5, 2.5]`", "以 `h` 為例：`x = [1.5, 0.5]` 得到 query `[2, 1]`、key `[1, 2.5]`、value `[2.5, 2.5]`"),
            ("the three rules", "table", "(2, 2)", "`q = [u + w, u − w]` is a table with the rows `[1, 1]` and `[1, −1]`; the same three tables serve every position", "`q = [u + w, u − w]` 是一張表，兩行分別是 `[1, 1]` 和 `[1, −1]`；每個位置都用同樣的三張表"),
            ("score", "number", "()", "`3` and `4.5`: one number for each pair of a query and a key", "`3` 和 `4.5`：每一對 query 和 key 得到一個數字"),
        ],
        "Sort every symbol into one of three kinds: rules (tables, kept by the model), cards made by the rules (vectors, recomputed every time), and scores (single numbers).",
        "把每個符號歸入三類之一：規則（表，模型記住）、規則做出來的卡（向量，每次重新算）、分數（單獨一個數字）。",
    )
    st.markdown(
        """
##### 學習筆記 · 由字母算到 query、key、value：`this is a cat`

**你的問題：** 例子裏的 key（例如 `[0, 3]`）是怎樣定出來的？如果用 `this is a cat` 逐個字母來做，query、key、value 是怎樣由 token 和位置算出來的？

你問的是前一個例子跳過的那一步：**我寫了 `key = [0, 3]`，但這兩個數字到底從哪裏來？** 上次是直接挑數字來示範打分。真正的 GPT 會先替每個字元算出輸入向量 `x`，再用三組可訓練的權重，把同一個 `x` 分別轉成 query、key 和 value。這次我們從字母一路算到 `[0, 3]`。

###### 1. 先把 `this is a cat` 送進模型

假設只用這句話建立一個玩具詞表，給七種字元編號，空格也算一種：

```text
字元       空格  a  c  h  i  s  t
token ID    0   1  2  3  4  5  6
```

現在把整句排開，`␣` 代表空格：

```text
字元         t  h  i  s  ␣  i  s  ␣  a  ␣   c   a   t
token ID     6  3  4  5  0  4  5  0  1  0   2   1   6
position ID  0  1  2  3  4  5  6  7  8  9  10  11  12
```

所以你說「`t` 是零、`h` 是一」：**對，那是它們在這句話裏的位置。** 第一個 `t` 的 token ID 是 `6`，位置是 `0`。最後一個 `t` 的 token ID 仍是 `6`，位置已經是 `12`。

讓每個向量只有兩個數字，方便手算。假設模型裏的兩張表目前有以下數值：

| 字元與位置 | 從字元表 `E` 查到 | 從位置表 `P` 查到 | 相加得到 `x` |
|---|---|---|---|
| `t`，位置 0 | `[0.8, 0.4]` | `[0.2, 0.6]` | **`[1.0, 1.0]`** |
| `h`，位置 1 | `[1.2, 0.3]` | `[0.3, 0.2]` | **`[1.5, 0.5]`** |
| 空格，位置 4 | `[0.4, 0.2]` | `[0.1, 0.05]` | **`[0.5, 0.25]`** |

看第一行：**位置 ID 是 `0`，但查出來的位置向量是 `[0.2, 0.6]`。** `0` 在這一步只是表的行號。

###### 2. 同一個 `x` 怎樣變成三個不同的向量？

假設一個 attention head 裏有下面三套計算規則。令 `x = [u, w]`，也就是把輸入的兩個數字暫時叫做 `u` 和 `w`：

| 要算甚麼 | 這個玩具 head 的計算規則 |
|---|---|
| Query | `q = [u + w, u − w]` |
| Key | `k = [u − w, u + 2w]` |
| Value | `v = [u + 2w, 2u − w]` |

**這些規則就是權重矩陣在做的事。** 例如 key 的第一個數字是 `1×u + (−1)×w`，所以這一行的權重是 `[1, −1]`。我選 `1`、`−1`、`2` 是為了讓你可以心算。真實模型會在初始化時取得權重，再透過訓練調整它們。**同一個 head 對每個位置都用同樣的三套規則。**

現在算第一個字母 `t`。剛才已經算出它的 `x = [1, 1]`：

```text
query = [1 + 1,     1 − 1]     = [2, 0]
key   = [1 − 1, 1 + 2 × 1]     = [0, 3]
value = [1 + 2 × 1, 2 × 1 − 1] = [3, 1]
```

**這就是你問的 `[0, 3]`。** 第一個分量是 `0`，因為這組權重剛好做 `1 − 1`。如果這個 `t` 的輸入是 `[1.0, 0.9]`，用同一組 key 權重就會得到 `[0.1, 2.8]`。真實模型完全可以得到小數、負數，也很少剛好算到零。

把完全相同的規則用在 `h` 和空格：

| 字元 | 輸入 `x` | Query | Key | Value |
|---|---|---|---|---|
| `t` | `[1, 1]` | `[2, 0]` | **`[0, 3]`** | `[3, 1]` |
| `h` | `[1.5, 0.5]` | **`[2, 1]`** | `[1, 2.5]` | `[2.5, 2.5]` |
| 空格 | `[0.5, 0.25]` | `[0.75, 0.25]` | `[0.25, 1]` | `[1, 0.75]` |

###### 3. 站在 `h` 的位置，模型實際做甚麼？

此時模型已經看到 `th`，訓練目標是預測下一個字元 **`i`**。`h` 的 query 是 `[2, 1]`。因為有 causal mask，這個位置只能讀取 `t` 和 `h`，所以分別跟這兩個位置的 key 算分數：

```text
h 的 query · t 的 key = [2, 1] · [0, 3]   = 2×0 + 1×3   = 3
h 的 query · h 的 key = [2, 1] · [1, 2.5] = 2×1 + 1×2.5 = 4.5
```

這裏正好解開你另一個疑惑：**key 裏有一個 `0`，只會讓那一項乘積變零；另一項仍然可以貢獻分數。** 所以 `[2, 1] · [0, 3]` 的答案是 `3`。上次的例子會得到零，是因為當時的 query 恰好是 `[1, 0]`，兩項乘積才都變成零。

照影片的做法，把 `3`、`4.5` 除以 `√2` 再做 softmax，權重大約是 **26% 給 `t`、74% 給 `h`**。現在才輪到 value 上場：

```text
h 收到的資訊 ≈ 0.26 × value(t) + 0.74 × value(h)
             ≈ 0.26 × [3, 1]  + 0.74 × [2.5, 2.5]
             ≈ [2.63, 2.11]
```

這個 `[2.63, 2.11]` 是 **`h` 從可見位置收集到的資訊**。後面的網絡會拿它參與預測下一個字。如果最後模型給正確答案 `i` 的機率很低，loss 就會透過反向傳播，調整前面的 embedding 和 Q、K、V 權重。訓練資料提供的答案是「下一個字是 `i`」；**沒有人告訴模型應該分 26% 或 74%，怎樣分才有助預測，是模型自己學的。**

下次在影片看到 `q = query(x)`、`k = key(x)`、`v = value(x)`，就把它讀成一句話：**每個字元拿自己的同一份 `x` 做三次不同的線性運算。Q 和 K 用來算「從誰那裏拿多少」，V 是實際拿走的內容。** [Karpathy 的 attention head 原碼](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py#L58-L82)

"""
    )
    notation_note(
        [
            ("input `[1.5, 0.5]`", "vector", "(2,)", "the two numbers of `h`", "`h` 的兩個數字"),
            ("weights `[2, −1]`", "vector", "(2,)", "one row of a weight table", "權重表的其中一行"),
            ("output `2.5`", "number", "()", "`2 × 1.5 + (−1) × 0.5`: one row of weights gives one number", "`2 × 1.5 + (−1) × 0.5`：一行權重得到一個數字"),
        ],
        "One row of weights turns a vector into one number. A table with two rows does this twice, so its output is a vector of 2 numbers.",
        "一行權重把一個向量變成一個數字。一張有兩行的表做兩次，所以輸出是一個有 2 個數字的向量。",
    )
    st.markdown(
        """
##### 學習筆記 · 線性組合是甚麼？

**你的問題：** 「線性組合」到底是甚麼？

###### 「線性組合」其實就是這一小步

先忘掉矩陣，只看上一則裏 `h` 的兩個輸入數字：`[1.5, 0.5]`。假設我要把這兩個數字合成一個數字，我決定「第一個取兩倍，第二個扣一次」：

```text
輸入       [1.5,  0.5]
權重       [  2,   −1]

輸出 = 2 × 1.5 + (−1) × 0.5
     = 3 − 0.5
     = 2.5
```

**「每個輸入各乘上一個權重，再把結果相加」，這整個動作就叫線性組合。** `u + w` 是權重恰好為 `[1, 1]`；`u − w` 是權重恰好為 `[1, −1]`。如果想輸出兩個數字，就用兩組權重，各算一次。

訓練既會調整輸入的表示 `[1.5, 0.5]`，也會調整讀取它的權重 `[2, −1]`。所以下次在影片裏看到 `q = self.query(x)`，可以先把它讀成：「拿 `x` 裏的數字，照幾組學來的權重各做一次乘法加總，把答案排成 query 向量。」

"""
    )
    notation_note(
        [
            ("`x`", "stack", "(4, 8, 32)", "4 pieces of text, 8 positions, 32 numbers per position; `x[0, 1]` is one vector of 32 numbers", "4 段文字、8 個位置、每個位置 32 個數字；`x[0, 1]` 是一個 32 個數字的向量"),
            ("`key`, `query`", "table", "(16, 32)", "two rule tables: 32 numbers in, 16 out", "兩張規則表：輸入 32 個數字，輸出 16 個"),
            ("`k`, `q`", "stack", "(4, 8, 16)", "one 16-number vector per position", "每個位置一個 16 個數字的向量"),
            ("`wei`", "stack", "(4, 8, 8)", "`wei[0]` is a table of 8 × 8, and `wei[b, i, j]` is one number", "`wei[0]` 是一張 8 × 8 的表，`wei[b, i, j]` 是一個數字"),
            ("`out`", "stack", "(4, 8, 32)", "`wei @ x`: one new 32-number vector per position", "`wei @ x`：每個位置一個新的 32 個數字的向量"),
        ],
        "The name `wei` holds raw scores first and shares after the softmax line, but its shape stays `(4, 8, 8)` all the way.",
        "`wei` 這個名字先存原始分數，經過 softmax 那一行之後存比例，但它的形狀一直是 `(4, 8, 8)`。",
    )
    st.markdown(
        """
##### 學習筆記 · 課程那一格程式，逐行看

這張截圖在做一件事：**讓每個位置用自己的 query，和所有可見位置的 key 打分數，再按這些分數混合前文的資訊。** 這裏有個容易忽略的細節：程式建立了 `key` 和 `query` 兩個投影，但這一步直接用 `x` 本身當作 value。所以最後的輸出寬度是 32。

###### 1. 準備輸入

```python
B, T, C = 4, 8, 32     # B：4 段文字；T：每段 8 個位置；C：每個位置有 32 個特徵
x = torch.randn(B,T,C)  # 產生形狀 (4, 8, 32) 的隨機張量，當作這次示範的輸入
```

接回你的 `this is a cat` 例子：假設第一段文字以 `th` 開頭，`x[0, 0]` 就是 `t` 那一格的 32 個數字，`x[0, 1]` 是 `h` 那一格的 32 個數字。在你前面學的 GPT 裏，這些數字來自「字元向量＋位置向量」。截圖為了單獨示範 attention，直接隨機產生 `x`，所以它實際上沒有讀入 `t` 或 `h`。

###### 2. 把同一個 `x` 轉成 key 和 query

```python
# let's see a single Head perform self-attention   # 以下示範一個 attention head
head_size = 16                                    # 每個 key 和每個 query 都用 16 個數字表示
key = nn.Linear(C, head_size, bias=False)          # 建立 key 投影層，把 32 個輸入數字轉成 16 個
query = nn.Linear(C, head_size, bias=False)        # 另建 query 投影層，有自己獨立的一組權重
k = key(x)                                        # 對全部 4 × 8 個位置算 key，形狀 (4, 8, 16)
q = query(x)                                      # 對相同的 4 × 8 個位置算 query，形狀 (4, 8, 16)
```

這裏正好對應你剛問的線性組合。`key = nn.Linear(...)` 是建立計算規則；`k = key(x)` 才是把數字代進去算答案。

例如只看 `h` 的 key 的第一個數字。這個位置有 32 個輸入特徵，`key` 層的第一行也有 32 個權重。PyTorch 把對應項逐一相乘，再加起來：

```text
h 的 key 的第 1 個數字
= h的特徵1 × 權重1 + h的特徵2 × 權重2 + … + h的特徵32 × 權重32
```

這就是之前的 `2u − w` 擴充到 32 個輸入。`bias=False` 表示加總後不再加一個常數。用 16 行不同的權重各算一次，就得到 `h` 的整個 key。`query` 做相同形式的運算，但使用另一組權重，因此同一個 `h` 會得到不同的 key 和 query。

###### 3. 算出「每個位置想從哪裏讀」的分數

```python
wei = q @ k.transpose(-2, -1)  # (4, 8, 16) @ (4, 16, 8) → (4, 8, 8)
```

拆開來看：

- `k.transpose(-2, -1)` 交換 `k` 的最後兩個維度，把每段文字的 key 從 `8 × 16` 排成 `16 × 8`。這樣每個位置的 key 就佔一欄。
- `@` 是矩陣乘法。每一行 query 和每一欄 key 做 dot product，一次算出這段文字的 `8 × 8` 個分數。4 段文字各自計算。
- `wei[b, i, j]` 的意思是：**第 `b` 段裏，站在位置 `i`，它的 query 和位置 `j` 的 key 得到多少分。** 這一刻 `wei` 裏存的還是原始分數。

用 `th` 來讀，`wei[0, 1, 0]` 就是 `h` 的 query 與 `t` 的 key 的分數。而 `wei[0, 0, 1]` 是反方向：`t` 的 query 與 `h` 的 key 的分數。兩個分數可以不同，而且後者即將被遮住，因為 `h` 對 `t` 來說在未來。

###### 4. 遮住未來，再把分數轉成比例

```python
tril = torch.tril(torch.ones(T, T))              # 建立 8 × 8 的下三角矩陣，含對角線
#wei = torch.zeros((T,T))                        # 已註解，不會執行；這是先前「全部同分」的版本
wei = wei.masked_fill(tril == 0, float('-inf'))  # 把未來位置的分數改成負無限大
wei = F.softmax(wei, dim=-1)                     # 沿每一行的 8 個來源位置轉成權重，每行總和為 1
```

`torch.ones(T, T)` 先建立一張全是 `1` 的表。`torch.tril(...)` 保留下三角，把對角線上方改成 `0`。用前三格就能看懂：

```text
               可以從誰讀？
               t   h   i
站在 t         1   0   0
站在 h         1   1   0
站在 i         1   1   1
```

這張表的 `1` 表示允許讀取，實際要讀多少仍由分數決定。`masked_fill` 把禁止讀取的位置設為 `−∞`，因為 softmax 計算時 `exp(−∞) = 0`，所以未來位置恰好分到零權重。`dim=-1` 表示固定目前這一行，在「我可以從誰讀」這個方向分配權重。

那條被註解的 `torch.zeros` 也有教學意義：如果用全零蓋過剛算好的 QK 分數，那麼所有可見位置在 softmax 前都同分，結果就會回到你先前學的前綴平均。

###### 5. 按比例取資料，讀懂截圖裏的輸出

```python
out = wei @ x   # (4, 8, 8) @ (4, 8, 32) → (4, 8, 32)，用每行權重混合輸入向量
out.shape       # 查看形狀，輸出 torch.Size([4, 8, 32])
wei[0]          # 取出 batch 中第一段文字的整張 8 × 8 注意力權重表
```

看截圖裏 `wei[0]` 的第二行，就能把整段程式串起來：

```text
[0.1574, 0.8426, 0, 0, 0, 0, 0, 0]
```

沿用 `th` 的比喻，這一行代表站在 `h` 的位置。它從 `t` 那格取 15.74%，從自己這格取 84.26%。於是 `out = wei @ x` 在這個位置實際算的是：

```python
out[0, 1] ≈ 0.1574 * x[0, 0] + 0.8426 * x[0, 1]  # 用截圖四捨五入後的權重表示
```

兩個 `x` 各有 32 個數字，所以加權後仍有 32 個數字。這也解釋了為甚麼中間出現 16，最後卻回到 32：**16 維的 query 和 key 負責決定「各拿多少」，32 維的 `x` 是這一版實際拿來混合的內容。**
"""
    )

    st.markdown(
        """
    ##### 3.1 Parameter Shapes
    | Symbol | Shape | Meaning |
    |--------|-------|---------|
    | `W_Q`, `W_K`, `W_V` | (`d_model`, `d_k`) | Separate linear layers per head |
    | `Q`, `K`,` V` | (B, T, d_k) | Projected token vectors |
    | `d_k` | = head_size | Sub-space dimension (e.g. 64) |

    Rule of thumb: d_model = n_heads × d_k

    ##### 3.2 Forward Pass
    ```python
    Q = X @ W_Q          # (B, T, d_k)
    K = X @ W_K
    V = X @ W_V
    scores = (Q @ K.transpose(-2, -1)) / sqrt(d_k)    # (B, T, T)
    scores = mask(scores)         # causal or full
    attn_w = softmax(scores, dim=-1)
    Z = attn_w @ V           # weighted sum (B, T, d_k)
    ```
    
    ##### 3.3 Attention Score Functions
    Below are four widely-used "compatibility" (similarity) functions that can replace the plain dot-product q @ kᵀ in a self-attention block.

    ###### Common Score Functions
    | Name | Score Formula s(q,k) | Notes |
    |------|---------------------|-------|
    | Scaled dot-product (baseline) | $q·k / √dₖ$ | Fast, kernel-friendly; what Transformer papers mean by "self-attention" |
    | Cosine similarity | $(q·k) / (‖q‖‖k‖)$ | Keeps scores in [-1, 1]; often multiplied by a "temperature" hyper-parameter |
    | Additive / Bahdanau | $vᵀ tanh(W₁ q + W₂ k)$ | Extra learnable matrices; popular in seq-to-seq RNNs |
    | Bilinear / General | $qᵀ W k$ | Lets the model learn how dimensions interact; covers Bilinear Attention Networks, Luong's "multiplicative" attention |

    > Note: "Attention" is the whole process: scores → mask → softmax → weighted sum.
    > The part you're swapping out here is the score (or "compatibility / alignment") function.

    ###### A. Cosine-similarity Attention
    ```python
    import torch, torch.nn.functional as F

    def cosine_attention(q, k, v, mask=None, eps=1e-8, temperature=1.0):
        # q,k,v: (B, T, D)
        q_norm = F.normalize(q, p=2, dim=-1, eps=eps)
        k_norm = F.normalize(k, p=2, dim=-1, eps=eps)
        scores = (q_norm @ k_norm.transpose(-2, -1)) * temperature  # (B,T,T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        return attn @ v
    ```
    - Because the range is bounded, you usually multiply by a learnable or fixed temperature (e.g. 10) instead of dividing by √dₖ

    ###### B. Additive (Bahdanau) Attention
    ```python
    import torch.nn as nn, torch.nn.functional as F

    class AdditiveAttention(nn.Module):
        def __init__(self, embed_dim, hidden_dim):
            super().__init__()
            self.w_q = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.w_k = nn.Linear(embed_dim, hidden_dim, bias=False)
            self.v   = nn.Linear(hidden_dim, 1, bias=False)

        def forward(self, q, k, v, mask=None):          # all (B,T,E)
            q_proj = self.w_q(q).unsqueeze(2)           # (B,T,1,H)
            k_proj = self.w_k(k).unsqueeze(1)           # (B,1,T,H)
            scores = self.v(torch.tanh(q_proj + k_proj)).squeeze(-1)  # (B,T,T)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            attn = F.softmax(scores, dim=-1)
            return attn @ v
    ```
    - Introduced for RNN enc-dec models
    - Still useful when you want extra capacity without increasing head size

    ###### C. Bilinear (General / Luong-style) Attention
    ```python
    class BilinearAttention(nn.Module):
        def __init__(self, embed_dim):
            super().__init__()
            self.W = nn.Parameter(torch.empty(embed_dim, embed_dim))
            nn.init.xavier_uniform_(self.W)

        def forward(self, q, k, v, mask=None):
            scores = (q @ self.W) @ k.transpose(-2, -1)   # (B,T,T)
            if mask is not None:
                scores = scores.masked_fill(~mask, float('-inf'))
            attn = F.softmax(scores, dim=-1)
            return attn @ v
    ```
    - Reduces to the plain dot-product when W = I
    - Can learn cross-dimensional correlations

    ###### D. Negative-squared-distance (RBF / Euclidean) Attention
    ```python
    def rbf_attention(q, k, v, mask=None, sigma=1.0):
        # ‖q - k‖² is broadcast automatically
        scores = -((q.unsqueeze(2) - k.unsqueeze(1))**2).sum(-1) / (2*sigma**2)  # (B,T,T)
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = F.softmax(scores, dim=-1)
        return attn @ v
    ```
    - Interpretable as putting a Gaussian kernel over the embedding space
    - Rarely used in large Transformers because the triple broadcast is memory-heavy

    ###### When to Use Each Function
    | Scenario | Good Choice | Why |
    |----------|-------------|-----|
    | Huge models / GPU kernels | Scaled dot-product | Fused, numerically stable, minimal parameters |
    | Need scale-invariant similarity | Cosine | Normalisation removes magnitude |
    | Small-/mid-size RNNs, cross-modal problems | Additive | Extra MLP captures non-linear relations, works well at low dims |
    | Want learnable cross-dim interactions | Bilinear | Matrix W learns which dimensions should match |
    | Kernel-methods intuition / proximity search | RBF | Attention falls off smoothly with Euclidean distance |

    > All of them fit into the same "mask → softmax → weight values" pipeline, so you can swap the score block without touching the rest of your Transformer logic.

    #### 4. Scaling by √dₖ – Variance Perspective
    - If Q and K have i.i.d. entries ∼𝒩(0, 1), their dot-product variance ≈ d_k
    - Dividing by √d_k normalises logits to 𝒪(1) ⇒ softmax stays diffuse
    - Avoids near-one-hot rows, keeps gradients alive
    - Modern kernels (torchSDPA, FlashAttention) often pre-scale Q once to save FLOPs

    ##### Why the dot product needs that exact scale
    - Dot product ∼ Σ qᵢ kᵢ
    - If each component has unit variance, the variance of the sum grows linearly with the dimension dₖ
    - Softmax is sensitive to large spreads: logits ≫ 0 drive probabilities toward one-hot and kill gradients
    - Dividing by √dₖ normalises the variance back to ≈ 1, so softmax outputs remain diffuse

    ##### What happens with other similarity functions?
    | Compatibility | Raw range | Common "temperature" fix | Notes |
    |--------------|-----------|--------------------------|-------|
    | Cosine (q·k)/(‖q‖‖k‖) | [-1, 1] | Multiply by a learnable or fixed τ (e.g. τ = 10) | Norms already cancel the √dₖ effect |
    | Additive / Bahdanau vᵀ tanh(W₁q + W₂k) | Depends on ‖v‖ | No mandatory scale; can learn v's magnitude | Hidden layer keeps values bounded by tanh |
    | Bilinear qᵀWk | Var ∝ dₖ,‖W‖ | Often divide by √dₖ or add LayerNorm | Same growth problem as plain dot product |
    | Squared-distance -‖q−k‖² / 2σ² | Controlled by σ | Choose σ or learn 1/σ² | Acts like a Gaussian kernel; σ plays role of temperature |

    > Key idea: every scoring formula benefits from a temperature knob that keeps logits in a range where softmax neither saturates nor becomes too flat. Dot-product's temperature just happens to be the simple analytic value √dₖ.

    ##### Practical take-aways
    - If you use PyTorch's `scaled_dot_product_attention`, `nn.MultiheadAttention`, Flash-Attention, etc. the √dₖ divide is applied for you
    - If you switch to cosine or additive attention drop the divide-by-√dₖ, but consider adding a learnable scalar multiplier τ
    - If you invent a new score watch the logit statistics during training—exploding or vanishing gradients usually mean you need a temperature or normalisation step

    > So, the √dₖ rule is a special case of a broader principle: keep your attention logits in a safe numeric band; the correct scale depends on the similarity you choose.

    #### 5. Mask Types
    | Use-case | Mask | Meaning |
    |----------|------|---------|
    | Encoder (BERT, ViT) | none | All tokens attend all |
    | Decoder (causal) (GPT) | lower-triangular | Token t sees ≤ t |
    | Padding mask | 0 for PAD | Prevents junk attention to padding |
    | Arbitrary (e.g., band, local) | custom | Limits window to save memory |

    #### 6. Residual & LayerNorm
    ```
    X          (input)
         │  Self-Attention
         
    Z = Attn(X)
    
         │  + Dropout
         
    X1 = X + Z          # residual
    X2 = LayerNorm(X1)
    
         │  MLP (≈ 4×d_model hidden)
         
    X3 = MLP(X2)
    Out = LayerNorm(X2 + X3)
    ```
    - Residual: pass original signal forward—stabilises very deep stacks
    - LayerNorm: normalise per token ensuring scale/shift invariance

    #### 7. Position-wise Feed-Forward Network (MLP)
    ```
    MLP(x) = W₂ GELU(W₁x + b₁) + b₂
    ```
    - Applies identical tiny MLP to every sequence position independently
    - Role: inject non-linearity & mix dimensions
    - Does not store distances

    #### 8. Multi-Head Attention – "Ensembled Views"

    ##### 8.1 Why Multiple Heads?
    Different heads can specialise in:
    - Syntax vs. semantics
    - Long-range vs. local
    - Programming structure, etc.

    ##### 8.2 Tensor Implementation (PyTorch)
    ```python
    # X: (B,T,d_model)   d_model = nH * d_k
    QKV = X @ W_qkv      # (B,T,3*d_model)
    QKV = QKV.view(B, T, nH, 3*d_k).transpose(1,2)  # (B, nH, T, 3*d_k)
    Q, K, V = QKV.split(d_k, dim=-1)                # each (B,nH,T,d_k)
    ...
    context = (attn @ V).transpose(1,2).reshape(B,T,d_model)
    ```

    #### 9. Cross-Attention – Talking to Another Sequence
    Used in encoder–decoder models, diffusion, multimodal (text ↔ image):
    ```
    Queries  ← decoder hidden (masked self-attn output)
    Keys/Val ← encoder output  (full context)

    scores = Q · Kᵀ / √d_k   # (B, T_dec, T_enc)
    ```
    Gives each decoder step a dynamic, content-based window over the entire source sequence.

    #### 10. Training Flow & Gradients
    - Loss (e.g. next-token cross-entropy) computed on topmost logits
    - Back-prop drills through:
        - LM head → last block output
        - Each block (LayerNorm, MLP, Attention, projections)
        - Embeddings & positional encodings
    - Network learns Q/K/V sub-spaces from scratch—no manual design

    #### 11. Common Hyper-Parameters Cheat-Sheet
    | Model | d_model | n_heads | d_k | Blocks | MLP hidden | Params |
    |-------|---------|---------|-----|--------|------------|--------|
    | GPT-2 small | 768 | 12 | 64 | 12 | 3072 | 117 M |
    | BERT-Base | 768 | 12 | 64 | 12 | 3072 | 110 M |
    | ViT-B/16 | 768 | 12 | 64 | 12 | 3072 | 86 M |
    | Llama-3-8B | 4096 | 32 | 128 | 32 | 11008 | 8 B |

    MLP hidden ≈ 4× d_model (MLP-ratio)

    #### 12. FAQ & Pitfalls
    | Question | Answer |
    |----------|--------|
    | Do embeddings carry context? | Not before the first attention layer |
    | Is Q · K the only similarity? | No – cosine, additive (Bahdanau), bilinear… but scaled dot-product is fastest |
    | Do W_Q/W_K share weights with embedding? | No, they're independent nn.Linears |
    | Does the MLP memorise distances? | No. It's a per-token non-linear mixer |
    | Why does training diverge without √dₖ? | Softmax saturates ⇒ vanishing gradients |
    | How big should d_k be? | Usually 64 ≤ d_k ≤ 128. Too small → capacity bottleneck; too large → memory |
    | What happens if I remove the residual? | Deep (>3) layers become hard to train; performance drops sharply |
    | Can attention learn 'Eiffel Tower' as a span? | Yes, but only if doing so lowers loss—no direct supervision |

    #### 13. Conceptual Recap Diagram
    ```
    token ids
      │  embed + pos
      ▼
    ┌──────────────────── Transformer Block ──────────────────────┐
    │  ┌── Self-Attention (n_heads) ──┐                           │
    │  │  Q = XW_Q                    │                           │
    │  │  K = XW_K                    │  scores= QKᵀ/√d_k → mask  │
    │  │  V = XW_V                    │           → softmax       │
    │  │  Z = softmax ⊗ V             │                           │
    │  └───────────────┬──────────────┘                           │
    │                  ▼   (residual)                             │
    │             X1 = X + Z                                      │
    │             X2 = LayerNorm(X1)                              │
    │                  │                                          │
    │        ┌─────────┴── Feed-Forward (MLP) ─────────┐          │
    │        │ h = GELU(X2W1 + b1)                     │          │
    │        │ y = hW2 + b2                            │          │
    │        └─────────┬───────────────────────────────┘          │
    │                  ▼   (residual)                             │
    │             Out = LayerNorm(X2 + y)                         │
    └─────────────────────────────────────────────────────────────┘
    ```
    Stack N such blocks → project to logits → softmax → loss.
    """
    )

    # Beyond the lecture: languages and data size, kept in Chinese (same text as the Build GPT page, Study notes tab).
    st.markdown("#### 14. 延伸：同樣的資料量，不同語言有多難學？")
    st.markdown(
        """
**你的問題：** 這個問題與 GPT 的架構關係不大：如果資料量有限，例如每種語言只有 100 本書，有沒有研究說明不同語言有多容易或多難訓練？歐洲語言用拼音記事，漢字的字形和意思卻沒有這種聯繫，這類差別會不會影響訓練表現和結果？

有。**如果把問題定成「給不同語言相近的資料量，哪個模型更能預測沒讀過的文字？」研究確實量得到差異。** 其中一組很接近你在學的 GPT，甚至公開了英文、簡體中文和繁體中文在三種資料量下的成績。至於差異有多少來自語法、書寫系統、切詞或訓練材料，則需要分開驗證。

##### 小型 GPT 在相近資料量下，英文和中文差多少？

Chang 等人的 **Goldfish** 為 350 種語言分別訓練單語模型。他們用翻譯對齊的 FLORES 文本做測試：給模型看一句話的前半，計算它對正確後半段有多意外，再對測試句取平均。**分數越低，表示模型給實際出現的後半句越高的機率。** 這跟你筆記裏的 loss 有直接關係，只是這裏把後半句各個 token 的 loss **加總**，才對句子取平均。[Goldfish 論文，第 4.1 節](https://aclanthology.org/2026.lrec-1.300.pdf)

| 語言 | 5 MB 訓練資料 | 10 MB | 100 MB |
|---|---:|---:|---:|
| 英文 | 119.0 | 110.9 | 83.4 |
| 簡體中文 | 141.0 | 134.5 | 97.1 |
| 繁體中文 | 140.2 | 132.6 | 99.8 |

這正面回答了你的問題：**在這組模型、語料和測試上，三種設定都是英文分數較低，而中英文都隨訓練資料增加而進步。** 表中的 MB 已按各語言表達可比內容所需的位元組數校正。訓練文本是各語言自己的語料，並非同一批書的譯本，而且各模型的詞表大小也有差異。因此這張表能告訴你模型實際學得怎樣，單憑它還無法判定「中文字本身比較難」。[作者公開的逐語言成績表](https://github.com/tylerachang/goldfish/blob/main/data/flores_perplexities.tsv) · [英文模型資料](https://huggingface.co/goldfish-models/eng_latn_5mb) · [簡體中文模型資料](https://huggingface.co/goldfish-models/zho_hans_5mb)

##### 如果真的讓模型讀「同一本書的不同譯本」呢？

Mielke 等人用多語《聖經》譯本做了接近這個想法的實驗。同一節經文提供相近的內容，研究者再看各語言版本有多難預測。他們找到一個跟你的字元 GPT 特別相關的結果：**逐字元預測時，同樣內容要寫越多個字元，模型的整段預測通常越困難；改用 BPE 子詞後，這個關係在《聖經》語料上變得很弱。** 光是改變「模型每一步猜甚麼」，觀察到的語言差異就會改變。[Mielke 等人，ACL 2019，第 6 節](https://aclanthology.org/P19-1491.pdf)

另一組研究問得更直接：像土耳其語這樣，能把多個語法成分接進一個詞的語言，是不是天生更難訓練？Arnett 和 Bergen 發現，按不同書寫系統的編碼差異校正資料量後，他們比較的兩類語言之間，原先的表現差距縮小，未達統計顯著。這提醒我們，連「兩個模型讀了一樣多」都要先定義清楚。[Arnett 與 Bergen，第 6 節](https://arxiv.org/html/2411.14198v1#S6)

##### 你的直覺裏，最值得測的是「模型實際看得到哪些線索」

拿 **「清」** 來說。對識字的人，左邊的「氵」可以提示和水有關，右邊的「青」可以提示讀音。英文拼寫也提供讀音線索。**但你現在寫的字元 GPT 收到的是整數 ID。** 如果 `清 → 812`、`晴 → 953`，而每個漢字各自查一行 embedding，模型從這兩個編號看不出兩個字都有「青」。同理，它讀到英文 `c-a-t` 時可以看見三個字母的順序，卻沒有直接聽到 *cat* 的發音。這裏有兩個不同的問題：書寫系統提供了甚麼線索，以及 tokenizer 把哪些線索交給了模型。[漢字形旁與聲旁的實證研究](https://link.springer.com/content/pdf/10.3758/BF03207706.pdf)

如果用你的 **100 本書**來問，我會把「容易學」定義成一條能畫出來的曲線：挑 100 本都有中英版本的書，固定留起同樣的 20 本，只用其餘作品中的 10、30、80 本，分別從零訓練中英文小 GPT。在保留書籍裏，用**同一批對齊段落的總 loss** 比較預測，再用**同一批故事理解題的答對率**比較理解。最好同時放入原作為中文和原作為英文的書，才能看出翻譯文體是否影響結果。

這樣最後能得到比「哪個語言最難」更有意思的答案：**只讀 10 本時，哪一種模型進步較快？讀到 80 本時差距還在嗎？模型更會猜下一個字，是否也真的更能答對故事裏發生了甚麼？**
"""
    )

    # From-scratch attention example and the digest of the owner's questions about it (2026-11-26).
    # Every number of 15.1 and 15.2 is computed by tiny_attention.train() when the page runs. Text: English first, then Traditional Chinese.
    st.markdown("#### 15. From scratch: one head, two sentences, four training steps · 從零開始：一個 head、兩句話、訓練四次")
    fs = tiny_attention_trace()
    fs_words, fs_T, fs0 = fs["vocab"], fs["block_size"], fs["steps"][0]

    def fs_n(a):  # a number as text: 4 decimals at most, no trailing zeros, never "-0"
        return f"{round(a, 4) + 0.0:.4f}".rstrip("0").rstrip(".")

    def fs_v(v):  # a vector as text
        return "[" + ", ".join(fs_n(a) for a in v) + "]"

    def fs_m(m):  # a table as text
        return "[" + ", ".join(fs_v(r) for r in m) + "]"

    def fs_par(a):  # a factor inside a product: negative numbers in brackets
        return f"({fs_n(a)})" if a < 0 else fs_n(a)

    def fs_big(a):  # the largest number of a table or a stack of tables, ignoring the sign, as text
        return f"{max(abs(v) for v in a):.2f}" if not isinstance(a[0], list) else f"{max(float(fs_big(r)) for r in a):.2f}"

    # One row of the "how large do the numbers get" table of 15.3, measured on a recorded pass.
    fs_sizes = "\n".join(
        f"| {s['step']} | {fs_n(s['loss'])} | {fs_big(s['params']['WQ'])} | {fs_big(s['params']['WK'])} | {fs_big(s['params']['WV'])} | {fs_big(s['dots'])} | {fs_big(s['v'])} |"
        for s in (fs0, fs["steps"][-1], fs["later"])
    )

    st.markdown(
        f"""
A model small enough to follow number by number. Two sentences, `{fs['sentences'][0]}` and `{fs['sentences'][1]}`, form **one batch of two sequences** (two pools).
Each word is one token and every vector has 2 numbers. One attention head sits between the embeddings and the output layer, where the lecture first inserts it:
`x = tok_emb + pos_emb → sa_head(x) → lm_head`. The model is trained four times on the same batch.

一個小到可以逐個數字跟着看的模型。兩句話 `{fs['sentences'][0]}` 和 `{fs['sentences'][1]}` 組成**一個批次，裏面有兩條序列**（兩個 pool）。
每個英文字是一個 token，每個向量只有 2 個數字。一個 attention head 放在嵌入和輸出層之間，即課程第一次放入 attention 的位置。模型用同一個批次訓練四次。

| Choice · 選擇 | Why | 原因 |
|---|---|---|
| One word is one token · 一個字是一個 token | The lecture uses characters. With words a pool has only 4 positions, so every number fits on the page. | 課程用字母；用整個字，每個 pool 只有 4 個位置，數字可以全部寫出來。 |
| An `<end>` mark · 加一個 `<end>` 記號 | So that `cat` also has a next word to predict. | 讓 `cat` 後面也有答案。 |
| Tables start random, rounded to one decimal · 起始的表是隨機數，四捨五入到一位小數 | Step 0 can be worked with pencil and paper. | 第 0 次的計算可以用紙筆跟着算。 |
| new = old − {fs['lr']:g} × gradient · 新 ＝ 舊 − {fs['lr']:g} × 梯度 | The simplest update rule. The lecture uses AdamW: the same idea, with a step size that adapts. | 最簡單的更新規則。課程用 AdamW，原理相同，只是步伐會自動調整。 |
| `bus` never appears · `bus` 沒有出場 | Each pool takes 4 words, so the second sentence stops at `by`. Real training also sees only part of the text in each batch. | 每個 pool 只取 4 個字，第二句只用到 `by`。真實訓練的每個批次也只抽到一部分文字。 |
"""
    )

    st.markdown("##### 15.1 How to read the symbols · 怎樣讀這些符號")
    st.markdown(
        f"""
Count the numbers inside the shape.
數一數「形狀」裏有幾個數。

| Shape · 形狀 | Kind · 種類 | Read it as | 讀法 |
|---|---|---|---|
| `()` | number · 一個數字 | a single number | 單獨一個數字 |
| `(2,)` | vector · 向量 | one row of 2 numbers | 一排 2 個數字 |
| `(4, 2)` | table · 表 | 4 rows, and each row is a vector of 2 numbers | 4 行，每行是一個有 2 個數字的向量 |
| `(2, 4, 2)` | stack of tables · 一疊表 | 2 tables of 4 × 2, one per pool | 2 張 4 × 2 的表，每個 pool 一張 |

`B`, `T` and `C` each count one thing. This example has the shape `(B, T, C) = (2, {fs_T}, {fs['n_embd']})`.
`B`、`T`、`C` 各管一件事。這個例子的形狀是 `(B, T, C) = (2, {fs_T}, {fs['n_embd']})`。

- **B = 2**: how many pools (sequences) the batch holds. · 批次裏有幾個 pool（序列）。
- **T = {fs_T}**: how many positions one pool has. · 每個 pool 有幾個位置。
- **C = {fs['n_embd']}**: how many numbers one vector has. · 每個向量裏有幾個數字。

A pool is one row of the batch, with T positions. C is only the length of a vector; it never creates a new pool.
一個 pool 是批次裏的一行，有 T 個位置。C 只是向量的長度，不會產生新的 pool。

Every symbol of this example, with its value at training step 0:
這個例子的全部符號，數值取自第 0 次訓練：

| Symbol · 符號 | What it is | 是甚麼 | Shape · 形狀 | Example · 例子 |
|---|---|---|---|---|
| `xb` | table of word ids | 字的編號表 | `(2, {fs_T})` | pool 0 = `{fs['xb'][0]}` |
| `E` | word table: one vector per word | 字表：每個字一個向量 | `({len(fs_words)}, 2)` | `E[this] = {fs_v(fs0['params']['E'][fs_words.index('this')])}` |
| `P` | position table: one vector per position | 位置表：每個位置一個向量 | `({fs_T}, 2)` | `P[0] = {fs_v(fs0['params']['P'][0])}` |
| `x` | one vector per position | 每個位置一個向量 | `(2, {fs_T}, 2)` | `this` → `{fs_v(fs0['x'][0][0])}` |
| `W_Q` `W_K` `W_V` | three rule tables | 三張規則表 | `(2, 2)` each · 各一張 | `W_Q = {fs_m(fs0['params']['WQ'])}` |
| `q` `k` `v` | three cards per position; each card is a vector | 每個位置三張卡，每張是一個向量 | `(2, {fs_T}, 2)` each · 各一份 | q of `this` = `{fs_v(fs0['q'][0][0])}` |
| score · 分數 | one number for each pair (the word that asks, the word that is asked) | 每一對（問的字、被問的字）一個數字 | `(2, {fs_T}, {fs_T})` | `is` asks `this` = `{fs_n(fs0['scores'][0][1][0])}` |
| `wei` | the scores turned into shares; each row sums to 1 | 分數變成的比例，每行總和為 1 | `(2, {fs_T}, {fs_T})` | row of `is` = `{fs_v(fs0['wei'][0][1])}` |
| `out` | one new vector per position | 每個位置一個新向量 | `(2, {fs_T}, 2)` | `is` → `{fs_v(fs0['out'][0][1])}` |
| `logits` | for each position, one score for each of the {len(fs_words)} words | 每個位置對 {len(fs_words)} 個字各給一個分數 | `(2, {fs_T}, {len(fs_words)})` | |
| `loss` | one number for the whole batch | 整個批次一個數字 | `()` | `{fs_n(fs0['loss'])}` |
"""
    )

    # The controls of 15.2 live in a fragment: choosing a step, pool or position redraws only this example,
    # not the whole app (which would retrain every model above on each click).
    @st.fragment
    def fs_example():
        st.markdown("##### 15.2 The example, number by number · 逐個數字看這個例子")
        fs_c1, fs_c2, fs_c3 = st.columns(3)
        fs_step = fs_c1.radio("Training step · 第幾次訓練", list(range(len(fs["steps"]))), horizontal=True, key="fs_step")
        fs_pool = fs_c2.radio("Pool · 序列", [0, 1], format_func=lambda b: f"pool {b}: {' '.join(fs['inputs'][b])}", horizontal=True, key="fs_pool")
        fs_in, fs_tg = fs["inputs"][fs_pool], fs["targets"][fs_pool]
        fs_pos = fs_c3.radio("Position · 位置", list(range(fs_T)), format_func=lambda t: f"{t}: {fs_in[t]}", horizontal=True, key="fs_pos")
        fs_s = fs["steps"][fs_step]
        fs_p, fs_word = fs_s["params"], fs_in[fs_pos]

        st.markdown("**1 · The batch: one batch, two pools · 批次：一個批次，兩個 pool**")
        fs_batch = {}
        for fs_b in (0, 1):
            fs_batch[f"pool {fs_b} input · 輸入"] = [f"{w} ({i})" for w, i in zip(fs["inputs"][fs_b], fs["xb"][fs_b])]
            fs_batch[f"pool {fs_b} target · 答案"] = [f"{w} ({i})" for w, i in zip(fs["targets"][fs_b], fs["yb"][fs_b])]
        st.dataframe(pd.DataFrame.from_dict(fs_batch, orient="index", columns=[f"position {t} · 位置 {t}" for t in range(fs_T)]))
        st.caption(
            f"The number in brackets is the word's id among the {len(fs_words)} words of the vocabulary. Each position is one exam question: "
            f"at position {fs_pos} of pool {fs_pool} the model sees “{' '.join(fs_in[:fs_pos + 1])}” and must answer “{fs_tg[fs_pos]}”. Eight questions in all.  \n"
            f"括號裏是該字在 {len(fs_words)} 個字的詞彙表中的編號。每個位置是一條考題："
            f"在 pool {fs_pool} 的位置 {fs_pos}，模型看到「{' '.join(fs_in[:fs_pos + 1])}」，要答「{fs_tg[fs_pos]}」。合共八條。"
        )

        st.markdown(f"**2 · What the model keeps: the tables at training step {fs_step} · 模型記住的東西：第 {fs_step} 次訓練時的表**")
        fs_k = st.columns([1.5, 1, 1, 1, 1])
        for fs_col, (fs_label, fs_key, fs_index) in zip(fs_k, (
            ("`E` · word table · 字表", "E", fs_words),
            ("`P` · position table · 位置表", "P", [f"position {t}" for t in range(fs_T)]),
            ("`W_Q` · query rule · query 規則", "WQ", None),
            ("`W_K` · key rule · key 規則", "WK", None),
            ("`W_V` · value rule · value 規則", "WV", None),
        )):
            with fs_col:
                st.write(fs_label)
                st.dataframe(pd.DataFrame(fs_p[fs_key], index=fs_index, columns=["0", "1"]))
        st.caption(
            "These five tables (and the output layer) are the model. There is one copy of each, and both pools use it.  \n"
            "這五張表（加上輸出層）就是模型。每張只有一份，兩個 pool 共用。"
        )

        st.markdown(f"**3 · Pool {fs_pool}: one `x` per position, then three cards from the same `x` · 每個位置一個 `x`，再由同一個 `x` 做出三張卡**")
        st.dataframe(pd.DataFrame(
            {
                "word · 字": fs_in,
                "E[word]": [fs_v(fs_p["E"][i]) for i in fs["xb"][fs_pool]],
                "+ P[position]": [fs_v(r) for r in fs_p["P"]],
                "= x": [fs_v(r) for r in fs_s["x"][fs_pool]],
                "q = W_Q · x": [fs_v(r) for r in fs_s["q"][fs_pool]],
                "k = W_K · x": [fs_v(r) for r in fs_s["k"][fs_pool]],
                "v = W_V · x": [fs_v(r) for r in fs_s["v"][fs_pool]],
            },
            index=[f"position {t}" for t in range(fs_T)],
        ))
        fs_x = fs_s["x"][fs_pool][fs_pos]

        def fs_lin(fs_W, fs_out):  # one rule table applied to x, written out term by term
            return "[" + ",  ".join(" + ".join(f"{fs_par(w)}×{fs_par(a)}" for w, a in zip(row, fs_x)) for row in fs_W) + "] = " + fs_v(fs_out)

        st.code(
            f'x of "{fs_word}" (position {fs_pos}) = {fs_v(fs_x)}\n'
            f'q = W_Q · x = {fs_lin(fs_p["WQ"], fs_s["q"][fs_pool][fs_pos])}\n'
            f'k = W_K · x = {fs_lin(fs_p["WK"], fs_s["k"][fs_pool][fs_pos])}\n'
            f'v = W_V · x = {fs_lin(fs_p["WV"], fs_s["v"][fs_pool][fs_pos])}',
            language="text",
        )
        st.caption(
            "Each number of a card is one row of the rule table times `x`, added up. The cards are results: they are computed again on every pass.  \n"
            "卡上的每個數字，都是規則表的一行乘以 `x` 再相加。卡是結果，每次計算都重新算出來。"
        )

        st.markdown(f"**4 · The row of “{fs_word}”: scores, mask, softmax · 「{fs_word}」這一行：分數、遮罩、softmax**")
        fs_q, fs_scale = fs_s["q"][fs_pool][fs_pos], fs["head_size"] ** -0.5
        fs_lines = [f'query of "{fs_word}" (position {fs_pos}) = {fs_v(fs_q)}']
        for fs_j in range(fs_T):
            fs_kj = fs_s["k"][fs_pool][fs_j]
            if fs_j > fs_pos:
                fs_lines.append(f'meets "{fs_in[fs_j]}" (position {fs_j}): a future word, masked · 未來的字，遮住')
            else:
                fs_lines.append(
                    f'meets "{fs_in[fs_j]}" (position {fs_j}), key {fs_v(fs_kj)}: '
                    + " + ".join(f"{fs_par(a)}×{fs_par(b)}" for a, b in zip(fs_q, fs_kj))
                    + f' = {fs_n(fs_s["dots"][fs_pool][fs_pos][fs_j])}   × {fs_scale:.4f} = {fs_n(fs_s["scores"][fs_pool][fs_pos][fs_j])}'
                )
        fs_lines.append(f'softmax of the visible scores · 對看得見的分數做 softmax = {fs_v(fs_s["wei"][fs_pool][fs_pos])}')
        st.code("\n".join(fs_lines), language="text")
        st.caption(
            f"A score is one number: one query times one key. Multiplying by {fs_scale:.4f} is the division by √head_size. "
            "The raw scores can be any number; only the shares after softmax lie between 0 and 1 and sum to 1.  \n"
            f"一個分數是一個數字：一個 query 乘一個 key。乘以 {fs_scale:.4f} 即除以 √head_size。"
            "原始分數可以是任何數；只有 softmax 之後的比例才在 0 與 1 之間，並且總和為 1。"
        )

        st.markdown("**5 · Two pools, two separate tables of shares · 兩個 pool，兩張各自獨立的比例表**")
        fs_w = st.columns(2)
        for fs_b in (0, 1):
            with fs_w[fs_b]:
                st.write(f"`wei[{fs_b}]` · pool {fs_b}")
                st.dataframe(pd.DataFrame(fs_s["wei"][fs_b], index=[f"{w} asks · 問" for w in fs["inputs"][fs_b]], columns=fs["inputs"][fs_b]))
        st.caption(
            "Rows are the word that asks, columns the word that is asked. A query of pool 0 only ever meets keys of pool 0: "
            "`q @ k.transpose(-2, -1)` has the shapes `(2, 4, 2) @ (2, 2, 4) → (2, 4, 4)`, and the leading 2 means one multiplication per pool.  \n"
            "行是問的字，欄是被問的字。pool 0 的 query 只會碰到 pool 0 的 key："
            "`q @ k.transpose(-2, -1)` 的形狀是 `(2, 4, 2) @ (2, 2, 4) → (2, 4, 4)`，最前面的 2 表示兩個 pool 各自做一次乘法。"
        )

        st.markdown(f"**6 · The output of “{fs_word}”: shares × value cards · 「{fs_word}」的輸出：比例 × value 卡**")
        fs_share = fs_s["wei"][fs_pool][fs_pos]
        st.code(
            f'out of "{fs_word}" = '
            + " + ".join(f"{fs_n(fs_share[j])} × {fs_v(fs_s['v'][fs_pool][j])}" for j in range(fs_pos + 1))
            + f" = {fs_v(fs_s['out'][fs_pool][fs_pos])}",
            language="text",
        )
        st.caption(
            "The shares sum to 1, so the output is a weighted average: it always lies between the value cards it mixes.  \n"
            "比例總和為 1，所以輸出是加權平均：它一定落在被混合的 value 卡之間。"
        )

        st.markdown("**7 · From the output to the loss · 由輸出到 loss**")
        st.code(
            f'After "{" ".join(fs_in[:fs_pos + 1])}" the correct next word is "{fs_tg[fs_pos]}".\n'
            f'The output layer turns out = {fs_v(fs_s["out"][fs_pool][fs_pos])} into {len(fs_words)} probabilities; '
            f'the one for "{fs_tg[fs_pos]}" is {fs_n(fs_s["p_correct"][fs_pool][fs_pos])}.\n'
            f'-ln({fs_n(fs_s["p_correct"][fs_pool][fs_pos])}) = {fs_n(fs_s["nll"][fs_pool][fs_pos])}',
            language="text",
        )
        st.dataframe(pd.DataFrame(
            [
                [fs_b, t, " ".join(fs["inputs"][fs_b][:t + 1]), fs["targets"][fs_b][t], fs_s["p_correct"][fs_b][t], fs_s["nll"][fs_b][t]]
                for fs_b in (0, 1) for t in range(fs_T)
            ],
            columns=["pool", "position · 位置", "the model sees · 模型看到", "correct next word · 正確的下一個字", "its probability · 它的機率", "−ln(probability)"],
        ), hide_index=True)
        st.markdown(
            f"loss = the mean of the eight −ln values = **{fs_n(fs_s['loss'])}** · loss ＝ 八個 −ln 的平均。  \n"
            "The loss is computed here, at the very end, from the probability of the correct word. The q·k scores of block 4 are not the loss.  \n"
            "loss 在最後這裏才算，用的是正確答案的機率。第 4 格的 q·k 分數不是 loss。"
        )

        st.markdown("**8 · The loss over the four updates · 四次更新之間的 loss**")
        st.dataframe(pd.DataFrame(
            [[s["loss"] for s in fs["steps"]]], index=["loss"],
            columns=[f"after {s['step']} updates · 更新 {s['step']} 次後" for s in fs["steps"]],
        ))
        st.caption(
            f"A uniform guess over {len(fs_words)} words scores ln {len(fs_words)} = {fs_n(fs['uniform_loss'])}. "
            f"Trained {fs['later']['step']} times with the same settings, the loss reaches {fs_n(fs['later']['loss'])}: this small model can learn both sentences by heart.  \n"
            f"對 {len(fs_words)} 個字完全亂猜是 ln {len(fs_words)} = {fs_n(fs['uniform_loss'])}。"
            f"同一設定訓練 {fs['later']['step']} 次，loss 降到 {fs_n(fs['later']['loss'])}：這個小模型能把兩句話背下來。"
        )

        st.markdown("**9 · How training changes the three rule tables · 訓練怎樣改動三張規則表**")
        if "grads" in fs_s:
            fs_next = fs["steps"][fs_step + 1]["params"]
            fs_u = st.columns(3)
            for fs_col, (fs_label, fs_key) in zip(fs_u, (("W_Q", "WQ"), ("W_K", "WK"), ("W_V", "WV"))):
                with fs_col:
                    st.write(f"`{fs_label}`: new = old − {fs['lr']:g} × gradient · 新 ＝ 舊 − {fs['lr']:g} × 梯度")
                    st.dataframe(pd.DataFrame(
                        [[fs_p[fs_key][i][j], fs_s["grads"][fs_key][i][j], fs_next[fs_key][i][j]] for i in range(2) for j in range(2)],
                        index=[f"row {i}, column {j}" for i in range(2) for j in range(2)],
                        columns=["old · 舊", "gradient · 梯度", "new · 新"],
                    ))
            st.caption(
                f"The gradient of a number says how the loss would change if that number grew a little. Subtracting it moves the number the other way. "
                f"The “new” column is the table used at training step {fs_step + 1}. `E`, `P` and the output layer are updated by the same rule.  \n"
                f"一個數字的梯度說明：如果這個數字變大一點，loss 會怎樣變。減去梯度，就是把數字推向相反方向。"
                f"「新」這一欄就是第 {fs_step + 1} 次訓練用的表。`E`、`P` 和輸出層也用同一條規則更新。"
            )
        else:
            st.info(
                f"Step {fs_step} is the last pass: it only measures the result of the fourth update, so there is no gradient to show.  \n"
                f"第 {fs_step} 次是最後一次計算：只量度第四次更新後的結果，所以沒有梯度可以顯示。"
            )

        with st.expander("The code of this model (tiny_attention.py) · 這個模型的程式"):
            st.code(inspect.getsource(tiny_attention.Head) + "\n\n" + inspect.getsource(tiny_attention.Model), language="python")

    fs_example()

    st.markdown("##### 15.3 Questions from the discussion · 討論中的問題")
    st.markdown(
        f"""
**1. What are the three weight tables for? · 三張權重表有甚麼用？**

`W_Q`, `W_K` and `W_V` are rules. Each one turns the same `x` into a different card: what this position is looking for (query), what it can be found by (key), and what it hands over when it is read (value). Without the three tables all three cards would simply equal `x`.
The cards are results. They are computed again from `x` on every pass and then thrown away. The tables are what the model keeps, and they are what training changes.
The whole model has one `W_Q`: all eight words of both pools use it. `this` and `i` both stand at position 0 and use the same `P[0]` and the same `W_Q`; their queries differ only because their word vectors differ.

`W_Q`、`W_K`、`W_V` 是規則。每一張把同一個 `x` 變成一張不同的卡：這個位置想找甚麼（query）、別人憑甚麼找到它（key）、被讀取時交出甚麼（value）。沒有這三張表，三張卡都只會等於 `x`。
卡是結果，每次計算都由 `x` 重新算出，用完就丟。表才是模型記住的東西，訓練改動的也是表。
整個模型只有一張 `W_Q`：兩個 pool 共八個字都用它。`this` 和 `i` 都在位置 0，用同一個 `P[0]` 和同一張 `W_Q`；它們的 query 不同，只因為字的向量不同。

**2. Where do the numbers in the tables come from, and is there a limit? · 表裏的數字從哪裏來？有沒有上限？**

Nobody assigns them. PyTorch draws each number of an `nn.Linear` at random between −1/√inputs and +1/√inputs: ±0.7071 here, where a vector has 2 numbers, and ±0.177 in the lecture's model at this point, where it has 32. (The lecture's final script replaces this default with a normal spread of 0.02.) In this example they are also rounded to one decimal.
After that, gradient descent moves them a little at every step: new = old − learning rate × gradient. There is no hard limit. Measured on this example when the page runs (largest number, ignoring the sign):

沒有人指定。PyTorch 為 `nn.Linear` 的每個數字在 −1/√輸入個數 與 +1/√輸入個數 之間隨機抽：這裏每個向量有 2 個數字，範圍是 ±0.7071；課程在這個階段的模型有 32 個，範圍是 ±0.177。（課程最後的程式改用標準差 0.02 的常態分佈。）這個例子還把它們四捨五入到一位小數。
之後由梯度下降每次改動一點：新 ＝ 舊 − 學習率 × 梯度。沒有硬性上限。這個例子在這一頁執行時量度的結果（最大的數，不計正負號）：

| Training steps · 訓練次數 | loss | `W_Q` | `W_K` | `W_V` | largest raw q·k · 最大的原始分數 | largest number in a value card · value 卡裏最大的數 |
|---|---|---|---|---|---|---|
{fs_sizes}

Nothing in this smallest model stops the numbers from growing: the more certain the model wants to be, the larger they get. A raw q·k score can be any number, also a negative one. What lies between 0 and 1 is the share after softmax.

這個最簡單的模型裏，沒有東西攔住數字變大：模型越想肯定，數字就越大。q·k 的原始分數可以是任何數，也可以是負數。在 0 與 1 之間的，是 softmax 之後的比例。

**3. What if a value is too large? · value 太大怎麼辦？**

The mixing step cannot enlarge anything. The output is a weighted average whose shares sum to 1, so it always lies between the value cards of its own pool. For `is` in pool 0 at step 0: `{fs_n(fs0['wei'][0][1][0])} × {fs_v(fs0['v'][0][0])} + {fs_n(fs0['wei'][0][1][1])} × {fs_v(fs0['v'][0][1])} = {fs_v(fs0['out'][0][1])}`.
The size of the value cards themselves is not controlled in this small model. This model already divides the scores by √head_size, but that is one fixed factor and cannot stop growth. The full Transformer has two things this model lacks: LayerNorm brings `x` back to a standard size before each sub-layer of a block, and the weight decay of AdamW pulls every weight a little towards 0 at each step.

混合這一步不會把數字放大。輸出是加權平均，比例總和為 1，所以它一定落在同一個 pool 的 value 卡之間。以第 0 次、pool 0 的 `is` 為例：`{fs_n(fs0['wei'][0][1][0])} × {fs_v(fs0['v'][0][0])} + {fs_n(fs0['wei'][0][1][1])} × {fs_v(fs0['v'][0][1])} = {fs_v(fs0['out'][0][1])}`。
至於 value 卡本身的大小，這個小模型沒有控制。這個模型已經把分數除以 √head_size，但那只是一個固定的倍數，攔不住增長。完整的 Transformer 有兩樣這個模型沒有的東西：LayerNorm 在 block 裏每個子層之前把 `x` 調回標準大小；AdamW 的 weight decay 每次把所有權重輕輕拉向 0。

**4. Is the q·k score used to compute the loss? · q·k 的分數是用來算 loss 的嗎？**

No. The score only decides who is listened to, and how much. The path is: query × key → score → shares (softmax) → shares × value → output vector → output layer → a probability for every word → loss = −ln of the probability of the correct next word, averaged over the eight positions.
A key and a value are never multiplied with each other. The score is a similarity, where larger means a better match; it is not a distance.

不是。分數只決定「聽誰、聽多少」。整條路是：query × key → 分數 → 比例（softmax）→ 比例 × value → 輸出向量 → 輸出層 → 每個字的機率 → loss ＝ 正確下一個字的機率取 −ln，再對八個位置取平均。
key 和 value 從不相乘。分數是相似度，越大越合；它不是距離。

**5. Two different things are called “weight” · 有兩樣東西都叫「weight」**

`W_Q`, `W_K`, `W_V` are rule tables: 2 × 2 numbers each, kept by the model and changed by training. `wei` holds the attention shares, for example `{fs_v(fs0['wei'][0][1])}`: it is computed from the scores on every pass and never stored.

`W_Q`、`W_K`、`W_V` 是規則表：每張 2 × 2 個數字，由模型記住，由訓練改動。`wei` 是注意力的比例，例如 `{fs_v(fs0['wei'][0][1])}`：每次由分數算出來，不會儲存。

**6. What is shared, and what does each pool have of its own? · 甚麼是共用的，甚麼是每個 pool 各自的？**

| Shared: one copy in the whole model · 共用：整個模型只有一份 | Separate: one per pool · 各自：每個 pool 一份 |
|---|---|
| word table `E`, position table `P` · 字表 `E`、位置表 `P` | `x` |
| rule tables `W_Q`, `W_K`, `W_V` · 規則表 | the cards `q`, `k`, `v` · 卡片 |
| output layer · 輸出層 | scores, shares `wei`, output `out` · 分數、比例、輸出 |

The left column is the rules the model keeps; the right column is what gets computed from the data each time. The pools are not kept apart by different weights. They are kept apart by which query meets which key: a query of pool 0 is only multiplied with keys of pool 0.

左欄是模型記住的規則，右欄是每次由資料算出來的結果。pool 不是靠不同的權重分開，而是靠「誰的 query 碰誰的 key」：pool 0 的 query 只和 pool 0 的 key 相乘。

**7. Does a word that is listened to more also receive more of the gradient? · 被聽得多的字，梯度也分得多嗎？**

Yes, as a side effect and not as the purpose. Backpropagation walks the same paths with the same shares: if `is` listens to itself with a share of 70%, the value card of `is` receives 70% of the gradient that arrives at that output. On this example the gradient of the value cards equals the transposed table of shares times the gradient of the outputs (checked 2026-11-26).
The job of attention is in the forward pass: it builds the output vector of each position, and that vector is then used to guess the next word.

會，但那是副作用，不是目的。反向傳播走同一條路，用同一組比例：`is` 聽自己 70%，`is` 的 value 卡就收到那個輸出 70% 的梯度。在這個例子上，value 卡收到的梯度等於比例表（轉置）乘以輸出收到的梯度（2026-11-26 核對）。
attention 的工作在 forward pass：它造出每個位置的輸出向量，這個向量再用來猜下一個字。
"""
    )

    # Projection layers, the position-wise feed-forward network and LayerNorm (owner's questions, 2026-11-26).
    # English first, then Traditional Chinese. The two small examples are computed by torch when the page runs.
    st.markdown("#### 16. Three more parts of the block: projection layers, the position-wise feed-forward network, LayerNorm · Block 的另外三個零件：projection 層、逐位置的 feed-forward、LayerNorm")
    notation_note(
        [
            ("proj.weight", "table", "(C, C) = (32, 32)", "the output projection of multi-head attention: one more rule table, applied to every position's vector after the heads are joined", "multi-head attention 的輸出 projection：再多一張規則表，在幾個 head 接起來之後，套用到每個位置的向量"),
            ("W1, the first Linear of the feed-forward", "table", "(4C, C) = (128, 32)", "widens each position's vector from 32 numbers to 128", "把每個位置的向量由 32 個數字擴闊到 128 個"),
            ("W2, the second Linear", "table", "(C, 4C) = (32, 128)", "the projection back: from 128 numbers to 32, so that the result can be added to x", "投影回來：由 128 個數字變回 32 個，這樣結果才可以加到 x 上"),
            ("the widened vectors", "stack", "(B, T, 4C)", "one vector of 128 numbers per position, after ReLU", "每個位置一個 128 個數字的向量，已經過 ReLU"),
            ("gain and bias of LayerNorm", "vector", "(C,) = (32,) each", "two learned vectors: after normalising, every number is multiplied by its gain and shifted by its bias", "兩個學習出來的向量：正規化之後，每個數字乘以它的 gain、再加上它的 bias"),
        ],
        "Projection only means: a linear layer that changes how many numbers a vector has, or mixes them again. Three different linear layers get this name. Ask each time: from how many numbers to how many, and applied to what? The shapes above use the lecture's small model, C = n_embd = 32 with 4 heads.",
        "Projection 的意思只是：一個線性層，改變一個向量有多少個數字，或者把它們重新混合。有三個不同的線性層都叫這個名字。每次都問：由多少個數字變成多少個？套用在甚麼東西上？上面的形狀用的是課程的小模型，C = n_embd = 32，4 個 head。",
    )

    st.markdown(
        """
##### 16.1 Three things called "projection" · 三樣都叫 projection 的東西

| Where · 位置 | Code · 程式 | From → to | What it is for | 用途 |
|---|---|---|---|---|
| inside each head · 每個 head 裏面 | `key`, `query`, `value` = `nn.Linear(n_embd, head_size, bias=False)` | C → head_size (32 → 8) | makes the three cards of a position from `x` | 由 `x` 做出一個位置的三張卡 |
| after the heads are joined · 幾個 head 接起來之後 | `self.proj = nn.Linear(head_size * num_heads, n_embd)` | C → C (32 → 32) | mixes what the heads found, and writes the result of attention into the stream that the skip connection adds to | 混合各個 head 找到的東西，並把 attention 的結果寫進 skip connection 相加的那條主線 |
| the end of the feed-forward · feed-forward 的最後 | `nn.Linear(4 * n_embd, n_embd)` | 4C → C (128 → 32) | brings the widened vector back to C numbers, so that it can be added to `x` | 把擴闊了的向量變回 C 個數字，這樣才可以加到 `x` 上 |

**Why the output projection of attention exists.** After `torch.cat`, numbers 0 to 7 of a position's vector came only from head 1, numbers 8 to 15 only from head 2, and so on: each head owns its own slice. The projection is one linear layer over all 32 numbers, so every output number can combine what all four heads found. In the paper it is the matrix W^O in `MultiHead(Q, K, V) = Concat(head_1, …, head_h) W^O`. The lecture adds it together with the skip connections and calls it the projection back into the residual pathway: the result of the attention layer is about to be added to `x`, and this layer decides how it is written there.

**為甚麼 attention 要有輸出 projection。** `torch.cat` 之後，一個位置的向量裏第 0 至 7 個數字只來自 head 1，第 8 至 15 個只來自 head 2，如此類推：每個 head 佔據自己的一段。Projection 是覆蓋全部 32 個數字的一個線性層，所以每個輸出數字都可以結合四個 head 找到的東西。在論文裏它是 `MultiHead(Q, K, V) = Concat(head_1, …, head_h) W^O` 的那個矩陣 W^O。課程在加入 skip connection 的同時加入它，稱它為「投影回 residual pathway」：attention 這一層的結果即將加到 `x` 上，而這個線性層決定它怎樣寫進去。

##### 16.2 The position-wise feed-forward network · 逐位置的 feed-forward 網路

`FFN(x) = max(0, x W1 + b1) W2 + b2` is three moves on one position's vector:

1. **Widen.** A linear layer turns C numbers into 4C numbers.
2. **Keep the positive part.** `max(0, ·)` is ReLU: every negative number becomes 0.
3. **Come back.** A second linear layer turns the 4C numbers into C numbers again. This is the projection of the table above.

**Position-wise** means applied to each position separately and identically. The same `W1, b1, W2, b2` are used at every position, and no position sees another. In code, `nn.Linear` on a tensor of shape `(B, T, C)` works on the last dimension only, so each of the B × T vectors goes through alone. Attention is where positions talk to each other; the feed-forward is where each position works alone on what it has just collected. The lecture's words for the two: communication, then computation.

**Why a ReLU in the middle.** Two linear layers in a row without it are worth exactly one linear layer. The ReLU is what lets the pair compute something a single table cannot.

**Why 4.** The number comes from the paper, in the passage you marked: the input and output have `d_model = 512` numbers and the inner layer has `d_ff = 2048`, and 2048 / 512 = 4. The lecture copies the ratio: `nn.Linear(n_embd, 4 * n_embd)`. "Channel" is the lecture's word for C, so "4 times the channel size" is 4C. The paper gives no derivation of the 4. It is a design choice: a wider middle gives the ReLU more units to work with before the result is squeezed back into C numbers.

**How large it is.** With `n_embd = 32` the two tables hold 32 × 128 + 128 + 128 × 32 + 32 = 8,352 numbers. With the lecture's final `n_embd = 384` they hold 1,181,568 numbers in each block: most of the model's weights sit in the feed-forward layers.

`FFN(x) = max(0, x W1 + b1) W2 + b2` 是在一個位置的向量上做三個動作：

1. **擴闊。** 一個線性層把 C 個數字變成 4C 個。
2. **只留正數。** `max(0, ·)` 就是 ReLU：每個負數都變成 0。
3. **變回來。** 第二個線性層把 4C 個數字再變回 C 個。這就是上表的那個 projection。

**Position-wise（逐位置）** 的意思是：對每個位置分開做，而且做法完全相同。每個位置用的都是同一組 `W1, b1, W2, b2`，而且沒有位置看得見別的位置。在程式裏，`nn.Linear` 對形狀 `(B, T, C)` 的張量只作用在最後一個維度，所以 B × T 個向量是各自單獨通過的。Attention 是位置之間互相交談的地方；feed-forward 是每個位置獨自處理剛剛收集到的東西的地方。課程對這兩步的說法是：先溝通，後計算。

**為甚麼中間要有 ReLU。** 兩個線性層直接相連而沒有它，效果剛好等於一個線性層。有了 ReLU，這一對線性層才算得出單獨一張表算不出的東西。

**為甚麼是 4。** 這個數字來自論文，就在你標記的那一段：輸入和輸出有 `d_model = 512` 個數字，中間那一層有 `d_ff = 2048` 個，2048 / 512 = 4。課程照抄這個比例：`nn.Linear(n_embd, 4 * n_embd)`。「Channel」是課程對 C 的叫法，所以「4 倍的 channel」就是 4C。論文沒有推導為甚麼是 4；這是一個設計上的選擇：中間闊一些，ReLU 就有更多單元可以用，然後才把結果擠回 C 個數字。

**它有多大。** `n_embd = 32` 時，兩張表共有 32 × 128 + 128 + 128 × 32 + 32 = 8,352 個數字。課程最後的 `n_embd = 384` 時，每個 block 的這兩張表共有 1,181,568 個數字：模型大部分的權重都在 feed-forward 層。
"""
    )
    # One vector of 2 numbers through a feed-forward network that widens it to 8 (4 times) and comes back to 2. Weights picked by hand.
    ffn_x = torch.tensor([1.0, -2.0])
    ffn_w1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0], [-1.0, 0.0], [0.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]])
    ffn_w2 = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
    ffn_wide = F.linear(ffn_x, ffn_w1)
    ffn_relu = F.relu(ffn_wide)
    ffn_out = F.linear(ffn_relu, ffn_w2)
    st.markdown("**A feed-forward network by hand: 2 numbers → 8 → 2 · 手算一個 feed-forward：2 個數字 → 8 個 → 2 個**")
    st.code(
        f"x                      = {ffn_x.tolist()}                      # shape {tuple(ffn_x.shape)}: one position's vector\n"
        f"W1 x     (widen)       = {ffn_wide.tolist()}   # shape {tuple(ffn_wide.shape)}: 4 times as many numbers\n"
        f"max(0, ·) (ReLU)       = {ffn_relu.tolist()}     # every negative number became 0\n"
        f"W2 (...)  (come back)  = {ffn_out.tolist()}                       # shape {tuple(ffn_out.shape)}: C numbers again, ready to be added to x",
        language="python",
    )
    st.caption(
        "W1 has 8 rows of 2 numbers and W2 has 2 rows of 8 numbers, picked by hand so that the sums are easy; the biases are 0. "
        f"Without the ReLU the result would be {F.linear(ffn_wide, ffn_w2).tolist()}, which a single table of 2 rows could have produced directly; the ReLU is what makes the widening worth anything.  \n"
        "W1 有 8 行、每行 2 個數字，W2 有 2 行、每行 8 個數字，都是為了容易計算而挑選的；bias 是 0。"
        f"沒有 ReLU 的話，結果會是 {F.linear(ffn_wide, ffn_w2).tolist()}，那是單獨一張 2 行的表就可以直接算出來的；有了 ReLU，擴闊才有用處。"
    )

    st.markdown(
        """
##### 16.3 LayerNorm · LayerNorm

LayerNorm works on one position's vector at a time, in four moves:

1. Take the mean of its C numbers and subtract it from each: the vector now has mean 0.
2. Divide each number by the spread (standard deviation) of the vector: the vector now has spread 1.
3. Multiply each number by its own learned **gain**.
4. Add to each number its own learned **bias**. Gain and bias are two vectors of C numbers; they start at 1 and 0, so at the start moves 3 and 4 change nothing.

**What it is for.** Whatever size of numbers comes in, the next layer always reads numbers of the same size. In section 15 nothing stopped the numbers from growing (a value reached 16.09 after 500 updates); LayerNorm is the part that model lacks. Together with skip connections it is what lets many layers be stacked and still train.

**Where it sits.** In the lecture's Block it stands in front of each layer: `x = x + self.sa(self.ln1(x))`, then `x = x + self.ffwd(self.ln2(x))`, and one more, `ln_f`, in front of `lm_head`. The paper puts it after the addition instead ("Add & Norm"); the lecture says it follows the more common later practice of normalising first.

**It is not BatchNorm.** BatchNorm takes the mean over the examples of a batch, so the examples influence each other. LayerNorm takes the mean over the numbers of one position's own vector. Other positions and other sequences play no part, which fits attention's rule that sequences of a batch never talk.

LayerNorm 每次只處理一個位置的向量，共四個動作：

1. 取這 C 個數字的平均，從每個數字減去它：這個向量的平均變成 0。
2. 把每個數字除以這個向量的標準差：這個向量的標準差變成 1。
3. 每個數字乘以它自己那個學習出來的 **gain**。
4. 每個數字加上它自己那個學習出來的 **bias**。Gain 和 bias 是兩個各有 C 個數字的向量；它們由 1 和 0 開始，所以一開始第 3、4 個動作不會改變甚麼。

**它的用途。** 不管進來的數字有多大，下一層讀到的數字大小總是差不多。在第 15 節，沒有東西攔住數字增長（更新 500 次之後，value 裏有一個數字去到 16.09）；LayerNorm 就是那個模型所欠缺的零件。它與 skip connection 一起，令很多層可以疊起來而仍然訓練得動。

**它放在哪裏。** 在課程的 Block 裏，它放在每一層之前：`x = x + self.sa(self.ln1(x))`，然後 `x = x + self.ffwd(self.ln2(x))`，另外還有一個 `ln_f` 放在 `lm_head` 之前。論文則把它放在相加之後（「Add & Norm」）；課程說它跟從後來較常見的做法，先做正規化。

**它不是 BatchNorm。** BatchNorm 是對一個批次裏的例子取平均，所以例子之間互相影響。LayerNorm 是對一個位置自己那個向量裏的數字取平均。其他位置、其他序列完全不參與，這與 attention「批次裏的序列互不交談」的規則一致。
"""
    )
    # One vector of 4 numbers through LayerNorm, and the same vector made 10 times larger: the results are the same.
    ln_layer = torch.nn.LayerNorm(4)
    ln_x = torch.tensor([2.0, -1.0, 0.5, 4.5])
    ln_mean, ln_std = ln_x.mean().item(), ln_x.std(unbiased=False).item()
    with torch.no_grad():
        ln_a, ln_b = ln_layer(ln_x), ln_layer(10 * ln_x)
    st.markdown("**LayerNorm by hand: one vector of 4 numbers · 手算 LayerNorm：一個有 4 個數字的向量**")
    st.code(
        f"x                  = {ln_x.tolist()}\n"
        f"mean of x          = {ln_mean:.3f}\n"
        f"spread of x        = {ln_std:.3f}                     # the square root of the mean of the squared distances from the mean\n"
        f"(x - mean) / spread = {[round(v, 3) for v in ((ln_x - ln_mean) / ln_std).tolist()]}\n"
        f"nn.LayerNorm(4)(x)  = {[round(v, 3) for v in ln_a.tolist()]}   # the same: gain starts at 1, bias at 0\n"
        f"nn.LayerNorm(4)(10 * x) = {[round(v, 3) for v in ln_b.tolist()]}   # 10 times larger numbers in, the same numbers out",
        language="python",
    )
    st.markdown(
        """
##### 16.4 Where the LayerNorms stand, and why they come first · LayerNorm 放在哪裏，為甚麼放在前面

**Every LayerNorm of the lecture's final model:**

| Name · 名稱 | Where · 位置 | How many · 數目 |
|---|---|---|
| `ln1` | in front of the multi-head attention of a block: `x = x + self.sa(self.ln1(x))` | one per block · 每個 block 一個 |
| `ln2` | in front of the feed-forward of a block, so after the attention has been added: `x = x + self.ffwd(self.ln2(x))` | one per block · 每個 block 一個 |
| `ln_f` | once, after the last block and in front of `lm_head` | one · 一個 |

With 6 blocks that is 6 × 2 + 1 = 13 LayerNorms. If your list has "after the attention, before the feed-forward" (that is `ln2`), the two that are easy to miss are `ln1`, in front of the attention itself, and `ln_f`, at the very end.

**The paper puts it elsewhere.** The paper writes `LayerNorm(x + Sublayer(x))`: the norm comes after the addition, on the main stream itself ("Add & Norm", called post-norm). The lecture writes `x + Sublayer(LayerNorm(x))`: the norm comes first, on the branch only (pre-norm).

**Why first. What I found:**

1. **Gradients at the start.** Xiong et al. (2020) analyse both placements. With the norm after the addition, the gradients of the layers near the output are large at the start, so a large learning rate makes training unstable; that is why the original Transformer needs a learning-rate warm-up. With the norm first, the gradients are well-behaved from the start, and the warm-up can be dropped.
2. **A clean main stream.** With the norm first, nothing stands on the skip path: from the embeddings to `ln_f` the stream is only ever added to. The gradient can flow straight back along it. GPT-2 made this change.
3. **Why `ln_f` exists.** Because nothing normalises the main stream between blocks, one last LayerNorm is placed in front of the output layer. GPT-2 has one there too.

Sources: [Xiong et al. 2020, On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745); the GPT-2 change as described in [a note on LayerNorm in GPT-2](https://github.com/khgoldberg/llm.c/blob/master/doc/layernorm/layernorm.md) and [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer), which also applies the norm first. I read abstracts and summaries, not the full derivation.

**課程最後的模型裏，全部的 LayerNorm：**上表。6 個 block 就是 6 × 2 + 1 = 13 個 LayerNorm。如果你的清單裏有「attention 之後、feed-forward 之前」（即 `ln2`），容易漏掉的兩個是：attention 本身之前的 `ln1`，以及最後的 `ln_f`。

**論文放的位置不同。** 論文寫的是 `LayerNorm(x + Sublayer(x))`：先相加，再在主線上做 norm（「Add & Norm」，叫 post-norm）。課程寫的是 `x + Sublayer(LayerNorm(x))`：先做 norm，而且只在分支上做（pre-norm）。

**為甚麼放在前面。我查到的原因：**

1. **起步時的梯度。** Xiong 等人（2020）分析了兩種放法。Norm 放在相加之後，靠近輸出的幾層在起步時梯度很大，用較大的學習率會令訓練不穩定；所以原本的 Transformer 需要學習率 warm-up。Norm 放在前面，梯度由一開始就穩定，可以不用 warm-up。
2. **主線保持乾淨。** Norm 放在前面，skip 那條路上就沒有任何東西：由嵌入一直到 `ln_f`，主線只會被加上東西。梯度可以沿着它直接流回去。GPT-2 作了這個改動。
3. **為甚麼有 `ln_f`。** 因為 block 與 block 之間沒有東西對主線做 norm，所以在輸出層之前放最後一個 LayerNorm。GPT-2 在那裏也有一個。

資料來源見上面英文段落的連結。我讀的是摘要和整理，沒有讀完整的推導。

##### 16.5 Dropout: what it does and where it stands · Dropout：它做甚麼，放在哪裏

**What it does.** Your description is right, with two details. During training, each number that passes through is set to 0 with probability `p`, and the numbers that survive are multiplied by 1 / (1 − p), so that the total stays about the same. During evaluation and generation (`model.eval()`) it does nothing. The lecture uses `p = 0.2`.

**Where it stands in the lecture's final model: three places.**

| Where · 位置 | Code · 程式 | What is dropped · 被丟掉的是甚麼 |
|---|---|---|
| inside each head, on the percentages | `wei = self.dropout(wei)` after the softmax | some links between positions: for this pass, a position cannot listen to them |
| at the end of multi-head attention | `out = self.dropout(self.proj(out))` | some numbers of what the attention layer is about to add to `x` |
| at the end of the feed-forward | `nn.Dropout(dropout)` as the last layer of the `Sequential` | some numbers of what the feed-forward is about to add to `x` |

**It stands before the addition, not after the skip connection.** In `x = x + self.sa(self.ln1(x))` the dropout is the last thing inside `self.sa`: it acts on the branch, on what the layer contributes. The main stream `x` passes through the addition untouched. If dropout came after the addition it would also erase parts of `x` itself, the very thing the skip connection is there to carry through. The paper describes the same placement: dropout on the output of each sub-layer, before it is added to the sub-layer's input.

**Why use it.** A model with many weights can lean on a few numbers and memorise the training text. With dropout, any number may be missing in a given pass, so no layer can depend on one of them, and the gap between train and val loss stays smaller. The lecture adds it when the model grows to 10 million weights. In this app, `Head` in `gpt.py` already applies it to the percentages, so every model of the comparison trains with that one dropout and without the other two. Those models are too small to overfit anyway: their largest gap is 0.04.

**它做甚麼。** 你的說法是對的，補兩個細節。訓練時，經過它的每個數字都有 `p` 的機會被設成 0，而留下來的數字會乘以 1 / (1 − p)，令總和大致不變。評估和生成時（`model.eval()`）它甚麼都不做。課程用 `p = 0.2`。

**在課程最後的模型裏，它放在三個地方：**上表。分別是：每個 head 裏面、softmax 之後的百分比上（這一次計算裏，某些位置之間的連結被切斷）；multi-head attention 的最後（attention 這一層即將加到 `x` 上的東西，其中一些數字被丟掉）；feed-forward 的最後（feed-forward 即將加到 `x` 上的東西，其中一些數字被丟掉）。

**它放在相加之前，不是在 skip connection 之後。** 在 `x = x + self.sa(self.ln1(x))` 裏，dropout 是 `self.sa` 裏面最後的一步：它作用在分支上，即這一層貢獻的東西上。主線 `x` 原封不動地通過相加。如果 dropout 放在相加之後，它會連 `x` 本身也抹掉一部分，而 skip connection 要保住的正是 `x`。論文描述的位置相同：dropout 加在每個子層的輸出上，在它與子層的輸入相加之前。

**為甚麼要用它。** 權重很多的模型，可以只依賴少數幾個數字，把訓練文字背下來。有了 dropout，每一次計算裏任何一個數字都可能不見，所以沒有一層可以只依賴其中一個，訓練損失與驗證損失之間的差距就會較小。課程是在模型長到一千萬個權重時才加入它。在這個 app 裏，`gpt.py` 的 `Head` 已經把它用在百分比上，所以比較一節裏的每個模型訓練時都帶着這一個 dropout，另外兩個則沒有。這些模型本來就太小，不會 overfit：最大的差距是 0.04。
"""
    )
    # Dropout on ten ones, in training mode and in evaluation mode.
    drop_layer = torch.nn.Dropout(0.2)
    drop_state = torch.get_rng_state()
    torch.manual_seed(0)
    drop_train = drop_layer(torch.ones(10))
    torch.set_rng_state(drop_state)
    drop_eval = drop_layer.eval()(torch.ones(10))
    st.markdown("**Dropout by hand: ten ones, p = 0.2 · 手算 dropout：十個 1，p = 0.2**")
    st.code(
        f"training:   {drop_train.tolist()}   # some became 0; the others became 1 / (1 - 0.2) = 1.25\n"
        f"evaluation: {drop_eval.tolist()}   # nothing happens",
        language="python",
    )

    st.caption(
        "The comparison at the end of the “Get into GPT” tab measures what skip connections and LayerNorm do to this app's small models.  \n"
        "「Get into GPT」分頁最後的比較，量度了 skip connection 和 LayerNorm 對這個 app 的小模型有甚麼影響。"
    )

    st.markdown("### Saved for later")
    with st.expander("2 · Let's build the GPT Tokenizer"):
        st.markdown(
            """
[Timestamped English transcript](https://lawwu.github.io/transcripts/zduSFxRajkE.html) · [Original video](https://www.youtube.com/watch?v=zduSFxRajkE) · [Karpathy’s code](https://github.com/karpathy/minbpe)

**What crosses the boundary into GPT?** A tokenizer supplies a list of integer IDs. In lesson 1, one character occupied exactly one position. Here a token can represent part of a character, a whole word, whitespace, or a longer byte sequence. The model still receives `[B,T]` IDs. The amount of readable text that fits in those `T` slots can change. [00:00](https://www.youtube.com/watch?v=zduSFxRajkE&t=0s) · [05:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=350s)

**Start with bytes that cover the input.** In Python, `ord("貓")` gives one Unicode code point. UTF-8 stores that character as three bytes, `[232, 178, 147]`. A tokenizer that starts with IDs 0 through 255 can represent every UTF-8 byte before learning a single merge. A model that reads raw bytes may spend several context positions on one character. [14:56](https://www.youtube.com/watch?v=zduSFxRajkE&t=896s) · [18:15](https://www.youtube.com/watch?v=zduSFxRajkE&t=1095s) · [22:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=1367s)

**Train a byte-pair encoding (BPE) tokenizer by hand.** Start with `banana`. Its bytes are `[98,97,110,97,110,97]`. The pairs `an` and `na` occur twice each. For this example choose `an` to break the tie and give it ID 256. Replace both non-overlapping occurrences. The stream becomes `[98,256,256,97]`. Six positions have become four and the original bytes are recoverable. The next training iteration counts pairs in this shorter stream. [23:50](https://www.youtube.com/watch?v=zduSFxRajkE&t=1430s) · [27:02](https://www.youtube.com/watch?v=zduSFxRajkE&t=1622s) · [28:35](https://www.youtube.com/watch?v=zduSFxRajkE&t=1715s) · [30:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=1836s) · [34:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=2098s)

| Variable | What it holds | Who uses it next? |
|---|---|---|
| `ids` | The current token sequence. Initially one ID per byte. | Counting reads adjacent IDs. A merge rewrites this sequence. |
| `stats[(a,b)]` | Number of adjacent occurrences in the current training sequence. | Training selects a most frequent pair for the next merge. |
| `merges[(a,b)]` | The new ID assigned to a learned pair. In the basic implementation earlier merges get lower new IDs. | Encoding new text selects the available learned pair with the earliest rank. |
| `vocab[id]` | The exact bytes represented by an ID. For the example, `vocab[256]` is `b"an"`. | Decoding concatenates these bytes, then converts the full byte sequence to text. |

**Encoding and decoding use different information.** Training decides the merge order once. Encoding new text replays applicable merges in that order. Recounting the most common pair in every new prompt would change what the same tokenizer means. Decoding joins bytes first because one token can contain only part of a UTF-8 character. The toy example below shows the decoding half. [39:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=2360s) · [42:47](https://www.youtube.com/watch?v=zduSFxRajkE&t=2567s) · [48:21](https://www.youtube.com/watch?v=zduSFxRajkE&t=2901s)

```python
# Give each base byte an ID and store the exact byte it represents.
vocab = {i: bytes([i]) for i in range(256)}
# Record the byte payload of the learned merge for "an".
vocab[256] = vocab[97] + vocab[110]
# These are the four IDs left after merging "an" twice in "banana".
ids = [98, 256, 256, 97]
# Join bytes in order before decoding UTF-8 to recover "banana".
text = b"".join(vocab[i] for i in ids).decode("utf-8")
```

**Which pairs are allowed to merge?** A regex first partitions the text into chunks. BPE operates inside each chunk, so changing the splitting rule can change the IDs even with the same text. GPT-2 and later encodings differ in how they group items such as digits, spaces and contractions. Special tokens have reserved IDs and need an explicit policy so a literal string in user text is handled as intended. Compare ordinary text encoding with intentionally inserting a document boundary. [57:36](https://www.youtube.com/watch?v=zduSFxRajkE&t=3456s) · [01:11:38](https://www.youtube.com/watch?v=zduSFxRajkE&t=4298s) · [01:14:59](https://www.youtube.com/watch?v=zduSFxRajkE&t=4499s) · [01:18:26](https://www.youtube.com/watch?v=zduSFxRajkE&t=4706s)

**How tokenizer choices change the model.** The minbpe exercise rebuilds the steps above. SentencePiece illustrates a different training and normalization pipeline, with options such as byte fallback. A larger vocabulary can shorten sequences but makes the model's embedding and output tables larger. Adding a new ID to a trained system also requires a model row that learns to use it. The lecture extends the idea to quantizing other modalities and returns to spelling, whitespace, arithmetic and multilingual examples. The same content can occupy different numbers of positions. [01:25:28](https://www.youtube.com/watch?v=zduSFxRajkE&t=5128s) · [01:28:42](https://www.youtube.com/watch?v=zduSFxRajkE&t=5322s) · [01:43:27](https://www.youtube.com/watch?v=zduSFxRajkE&t=6207s) · [01:48:11](https://www.youtube.com/watch?v=zduSFxRajkE&t=6491s) · [01:49:58](https://www.youtube.com/watch?v=zduSFxRajkE&t=6598s) · [01:51:41](https://www.youtube.com/watch?v=zduSFxRajkE&t=6701s) · [02:10:20](https://www.youtube.com/watch?v=zduSFxRajkE&t=7820s)

**Pause and predict.** If our table has learned only `an`, how does it encode `ban`? **`[98,256]`.** Both IDs decode to three bytes. Its GPT input length is two. ID 256 has this meaning only in our example tokenizer.
"""
        )

    with st.expander("3 · Let's reproduce GPT-2 (124M)"):
        st.markdown(
            """
[Timestamped English transcript](https://lawwu.github.io/transcripts/l8pRSuU81PU.html) · [Original video](https://www.youtube.com/watch?v=l8pRSuU81PU) · [Karpathy’s code](https://github.com/karpathy/build-nanogpt)

**First make the architecture match a known model.** A checkpoint's `state_dict` maps parameter names to tensors. Inspect the published GPT-2 weights before training anything. The small model has 12 blocks, 12 heads per block, 768 features per position, and a maximum context of 1,024 tokens. Its token embedding has 50,257 rows, one for each tokenizer ID. Dividing 768 features among 12 heads gives 64 per head. These are architecture settings. The loader chooses how many sequences to process together. [00:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=0s) · [03:39](https://www.youtube.com/watch?v=l8pRSuU81PU&t=219s) · [13:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=827s)

**Trace one forward pass.** Token IDs `idx[B,T]` select rows of `wte` (token embeddings). Positions `0…T−1` select rows of `wpe` (position embeddings). Add the two, then send `[B,T,768]` through the blocks. Each block uses causal multi-head attention, a per-position MLP, residual additions and normalization before each sublayer. The last normalization and `lm_head` turn the result into vocabulary scores. To load the published checkpoint, some projection matrices must be transposed because the two implementations store their axes in opposite order. Sampling a continuation from the loaded model checks the full path before starting from random weights. [28:08](https://www.youtube.com/watch?v=l8pRSuU81PU&t=1688s) · [31:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=1860s) · [33:31](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2011s) · [37:02](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2222s) · [41:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2507s)

**Give the training loop a small test.** Read `B*T+1` consecutive IDs. Use the first `B*T` for inputs and the last `B*T` for targets, then reshape each into `[B,T]`. This loader can draw adjacent stretches from one token stream. Each batch row still has its own attention calculation. Cross-entropy measures next-token prediction. Repeat one identical batch to see whether the optimizer can drive its loss down. Then advance the loader so that improving on one batch becomes learning across batches. [45:50](https://www.youtube.com/watch?v=l8pRSuU81PU&t=2750s) · [52:53](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3173s) · [56:42](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3402s) · [01:02:00](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3720s)

**Why the embedding appears twice.** GPT-2 shares `wte.weight` with `lm_head.weight`. On the way in, ID `i` selects row `i`. On the way out, a dot product with that same row scores token `i`. Both uses update the same parameter. For training from scratch the lecture initializes weights deliberately, including smaller residual projections as depth grows, so repeated additions do not inflate the residual stream too quickly. [01:06:14](https://www.youtube.com/watch?v=l8pRSuU81PU&t=3974s) · [01:13:47](https://www.youtube.com/watch?v=l8pRSuU81PU&t=4427s)

**Measure how fast one update runs.** GPU work is asynchronous, so synchronize when timing it. TF32 changes eligible matrix multiplication on supported hardware. BF16 autocast runs selected operations at lower precision. Compilation can fuse operations and reduce overhead. FlashAttention computes attention in tiles to reduce memory traffic. Padding the output width from 50,257 to 50,304 can improve hardware utilization. The tokenizer still produces its original range of IDs. The extra rows supply no new token meanings. Track tokens per second alongside loss. [01:22:18](https://www.youtube.com/watch?v=l8pRSuU81PU&t=4938s) · [01:28:14](https://www.youtube.com/watch?v=l8pRSuU81PU&t=5294s) · [01:39:38](https://www.youtube.com/watch?v=l8pRSuU81PU&t=5978s) · [01:48:15](https://www.youtube.com/watch?v=l8pRSuU81PU&t=6495s) · [02:00:18](https://www.youtube.com/watch?v=l8pRSuU81PU&t=7218s) · [02:06:54](https://www.youtube.com/watch?v=l8pRSuU81PU&t=7614s)

**Decide what one optimizer step means.** AdamW uses gradients and weight decay to update weights. Gradient clipping bounds the gradient norm before the update. A learning-rate schedule starts with warmup and then decays. Gradient accumulation runs several microbatches before an optimizer step. Distributed data parallelism (DDP) puts model copies on multiple devices, gives them different input rows, and averages their gradients. [02:14:55](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8095s) · [02:21:06](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8466s) · [02:26:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=8781s) · [02:34:09](https://www.youtube.com/watch?v=l8pRSuU81PU&t=9249s) · [02:46:52](https://www.youtube.com/watch?v=l8pRSuU81PU&t=10012s)

| Variable | Unit | Job in the training loop |
|---|---|---|
| `B` and `T` | sequences per device per microbatch / tokens per sequence | Their product counts local predictions in one forward/backward pass. |
| `ddp_rank` / `ddp_world_size` | process ID / number of processes | The rank selects a different slice of data. The world size counts participating processes. |
| `grad_accum_steps` | local microbatches per optimizer update | Accumulate gradients, scaling each mean loss by this count for equal-sized microbatches. |
| `total_batch_size` | **tokens per optimizer update** in this script | `B × T × ddp_world_size × grad_accum_steps`. This is a different unit from the `batch_size=4` windows in lesson 1. |

```python
# Toy arithmetic: two sequences on each device, eight token positions in each sequence.
B, T = 2, 8
# Two training processes each handle three microbatches before updating the model once.
ddp_world_size, grad_accum_steps = 2, 3
# Count all next-token targets contributing to that single update: 2 × 8 × 2 × 3 = 96.
tokens_per_update = B * T * ddp_world_size * grad_accum_steps
```

**Read the run three ways.** FineWeb-Edu text is tokenized and split into shards so the loader can stream manageable pieces. Held-out validation loss asks what probability the model gave the actual next tokens. HellaSwag asks it to choose among candidate endings, using length-normalized loss on the ending tokens. Generated samples let us inspect the writing. A fluent sample alone does not give either of the first two measurements. In the lecture, the roughly 10-billion-training-token run exceeded the published small GPT-2 baseline on HellaSwag. A different corpus and one benchmark limit what we can conclude about overall quality. The final segment compares the PyTorch workflow with the `llm.c` implementation. [03:10:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=11421s) · [03:23:10](https://www.youtube.com/watch?v=l8pRSuU81PU&t=12190s) · [03:28:23](https://www.youtube.com/watch?v=l8pRSuU81PU&t=12503s) · [03:43:05](https://www.youtube.com/watch?v=l8pRSuU81PU&t=13385s) · [03:56:21](https://www.youtube.com/watch?v=l8pRSuU81PU&t=14181s)

**Pause and predict.** If memory forces you to halve `B`, which setting keeps both the context length and the tokens per optimizer update fixed? With the same devices, **double `grad_accum_steps`**. Each pass is smaller, but one update still sees the same number of targets.
"""
        )
