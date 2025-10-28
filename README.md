# Mini xLSTM Explainer

This repository contains a **toy implementation** of the xLSTM concept designed for
study and experimentation. The goal is to keep the code compact so you can trace
how each idea relates to the original architecture while still being able to run
a small language modelling experiment on your laptop.

## Repository layout

```
.
├── requirements.txt          # Python dependencies (PyTorch + requests)
├── src/
│   └── xlstm_mini/
│       ├── __init__.py        # Public API shortcuts
│       ├── data.py            # Tiny Shakespeare dataset loader
│       └── model.py           # Mini xLSTM cell and stacked module
└── train.py                   # Minimal training script
```

## Suggested dataset

The training script is configured to download **Tiny Shakespeare**, a 1 MB
character-level dataset curated by Andrej Karpathy. It is tiny enough to fit in
memory, yet rich enough to observe interesting learning dynamics when training
recurrent models. The dataset is automatically downloaded the first time you run
`train.py` and stored under `./data/tiny_shakespeare.txt`.

If you want to explore alternatives, try:

* [wikitext-2](https://huggingface.co/datasets/wikitext) – slightly larger and more varied vocabulary.
* [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) – short story dataset popular for small language models.

## Getting started

1. **Install dependencies** (use a fresh virtual environment):

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use `.venv\\Scripts\\activate`
   pip install -r requirements.txt
   ```

2. **Run the training loop**:

   ```bash
   python train.py --epochs 3 --batch-size 32 --block-size 128 --hidden-size 256
   ```

   The default configuration is intentionally small. Increase the number of
   layers, hidden size, or sequence length gradually to see how they influence
   training dynamics and GPU memory usage.

3. **Generate text** (optional quick experiment):

   After training, run the snippet below in a Python shell to sample from the
   model. It reuses the dataset vocabulary utilities to decode characters:

   ```python
   import torch
   from src.xlstm_mini import MiniXLSTM, TinyShakespeareDataset
   from train import main as train_main

   # Load dataset + vocab
   dataset = TinyShakespeareDataset()
   model = MiniXLSTM(input_size=dataset.vocab_size, hidden_size=256)
   model.eval()

   state = None
   idx = torch.randint(0, dataset.vocab_size, (1,))
   generated = []
   for _ in range(200):
       one_hot = torch.nn.functional.one_hot(idx, num_classes=dataset.vocab_size).float()
       logits, state = model(one_hot, state)
       probs = torch.softmax(logits, dim=-1)
       idx = torch.multinomial(probs, num_samples=1)
       generated.append(dataset.itos[int(idx)])
   print("".join(generated))
   ```

   This sampling loop is purposely naive—it keeps the code short and exposes the
   recurrent state transitions clearly. Improve it as part of your study
   exercises (e.g., add temperature scaling or nucleus sampling).

## Learning checkpoints

As you work through the repository, consider the following exercises:

1. **Trace the forward pass** in `MiniXLSTMCell` and compare it to `nn.LSTMCell`.
   What do the additional context parameters buy you? Try disabling layer
   normalization to see the effect on training stability.
2. **Experiment with embeddings** by replacing the one-hot encoding in
   `train.py` with an `nn.Embedding` layer—measure the change in convergence and
   speed.
3. **Scale the model** by adding more layers or hidden units. Monitor gradient
   norms and adjust the clipping value if needed.
4. **Swap datasets** using one of the suggestions above. Note the vocabulary
   size and adjust the model hyperparameters accordingly.

Happy studying!
