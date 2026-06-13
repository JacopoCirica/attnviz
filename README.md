# attnviz

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JacopoCirica/attnviz/blob/main/examples/colab_demo.ipynb)

Interactive attention visualization for modern transformer LMs — Qwen3, Llama,
Mistral, GPT-2, and anything else on the Hugging Face hub — inside Jupyter,
Colab, or VS Code notebooks.

Inspired by [BertViz](https://github.com/jessevig/bertviz), rebuilt for models
and sequence lengths BertViz predates:

- **GQA-era models**: works with grouped-query attention out of the box
  (HF materializes weights at query-head granularity with eager attention).
- **Long sequences**: per-query top-k sparsification + uint8 quantization keep
  the payload small, and the UI virtualizes token rows and renders edges on a
  canvas — thousands of tokens scroll smoothly instead of hanging the notebook.
- **Zero servers**: self-contained HTML+JS injected into the cell, or exported
  as a standalone `.html` file.

## Install

```bash
pip install git+https://github.com/JacopoCirica/attnviz.git
# or, from a clone:
pip install -e .
```

Or try it in the browser: open
[examples/colab_demo.ipynb](examples/colab_demo.ipynb) in Colab via the badge
above (T4 GPU runtime recommended).

## Quick start

```python
from attnviz import get_attention, head_view

data = get_attention(
    "Qwen/Qwen3-0.6B",
    text="The cat sat on the mat because it was tired.",
)
head_view(data)
```

For long inputs, embed a subset of layers (and/or fewer top-k edges per token)
to keep the notebook responsive:

```python
data = get_attention(model, long_trajectory, tokenizer=tok, max_tokens=4096)
head_view(data, layers=[0, 8, 16, 24], top_k=16, html_file="attn.html")
```

Already have attention weights from your own forward pass? Skip extraction:

```python
from attnviz import from_attentions

out = model(input_ids, output_attentions=True)
data = from_attentions(out.attentions, tokens=tokenizer.convert_ids_to_tokens(input_ids[0]))
head_view(data)
```

## UI

- **layer** dropdown switches layers; colored **head chips** toggle heads.
- **Hover a left (query) token** to see where it attends; **hover a right
  (key) token** to see what attends into it. The opposite column is tinted by
  attention weight, so you can spot strong links even when they're offscreen.
- **Click** a token to pin the selection while you scroll.
- **min w** slider hides faint edges in the overview rendering.

## Notes

- The model is loaded with `attn_implementation="eager"` — flash/SDPA kernels
  don't materialize attention weights. Expect eager to be slower and more
  memory-hungry for very long inputs (weights are O(seq²) per layer).
- Decoder-only self-attention for now; encoder-decoder cross-attention views
  are not implemented yet.
- As with all attention visualization: attention weights are not explanations
  of model behavior, just a window into the computation.
