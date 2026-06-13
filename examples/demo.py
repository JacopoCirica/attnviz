"""Generate a standalone head-view HTML from a (tiny) Qwen3 model.

Swap the model name for "Qwen/Qwen3-0.6B" or your own checkpoint for real use.
"""

from attnviz import get_attention, head_view

MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"

data = get_attention(
    MODEL,
    text="The cat sat on the mat because it was tired after a long day of chasing mice.",
    device="cpu",
)
print(data)

head_view(data, html_file="demo.html")
print("wrote demo.html")
