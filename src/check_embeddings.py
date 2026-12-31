"""Optional independent comparison of the frozen ESM-2 vectors."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def main():
    data = Path(__file__).resolve().parents[1] / "data"
    receptors = pd.read_csv(data / "receptors.csv").sort_values("receptor")
    name = "facebook/esm2_t6_8M_UR50D"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()
    vectors = []
    with torch.no_grad():
        for sequence in receptors.receptor_sequence:
            tokens = tokenizer(sequence, return_tensors="pt")
            hidden = model(**tokens).last_hidden_state[0, 1:-1]
            assert len(hidden) == len(sequence)
            vectors.append(hidden.mean(0).numpy())
    expected = np.load(data / "esm2.npy")
    print("Max absolute difference:", np.max(np.abs(expected - vectors)))
    np.testing.assert_allclose(vectors, expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    main()
