# layerbisect

Find the first layer where two runs of the same model diverge.

Different inference setups (attention implementations, ports to other engines, edited weights) can silently produce worse outputs with no error. layerbisect runs both setups on the same input, compares the output of every layer, and reports the first layer that differs by more than normal rounding error.

**Status:** early prototype. Supports Hugging Face models.
