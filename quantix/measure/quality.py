"""Task accuracy via lm-evaluation-harness, scored against a temporary llama-server."""

from ..config import DEFAULT_CTX_SIZE, DEFAULT_HOST, DEFAULT_NGL, DEFAULT_PORT
from ..engine.llamacpp import running_server


def _import_lm_eval():
    """Import lm-evaluation-harness, the [eval] extra, on first use."""
    try:
        import lm_eval
    except ImportError as e:
        raise ImportError(
            "MMLU/GSM8K evaluation requires lm-evaluation-harness. "
            "Install it with: pip install 'quantix[eval]'"
        ) from e
    return lm_eval


def mmlu_accuracy(
    model: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    ngl: int = DEFAULT_NGL,
    limit: int | float | None = None,
) -> float:
    """Evaluate a GGUF model on MMLU and return its accuracy.

    Uses the *generative* MMLU variant (the model writes out the answer
    letter, scored by exact match) rather than the harness's default
    loglikelihood scoring: llama-server's /v1/completions only returns
    logprobs for newly generated tokens, not for echoed prompt/continuation
    tokens, so the usual echo-and-score approach cannot work against it.

    Args:
        model: Path to the GGUF file to evaluate.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.
        limit: Optional cap on examples per subject (for quick smoke tests).

    Returns:
        MMLU accuracy: correct answers / number of questions.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    lm_eval = _import_lm_eval()

    with running_server(model, host, port, ctx_size, ngl):
        results = lm_eval.simple_evaluate(
            model="gguf",
            model_args={"base_url": f"http://{host}:{port}"},
            tasks=["mmlu_generative"],
            limit=limit,
        )

    return results["results"]["mmlu_generative"]["exact_match,get_response"]


def gsm8k_accuracy(
    model: str,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    ngl: int = DEFAULT_NGL,
    limit: int | float | None = None,
) -> float:
    """Evaluate a GGUF model on GSM8K and return its accuracy.

    Starts a temporary llama-server for `model`, points lm-evaluation-harness's
    `gguf` backend at it, runs the `gsm8k` task (5-shot, generate_until: the
    model writes out its reasoning and a final numeric answer), and tears the
    server down afterward. Unlike MMLU's default scoring, GSM8K is already
    generate_until-based, so it works against llama-server's /v1/completions
    without needing the generative-variant workaround `mmlu_accuracy` uses.

    Args:
        model: Path to the GGUF file to evaluate.
        host: Address to bind the temporary server to.
        port: Port to bind the temporary server to.
        ctx_size: Prompt context size.
        ngl: Number of layers to offload to the GPU.
        limit: Optional cap on the number of test examples (for quick smoke tests).

    Returns:
        GSM8K accuracy under the "flexible-extract" filter (the last
        number-like token in the model's response): correct answers / number
        of questions.

    Raises:
        FileNotFoundError: If llama-server hasn't been built.
        TimeoutError: If the server doesn't become ready in time.
    """
    lm_eval = _import_lm_eval()

    with running_server(model, host, port, ctx_size, ngl):
        results = lm_eval.simple_evaluate(
            model="gguf",
            model_args={"base_url": f"http://{host}:{port}"},
            tasks=["gsm8k"],
            limit=limit,
        )

    return results["results"]["gsm8k"]["exact_match,flexible-extract"]
