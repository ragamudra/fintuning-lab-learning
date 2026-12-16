# LLM Fine-Tuning Learning Lab

A practical, hands-on learning path for understanding, fine-tuning and evaluating existing language models. The project is designed around implementation first, with enough internals to understand what the code is doing.

**Live dashboard:** https://ragamudra.github.io/fintuning-lab-learning/

## How this learning space works

There are two complementary places to learn:

- **ChatGPT conversation = scratchpad.** Use it freely: paste code, notebook outputs, screenshots and questions; ask for another explanation; challenge an answer; or explore a side question. There is no need to keep the conversation in lesson order.
- **This GitHub Pages site = the durable learning library.** It holds the structured sessions, runnable exercises, expected shapes and outputs, quizzes, and explanations worth retaining. When a question produces a useful clarification, add it to the relevant session or the Concept notebook.

The intention is to keep the learning interactive without losing what has already been learned.

## Learning principles

- Approximately 70% implementation and 30% concepts/internals.
- Work in Google Colab initially, using small models and manageable examples.
- Explain shapes, transformations and code behaviour before introducing abstractions.
- Prefer straightforward variables and sequential code before Python classes or more advanced abstractions. Introduce classes when they become useful, not as a prerequisite.
- Do not build a Transformer from scratch as the goal. The goal is to fine-tune existing models, understand the training process, and evaluate the result.
- Use synthetic or public data in the repository. Do not commit confidential customer conversations, credentials, API keys or private business data.

## Current sessions

| Session | Topic | Main learning outcomes |
|---|---|---|
| 1 | Tensors and parameters | Tensor shapes, arithmetic, matrix multiplication, trainable weights and biases, `nn.Linear`. |
| 2 | Learning and backpropagation | Forward pass, loss, gradients, optimizer updates, gradient accumulation, `zero_grad()`, and a complete mini training loop. |
| 3 | Tokenisation and embeddings | Qwen tokenizer, token strings and IDs, decoding, token counts, toy embeddings, and inspecting Qwen's embedding table. |
| 4 | Transformers and self-attention | Transformer configuration, Q/K/V, attention scores and weights, causal masking, multi-head attention, residuals, LayerNorm and MLP. |

Session 4 includes both a class-based reusable implementation and a beginner-friendly complete attention flow written without a class or `self`.

## Key concepts clarified in the Concept notebook

The dashboard's Concept notebook records the following clarifications:

1. **`nn.Linear`:** a learnable affine transformation, `y = xWᵀ + b`. It maps the last input dimension from `in_features` to `out_features`; it does not itself perform attention.
2. **Q, K and V:** the same token representations are passed through separate learned projections. Queries are compared with keys; attention weights use the values to form the retrieved representation.
3. **Scores versus weights:** `Q @ K.T / sqrt(d_k)` produces raw scores. Softmax turns them into attention weights.
4. **Causal masking:** future-position scores are replaced with negative infinity before softmax; their resulting attention weights become zero.
5. **Out-of-place masking:** `masked_scores = scores.masked_fill(...)` creates a new tensor and leaves `scores` unchanged. `masked_fill_(...)` is the in-place variant.
6. **Random decimal values:** exact values depend on input tensors, initialised weights, random seeds and random-number consumption order. Shapes and operations matter more than memorising sample decimals.
7. **Class syntax:** `self` stores layers on a reusable Python object. The same computation can first be learned using ordinary variables.

## Running the exercises

1. Open the [live dashboard](https://ragamudra.github.io/fintuning-lab-learning/).
2. Open the relevant session.
3. Use the **Copy code** button on a code cell.
4. Paste into Google Colab and run the cells in the order indicated. Some exercises intentionally reuse variables from a previous exercise; their comments say what must already exist.
5. Compare your output with the expected shapes or explanation.
6. Tick the exercise only after you have run it and understand the result.
7. Use the quiz to check conceptual understanding.

### Session 4 cell dependencies

- Exercise 1 only loads the Qwen configuration.
- Exercises 2, 3 and 4 are sequential: Exercise 3 uses Q/K/V from Exercise 2; Exercise 4 uses the scores from Exercise 3.
- Exercise 5 defines a reusable multi-head attention class.
- Exercise 6 defines a Transformer block that uses the class from Exercise 5.
- Exercise 7 tests the Transformer block from Exercises 5 and 6.
- The **Beginner-friendly version without a class or self** is a self-contained alternative and can be run independently.

## Progress and data storage

The dashboard saves checkmarks, quiz scores and lab notes in the browser's `localStorage`.

- Progress is local to the browser and device. It is not automatically synchronised between browsers or computers.
- Use **Scores & notes → Export progress** to download a JSON backup.
- Clearing browser site data can remove locally stored progress. Export a backup periodically.
- The website is static. It does not send notes or quiz responses to a server.

## Project structure

```
fintuning-lab-learning/
├── index.html   # Dashboard, lessons, runnable code, quizzes and local progress
└── README.md    # Project guide, learning approach and maintenance instructions
```

GitHub Pages serves `index.html` from the root of the `main` branch.

## How to add the next session

When a new session is ready, update the dashboard and this README in the same change.

1. **Add a navigation tab** with a unique `data-view` value, such as `s5`.
2. **Add an overview card** linking to that view using `data-open="s5"`.
3. **Add a lesson section** with `class="view"` and `id="s5"`. Give every code cell a unique ID and a Copy button. Use unique checkbox IDs such as `s5a`, `s5b`, etc.
4. **Add a quiz** under `qs[5]`. Each question uses the format `[question, [options], correctOptionIndex, explanation]`. Add the quiz container and Check answers / Reset buttons.
5. **Update quiz initialisation and score history** so the new session is included in `renderQuiz`, `renderScores` and the score table.
6. **Update the completion counter logic** in `updateStats()` to include the new session's quiz status. The exercise count itself is derived from all elements with class `.exp`.
7. **Update this README** with the new session topic, outcomes, cell dependencies and any important clarifications.
8. **Verify** all IDs are unique, code cells are present, quiz data parses, the navigation opens each section, and progress still saves/loads.
9. Commit the changes to `main`. GitHub Pages will build and deploy automatically. Check the Actions tab before considering the live site updated.

### Content quality checklist for future updates

- Every exercise has a purpose, runnable code, expected output or expected shape, and a completion checkbox.
- Code cells clearly state whether they are standalone or depend on variables from a previous cell.
- Explain unfamiliar syntax before relying on it. Prefer non-class code first when it teaches the same concept clearly.
- Put clarifications from the scratchpad into the Concept notebook so the same confusion does not need to be solved again.
- Keep the dashboard aligned with the current learning path; mark future modules as planned rather than presenting them as completed.

## Planned learning path after Session 4

The next stage moves from architecture concepts to fine-tuning existing models:

| Planned session | Focus |
|---|---|
| 5 | Load Qwen with Hugging Face, run inference and inspect model/tokenizer inputs and outputs. |
| 6 | Prepare a small instruction dataset and perform supervised fine-tuning (SFT). |
| 7 | Fine-tune using LoRA / QLoRA and understand which parameters are trainable. |
| 8 | Evaluate base versus fine-tuned model behaviour with a small, repeatable evaluation set. |

The working application example is enterprise conversation understanding: extracting structured fields such as intent, sentiment, payment outcome and next action. Start with synthetic or public examples, not confidential customer data.

---

This is a living learning project. The conversation is where questions happen; the dashboard and this guide preserve the useful learning.
