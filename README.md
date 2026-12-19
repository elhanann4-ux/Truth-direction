\# Truth-direction interventions in Llama-2-13B



In the Geometry-of-Truth paper, the authors show that a truth-direction vector can be extracted from a model's activation. For a prompt given by a statement ending with a period (such as "The city of London is in France.", or "The Spanish word 'jirafa' means 'giraffe'."), they extract the truth-direction vector from an activation at last token position ("." or "'."). They then add or subtract it at certain layers and token position of activations of queries of the form STATEMENT + " This statement is:", preceded by a few-shot prompt whose examples end in ' TRUE' or ' FALSE'. They show that this can significantly affect the model's output probabilities P(TRUE) - P(FALSE). 



I investigate whether the truth vector is independent of token position, the effect of choosing the intervention position, and whether the effect of intervention at the same token position the truth direction was extracted from has a stronger effect over intervention at a different token position. I show a clear difference between truth vectors extracted from different positions (cosine 0.35), and a stronger effectiveness on P(TRUE) - P(FALSE) when extraction and intervention are done at matching token positions vs mismatching token positions.



\## Setup

\- Model: Llama-2-13B (fp16)

\- Truth direction: mass-mean (μ\_T − μ\_F), layer 14, trained on cities + neg\_cities, at one of two token positions

\- Intervention: ±direction added at layers 8–14, at one of two token positions

\- Evaluation: sp\_en\_trans, few-shot prompt from the paper; metric P(TRUE) − P(FALSE)

\- Check: decoded tokens at each position (note: the "period" token is `'.`)



\## Results

Baseline $P(\\text{TRUE}) - P(\\text{FALSE})$: true statements $+0.784$, false statements $-0.914$.



\*\*Shift from baseline\*\*, mean \[95% paired bootstrap CI]



| direction | Add (false stmts) @ last word | Add (false stmts) @ `'.` | Subtract (true stmts) @ last word | Subtract (true stmts) @ `'.` |

|:--|:-:|:-:|:-:|:-:|

| v\_word | +0.573 \[+0.506, +0.640] | +0.820 \[+0.779, +0.863] | −0.791 \[−0.822, −0.760] | −0.391 \[−0.401, −0.381] |

| v\_period | +0.284 \[+0.232, +0.340] | +1.184 \[+1.149, +1.218] | −1.394 \[−1.426, −1.360] | −1.543 \[−1.558, −1.528] |



\*\*Paired comparisons\*\*, mean \[95% CI]; positive = first term has the stronger effect



| comparison | Add (false stmts) | Subtract (true stmts) |

|:--|:-:|:-:|

| v\_word − v\_period @ last word | +0.288 \[+0.253, +0.325] | −0.603 \[−0.638, −0.569] |

| v\_word − v\_period @ `'.` | −0.364 \[−0.388, −0.342] | −1.153 \[−1.168, −1.136] |

| last word − `'.` (v\_word) | −0.248 \[−0.330, −0.166] | +0.400 \[+0.371, +0.429] |

| last word − `'.` (v\_period) | −0.900 \[−0.965, −0.832] | −0.149 \[−0.176, −0.124] |

| matched − mismatched | +0.652 \[+0.608, +0.698] | +0.550 \[+0.518, +0.581] |



\*\*Truth directions\*\* (layer 14, mass-mean, cities + neg\_cities)



| | v\_word (last word) | v\_period (`.`) |

|:--|:-:|:-:|

| norm | 10.19 | 8.91 |



\## Interpretation



The two truth vectors have similar length (with norm ratio of $\\|v\_{\\text{word}}\\| / \\|v\_{\\text{period}}\\| \\approx 1.14$) and cosine similarity: 0.348 (two random directions in $\\mathbb{R}^{5120}$ give about $1/\\sqrt{5120} \\approx 0.014$), so they both share some mutual generic "truth direction". However, there seems to be also a position-specific effect, which combines two separate parts: Whether the direction was extracted from the last token, and whether the direction was extracted from the same position as the intervention.



For adding truth direction to false statement, intervention position has the strongest effect, with intervention position at last word decreasing the effect by -0.900 \[-0.965, -0.832] over "." when using the truth vector $v\_{\\text{period}}$. When intervening at the word position, we can see the matching factor: intervening at word position with $v\_{\\text{word}}$ truth vector has a stronger effect over $v\_{\\text{period}}$. For subtracting truth direction to true statements, the extraction position has the strongest effect, with extraction at last word position decreasing the effect by -1.153 \[-1.168, -1.136] when intervening at ".". Here we can see the matching factor in the other component: If we use $v\_{\\text{word}}$, intervening at word position has a stronger effect than intervening at period position. Overall, matching positions have stronger effect than matching positions: they increase the effect by +0.652 \[+0.608, +0.698] and +0.550 \[+0.518, +0.581] respectively. 



\## Caveats

\- One model, one evaluation dataset, one probe dataset, only two pairs of token positions

\- The period token in the cities dataset is ".", while in the Spanish-English dataset it is "'."

\- The intervention is done at all layers in the range 8-14, so that we get an accumulative effect, while extraction is only done at layer 14



\## Reproducing

\- Hardware: 2× T4 (Kaggle) or one GPU ≥ 32 GB; runtime ≈ 12 min

\- torch 2.11.0, transformers 5.20.2, nnsight 0.8.4, Python 3.13

\- Accept the Llama-2 license on Hugging Face; provide a token (Kaggle secret, HF\_TOKEN, or `hf auth login`)

\- Run all cells



\## Acknowledgements

\- Datasets and few-shot prompt: Marks \& Tegmark, \[The Geometry of Truth](https://arxiv.org/abs/2310.06824) (repo pinned at `5d1c630`)

\- Experiment structure adapted from ARENA 1.3.1; reimplemented with nnsight

