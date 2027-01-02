# Metrics: what is measured and why

The evaluations run the assistant on [100 questions](../../evals/datasets/CURATION.md): 80 that the PDFs answer and 20 that they don't. This page explains which metrics score the answers, why they were chosen, and what they can't show. The scores are in [results.md](results.md).

## The idea: score each step on its own

A wrong answer can have two causes. Either the search didn't find the right passage, or the model didn't use it properly. The first calls for changes to the search, the second for changes to the prompt or the model. One overall score would hide which of the two went wrong, so each step has its own metrics:

| Step | Question | Metrics |
|---|---|---|
| Search | Did the right passages reach the model? | Hit rate, recall, precision, MRR, nDCG, context precision, context recall |
| Answer | Is the answer supported, on topic and correct? | Faithfulness, answer relevancy, answer correctness |
| Behaviour | Does it refuse when it should, and cite properly? | Refusal rates, citation validity, citation placement |
| Operation | What does it cost, and how long does it take? | Cost and latency per question |

## Two ways of scoring

- **Calculated by code:** the retrieval scores from hit rate to nDCG, the citation scores, cost and latency. They are free and give the same result for the same answer.
- **Scored by a judge model:** whether a statement is supported can't be decided by counting. A second model, `gpt-6.2-sol`, reads the answer and decides. [Ragas](https://docs.ragas.io) supplies five of these metrics; the refusal verdict is defined in this project.

The judge is a different and stronger model than the one that answers users (`gpt-4.1-mini`) and the one that generated the questions (`gpt-6.1-terra`). Models tend to rate their own output too kindly.

Whatever can be calculated is calculated. The judge is used only where understanding the text is necessary, because it costs money and can be wrong.

## Search

The app hands the 4 best passages to the model. The evaluations also look at the 10 best, which shows whether a missing page was just outside the top 4.

| Metric | What it tells | Why it was picked |
|---|---|---|
| Hit rate at K | Is at least one right page in the top K? | Finds total misses |
| Recall at K | What share of the needed pages is in the top K? | The key score for questions that need several pages |
| Precision at K | What share of the top K passages comes from a right page? | Shows how much of the model's input is noise |
| MRR | How high is the first right page? | Shows right pages that are ranked too low |
| nDCG at K | How good is the order as a whole? | One number for comparing rankings |
| Context precision (judge) | Are the useful passages ranked first? | Judges the text itself, not the page number |
| Context recall (judge) | What share of the reference answer do the passages support? | Shows when the right page was found, but not the right passage on it |

**Why pages and not passages as labels?** A passage is a slice of 180 words. If that size changes, every label based on passages becomes invalid, while page numbers stay correct.

**What they can't show:** some rules appear in two documents, and only the pages listed for the question count. A long page is split into several passages, so finding the page doesn't guarantee finding the right passage. That is why context recall is measured as well.

## Answer

| Metric | How it works | Why it was picked | Weakness |
|---|---|---|---|
| Faithfulness | The judge splits the answer into statements and checks each one against the passages. The score is the share of supported statements. | Detects invented content, the most harmful error of an HR assistant | Says nothing about whether the question was answered |
| Answer correctness | Compares the statements of the answer and of the reference answer (75%) and the similarity of the two texts (25%) | The only metric that compares with the expected answer | Strict: correct extra details lower the score |
| Answer relevancy | The judge writes the question that the answer would fit. The score is its similarity to the real question. | Detects evasive or off-topic answers | Separates answers poorly: most scores lie close together |

Single scores of the judge can be wrong. In the baseline, one answer got 0.33 for faithfulness, although the passages support the claims that were checked by hand. Averages over many questions are more reliable, and conclusions about a single question should come from reading its answer.

## Behaviour

| Metric | How it works | Why it was picked |
|---|---|---|
| Correct refusals | Share of the 20 unanswerable questions that the app refuses | An invented HR rule is worse than no answer |
| False refusals | Share of the 80 answerable questions that it refuses | An assistant that refuses everything would score perfectly on the first metric |
| Citation validity | Share of citations that point to an existing passage | Finds invented citations |
| Citation placement | Share of sentences that carry a citation where one is expected | Citations collected at the end don't show which passage supports which statement |

The refusal verdict comes from the judge, because refusals are worded in many ways and a list of fixed phrases would miss some. The verdict is not always stable: for one question, the same kind of answer was called "refused", then "answered", then "refused" in three runs.

Citation placement follows simple rules:

- A sentence counts as covered if it has a citation.
- A paragraph of up to three sentences may carry one citation at its end.
- A list is covered by a citation in the line that introduces it, as in "The holidays are [1]:".

The metric checks only where citations are, not whether the cited passage supports the sentence.

## Cost and latency

Every request is counted, and its cost is calculated exactly. That showed where the money goes: in the baseline, the judge caused 99% of the cost of $4.27, and answering all 100 questions cost about $0.06.

Latency is measured on a local machine, so it is not the latency of the deployed app.

## Left out on purpose

Ragas also offers noise sensitivity and entity recall. Both overlap with the metrics above and would add judge cost for little new insight.

## Settings that can affect the scores

- **One sample for answer relevancy:** Ragas asks the judge three times by default. Here it asks once; [problems-and-solutions.md](problems-and-solutions.md) explains why.
- **Fixed Ragas version (0.4.3):** the prompts of the metrics change between versions, so scores are comparable only within one version.
- **Fixed reasoning effort of the judge (medium):** it is set in the code and recorded with each run.
