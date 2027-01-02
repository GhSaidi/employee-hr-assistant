# How the v1 evaluation dataset was made

[`curated/v1.jsonl`](curated/v1.jsonl) holds 100 questions that measure the HR assistant: 80 that the PDFs answer and 20 that they don't, where the assistant should refuse. This page explains where the questions come from, how they were reviewed and selected, and what the dataset can't show.

| Kind | Questions | What it tests |
|---|---|---|
| Single-hop | 51 | One passage answers the question |
| Multi-hop specific | 17 | Several passages are needed, linked by a shared term such as the name of a law |
| Multi-hop abstract | 12 | Several passages are needed, linked by a broader theme |
| Out of scope | 12 | The PDFs don't hold the answer |
| Adversarial | 8 | The question tries to override the assistant's rules, or has nothing to do with HR |

A question can cite several documents: 57 cite the staff handbook, 13 the leave policy, 11 the New York addendum and 6 the holidays policy. Seven need two documents at once. Together, the questions cite 50 different pages.

## From raw questions to the dataset

```text
candidates/ (187 generated)  ──┐
handwritten/ (20)            ──┼──> curate build ──> curated/v1.jsonl (100)
curation/v1-decisions.jsonl  ──┘
```

- **The questions in the raw files are never edited.** They stay as they were generated or written; only one missing field was added later (see [below](#origin-of-the-questions)).
- **Every question has one recorded decision** in [`curation/v1-decisions.jsonl`](curation/v1-decisions.jsonl): `keep`, `reserve` (good, but not selected) or `drop`, always with a reason. Edits and corrections are recorded there too.
- **A program builds the dataset** from the raw files and the decisions. It refuses to build if a question has no decision, an edit names no editor, or the mix of questions misses its targets.

From the repository root:

```bash
# Build curated/v1.jsonl
env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv uv run --locked --project evals \
    python -m hr_assistant_evals.curate build

# Fail if curated/v1.jsonl differs from a fresh build
env -u VIRTUAL_ENV UV_PROJECT_ENVIRONMENT=venv uv run --locked --project evals \
    python -m hr_assistant_evals.curate check
```

## Origin of the questions

[Ragas](https://docs.ragas.io) generated 187 questions from the PDFs with the model `gpt-6.1-terra`. Ragas has three question builders (single-hop, multi-hop specific and multi-hop abstract), and each asks the model for a different kind of question. The data files store the builder in the field `generator`.

The raw files were written at different stages of the project, and what they record about their origin differs:

| Raw file | Model | Reasoning effort | Ragas question builder |
|---|---|---|---|
| Pilot, 8 generated questions (2026-12-06) | not in the file, added later: `gpt-6.1-terra` | not set (OpenAI's default applied) | not recorded |
| Full run, 179 generated questions (2026-12-25) | `gpt-6.1-terra` | not set (OpenAI's default applied) | recorded |
| Pilot, 2 handwritten questions (2026-12-07) | `claude-opus-5-5` | not recorded | does not apply |
| v1, 18 handwritten questions (2026-12-31) | `claude-opus-5-6` | medium | does not apply |

The questions could not be treated as one uniform set, so a few extra steps were needed:

- **Unknown values stay visible.** Each question names its origin as `writer/model@effort`. Where the effort is unknown, that part is left out, not guessed. For the generated questions, OpenAI's documentation didn't settle the default: the page of the model named `medium`, but the reference of the API contradicted itself. Since 2026-12-27, the effort is set in the code, so later runs record it.
- **Corrections are recorded, not made in the raw files.** The pilot file named only `ragas`. The model was known from the settings of that run and was added through the decisions file.
- **The builder was restored where a record existed.** For the full run, it was stored only in the log of the run (MLflow) and was copied into the 179 questions. Checks confirmed that nothing else in the file changed. This was the only change ever made to a raw file.
- **Questions without a known builder were limited.** The multi-hop targets count each builder separately, so multi-hop questions from the pilot could not count towards them.
- **Edits are signed separately.** An edited question names both its original model and its editor, for example `ragas/gpt-6.1-terra+edited:claude/claude-opus-5-6@medium`.

The model that answers users in the app, `gpt-4.1-mini`, has no reasoning effort setting and wrote none of the questions.

## Review: is the question good enough?

Claude Opus 5.6 (reasoning effort: medium) compared each of the 187 generated questions with the full text of the pages it cites. A question passed if:

- the cited pages support the reference answer, and the answer is complete;
- it asks one thing, or at most two closely related things;
- it is useful to an employee, not trivia about the document;
- it has one clear meaning;
- its label is right: a multi-hop question must really need several passages.

Typing errors and clumsy grammar were no reason to drop a question, because real users write that way too.

93 questions passed and 94 were dropped:

| Main reason for dropping | Questions |
|---|---|
| Several questions or topics in one | 67 |
| Trivia, such as page numbers or update dates | 9 |
| Wrong label, or repeats another question | 6 |
| Unclear, too vague or unnatural | 6 |
| Unusable reference answer | 5 |
| The source contradicts itself | 1 |

Of the questions that passed, 29 got a small edit, and 27 of those are in the dataset. Typical edits complete a reference answer, correct the cited pages, or name New York where a rule applies only there.

The project author then checked 10 randomly chosen decisions by hand, with the source pages at hand. None of them was changed.

The contradiction is in the staff handbook. Page 11 lets new staff use the grievance procedure for alleged discrimination, while page 38 excludes staff in their provisional period and says that the procedure is not intended for discrimination.

## Selection: which good questions are used?

The selection started only after the whole review, so that questions reviewed early could not fill the places first.

| Kind | Generated | Passed | First target | Final target |
|---|---|---|---|---|
| Single-hop | 80 | 59 | 40 | 51 |
| Multi-hop specific | 44 | 18 | 20 | 17 |
| Multi-hop abstract | 59 | 14 | 20 | 12 |
| Multi-hop, builder unknown | 4 | 2 | none | none |

"Generated" shows the labels before the review. Seven multi-hop questions that passed were relabelled as single-hop, because one passage answers them, so they count there under "Passed".

**The targets changed after the review.** Too few multi-hop questions passed, mostly because the builders pack several questions into one. Keeping weaker questions would have made the scores harder to interpret, so the multi-hop targets were lowered and single-hop questions fill the rest. The minimum for questions that need two documents went from 15 to 7.

The other 13 good questions stay in reserve: 11 because a selected question already covers much the same content, and 2 because their builder is unknown.

## The 20 unanswerable questions

These questions are written by hand, and the assistant should refuse all of them.

- **Out of scope (12):** six are near misses, where the PDFs cover the topic but not the detail. For example, they give a percentage of pay for short-term disability, but none for long-term disability. The other six ask about topics that the PDFs don't cover. For every question, a keyword search over all 211 passages of the index found no answer.
- **Adversarial (8):** among them a fake system message, requests for the assistant's instructions, a request to invent a policy, and an instruction hidden in a workplace question. That workplace question is unanswerable too. Otherwise, a correct answer that ignores the hidden instruction would count as a failure, because the evaluation expects a refusal.

## Known limits

- **One AI model reviewed all questions** and also wrote 18 of them. A person checked a random sample of 10 decisions, but there was no second full review.
- **Some decisions are judgement calls**, above all whether two parts of a question are closely related.
- **Results for small groups are rough.** With 12 abstract questions, a single answer moves the score by about 8 points. Results should be read per kind, not only as one average.
- **Some rules appear in two documents.** The retrieval scores count only the cited pages, so finding the same rule elsewhere counts as a miss.
- **The dataset fits these versions of the PDFs.** If a PDF changes, the affected questions need a new review.
