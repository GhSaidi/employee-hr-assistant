# Problems and solutions

Building the evaluations took more than calling a library. This page lists the main problems, how they were noticed and how they were solved. The versions are Ragas 0.4.3 and MLflow 3.18.

| Area | Problems |
|---|---|
| [Ragas](#ragas) | Settings rejected by the judge model, paid verdicts lost, one sample counted as three, uneven question generation |
| [Cost](#cost) | Requests outside the cost count, a hidden surcharge, rounding errors |
| [Tracking with MLflow](#tracking-with-mlflow) | Results lost after the paid work, a store that couldn't be moved |
| [Dataset](#dataset) | Half of the generated questions unusable, incomplete records of their origin |
| [Found in the app itself](#found-in-the-app-itself) | Wrong embedding model possible, uncited sources shown |

## Ragas

### The judge model was not recognized

Newer OpenAI models reject some older request settings. Ragas adjusts its settings for these models, and its documentation in the code says that this covers all models from GPT-5 on. The check expects a whole number after `gpt-`, however, so `gpt-6.2-sol` was not recognized and would have received settings that it rejects.

**Solution:** the judge's settings are replaced completely, not adjusted. This works whether or not Ragas recognizes the model.

### Paid verdicts were thrown away

In one test run, all 10 refusal verdicts were missing, although the judge had answered and the answers were paid for. Ragas creates the data type for this kind of verdict while the program runs, and its disk cache can't store such a type. The error occurred after the paid request, so the verdict was lost.

**Solution:** the project defines its own data type for the verdict. A test now uses a real cache in a temporary folder. The earlier tests had switched the cache off and so couldn't find the problem.

### One sample counted as three

For answer relevancy, Ragas sends the same prompt three times and averages the results. Its own cache answers the second and third request with the first response, so the average covered one sample while the setting claimed three.

**Solution:** the metric now asks once, which is what really happened before. Three real samples would cost more, for a metric that separated the answers poorly in the first tests.

### Generated questions would have ignored the largest document

Ragas creates single-hop questions in the order of the passages and stops at the requested number. The passages were sorted by file name. Read from the code before the paid run: the staff handbook, by far the largest document, would have got almost no single-hop questions.

**Solution:** the passages are put into a mixed order in which every document is represented in proportion to its size.

### Missing and incompatible packages

Ragas could not be imported with the newest version of one dependency, and a library needed for generating questions was declared only as optional. Both are now fixed in the project's own dependencies, and a test checks the import.

## Cost

### Requests outside the cost count

Ragas and LangChain create their own connections to OpenAI. Their requests would not have been counted, and the budget limit would not have applied to them.

**Solution:** every model gets a connection from one shared tracker. It counts each request, knows the price of each model and stops when the budget is used up. A model without a known price is refused.

### A hidden surcharge

After the first judged run, the account balance had dropped by more than the tracker showed. The cause was OpenAI's prompt cache: it is on by default, and storing a prompt costs 25% more than sending it. The evaluation prompts are never sent twice, so the surcharge brought no benefit. The count was about 9% too low.

**Solution:** the tracker now includes this price, and the evaluations switch the prompt cache off.

### Rounding errors in small amounts

Ordinary decimal numbers in a program are stored with tiny errors, and a single token can cost $0.00000002. All amounts are therefore calculated with exact decimal numbers.

### Estimating before paying

Very small test requests say little about the real cost, because real evaluation prompts are much longer. The estimates therefore came from small runs with real questions. For the baseline, the estimate was $4.90 and the actual cost $4.27.

Steps that are free but can fail, such as loading a file from the network, run before the first paid request.

## Tracking with MLflow

### Results lost after the paid work

The first judged run finished its paid work and then failed while saving: MLflow rejected a metric name that contained `@`.

**Solution:** results are first written to a local file, and only then sent to MLflow. If a run stops early, everything paid for so far is kept. A test now saves results to a real local MLflow server, which checks the names.

### A store that couldn't be moved

Without a server, MLflow stores absolute folder paths. Moving the project would have broken all links to saved files. The evaluations now start a local MLflow server for each run, which stores relative addresses. An experiment confirmed that such a store still works after a move.

## Dataset

### Half of the generated questions were unusable

Of 187 generated questions, 94 were dropped in the review. The most common reason was several questions packed into one. Multi-hop questions were affected most, so fewer of them are in the dataset than planned.

### Incomplete records of the origin

The question files come from different stages of the project, and some lack the model, its reasoning effort or the question builder. Missing values were added only where a record existed, and every correction is written down. [CURATION.md](../../evals/datasets/CURATION.md) describes the review, the selection and these steps in full.

## Found in the app itself

Preparing the evaluations also uncovered problems in the app:

- **Wrong embedding model possible:** the vector database could have used its own default model for some calls without any warning. Such calls now fail.
- **Uncited sources shown:** the app listed every passage it had retrieved as a source, even those the answer didn't use. It now lists only cited sources, numbered in the order in which they appear.

## Lessons

1. **Save paid results before doing anything else with them.** Two of the problems above lost paid work in a step that came after the payment.
2. **Test with the real parts.** Both losses went unnoticed because the tests had replaced the cache and the server.
3. **Compare the program's cost count with the provider's bill early.**
4. **Read the library's code before an expensive run.** The uneven question generation was found that way, before it cost anything.
