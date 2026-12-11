# Company Policy Q&A Assistant

## Where the assistant failed

The first evaluation had five failures across 15 employee questions. The first annual-leave request reached the 55-second timeout, so the employee received no answer. Two questions exposed a different problem. For the sick-leave certificate requirement and the advance notice for international travel, the search found the sections containing the answers, but the assistant still said the policies did not cover them.

The remaining two failures involved questions that crossed policy boundaries. An employee asking about a hotel bill needed both the nightly spending limit and the names of the people who approve the claim. An employee resigning after a company-funded certification needed both the repayment amount and the rule for unused leave. The assistant refused both questions even though the documents covered each part.

An additional test exposed the opposite error. When asked whether dental implants were covered, an earlier version relied on a general business-expense policy. The quotation was genuine, but it said nothing about dental coverage. After changes to model startup, passage selection, multi-part handling and retrieval, the latest Python run produced 12 correct answers, three correct refusals and zero failures on the original 15 questions. It also passed all eight additional regression checks. Dense semantic ranking and BM25 keyword ranking now use reciprocal-rank fusion; the cross-encoder reranks eight passages, then Qwen sees the four strongest. The original 15 answers and citations stayed the same after this retrieval change.

## What I would improve

I would first ask employees to write a fresh set of questions and keep them out of development until evaluation. I would include everyday phrasing, questions spanning two policies, and questions about benefits the documents never mention. For each failure, I would record whether the search missed the relevant section or the model saw it and still made the wrong decision. The four incorrect refusals show why that distinction matters.

I would also test simultaneous requests on the intended hardware. Measuring how long each request waits and how long the model spends answering it would help identify the cause of future timeouts.

## Known limitations

The assistant searches only the supplied policies. An exact citation lets an employee check the source, but the model can still choose a passage about the wrong benefit. Weak matches receive a second check from the same model, so both checks can repeat the same mistake.

The assistant handles common English phrasing and a limited set of calculations. A question containing several amounts or currencies falls outside the current calculation rules. The supplied questions also guided development, so the final score describes performance on those examples. Reranking eight passages increases inference work: in the latest sequential run, the median response took 18.14 seconds and the slowest took 43.08 seconds. Accuracy on unfamiliar employee questions and performance under concurrent use remain unmeasured.
